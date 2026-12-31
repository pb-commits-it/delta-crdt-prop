//! Injective replica-bucket Merkle trees and turn-by-turn anti-entropy
//! synchronization protocol (`WireTag::SyncFrame`, `0x09`).
//!
//! # Normative Hash Preimages
//!
//! - Replica routing: [`route_key`] applies the pure `SplitMix64` finalizer
//!   (without state increment), which is a bijection on `u64`. [`bucket_of`]
//!   takes the top `depth` bits (`depth in 1..=8`).
//! - Leaf hash (`0 <= b < 2^depth`):
//!   `SHA256(b"DCRD-M1-LEAF" || [target_tag] || [depth] || b.to_le_bytes() || [contexts.len() as u8] || encode_body(c_0[b]) || ... || encode_body(c_{N-1}[b]))`,
//!   where each `CausalContext::encode_body` is self-delimiting.
//! - Internal node at level `l in 0..depth`, offset `pos in 0..2^l`, array index
//!   `idx = (1 << l) - 1 + pos`:
//!   `SHA256(b"DCRD-M1-NODE" || [l] || (pos as u16).to_le_bytes() || nodes[2*idx + 1] || nodes[2*idx + 2])`.
//!
//! # Slice Payload Framing
//!
//! Every complete bucket/batch slice (`!more_parts && part == 0`) carries a full
//! `DCRD` v1 digest message (`T::Digest::encode_to_vec()`). When a single
//! bucket's encoded `DCRD` digest exceeds the single-frame budget, that full
//! `DCRD` digest message is split into contiguous non-empty byte parts across
//! `part = 0, 1, ...` (`more_parts = true` on non-final parts) and reassembled
//! before decoding via `T::Digest::decode_from_slice`.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::aworset::AwOrSet;
use crate::context::{CausalContext, bucket_bitset, bucket_in_bitset};
use crate::dot::ReplicaId;
use crate::fugue::{Fugue, FugueDigest, FugueNode};
use crate::hash::Sha256;
use crate::lwwmap::LwwMap;
use crate::mvreg::MvRegister;
use crate::wire::{
    MAX_STRING_BYTES, MAX_WIRE_BYTES, WireAtom, WireDecode, WireEncode, WireError, WireReader,
    WireTag, WireWriter,
};
use crate::{CausalDigest, DeltaCrdt};

/// Maximum supported Merkle tree depth (`2^8 = 256` leaf buckets, `511` total nodes).
pub const MAX_MERKLE_DEPTH: u8 = 8;
/// Default Merkle tree depth (`2^4 = 16` leaf buckets).
pub const DEFAULT_MERKLE_DEPTH: u8 = 4;
/// Number of tree levels descended per `Probe` round (4-ary descent).
pub const PROBE_STRIDE: u8 = 2;
/// Minimum permitted `max_chunk_bytes` for a sync session.
pub const MIN_SYNC_CHUNK_BYTES: usize = 1024;
/// Maximum permitted `max_chunk_bytes` for a sync session (1 MiB).
pub const MAX_SYNC_CHUNK_BYTES: usize = 1024 * 1024;
/// Maximum Merkle negotiation rounds (`Hello`, `Probe`, `RequestSlice`) per session.
pub const MAX_NEGOTIATION_ROUNDS: u32 = 64;
/// Default responder cap on `Hello` frames per session to bound CPU amplification.
pub const DEFAULT_MAX_HELLOS_PER_SESSION: u32 = 4;
/// Default cap on cumulative digest-slice payload bytes accepted per session
/// across both initial `DigestSlice` and `Ack` slices (`16 MiB`).
pub const DEFAULT_MAX_SESSION_SLICE_BYTES: usize = MAX_WIRE_BYTES;
/// Worst-case wire overhead of a `DigestSlice` or slice-bearing `Ack` frame at
/// depth 8 (`6(hdr) + 1(var) + 1(tag) + 1(depth) + 32(root) + 1(flags) +
/// 10(part/seq) + 2(count) + 512(buckets) + 3(len) = 569 B`).
pub const MAX_SLICE_FRAME_OVERHEAD: usize = 569;
/// Deterministic worst-case wire weight (in bytes) of one `Fugue` structural node.
pub const SYNC_FUGUE_NODE_WEIGHT: usize = 136;
/// Deterministic worst-case per-entry wire overhead (in bytes) of one dot-store entry.
pub const SYNC_DOT_ITEM_OVERHEAD: usize = 96;

const LEAF_DOMAIN: &[u8; 12] = b"DCRD-M1-LEAF";
const NODE_DOMAIN: &[u8; 12] = b"DCRD-M1-NODE";

const VARIANT_HELLO: u8 = 0x01;
const VARIANT_IN_SYNC: u8 = 0x02;
const VARIANT_PROBE: u8 = 0x03;
const VARIANT_REQUEST_SLICE: u8 = 0x04;
const VARIANT_DIGEST_SLICE: u8 = 0x05;
const VARIANT_DELTA_CHUNK: u8 = 0x06;
const VARIANT_ACK: u8 = 0x07;
const VARIANT_PULL_SLICE: u8 = 0x08;

/// Deterministic bijective replica routing key (pure `SplitMix64` finalizer,
/// without state increment).
pub const fn route_key(replica: ReplicaId) -> u64 {
    let mut z = replica;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Maps `replica` to its leaf bucket index in `0..2^depth` (`depth in 1..=8`).
///
/// Returns `0` if `depth == 0` and clamps `depth > MAX_MERKLE_DEPTH` to
/// [`MAX_MERKLE_DEPTH`] so the function never panics.
#[allow(clippy::cast_lossless, clippy::cast_possible_truncation)]
pub const fn bucket_of(replica: ReplicaId, depth: u8) -> u16 {
    if depth == 0 {
        return 0;
    }
    let d = if depth > MAX_MERKLE_DEPTH {
        MAX_MERKLE_DEPTH
    } else {
        depth
    };
    let shift = 64u32 - (d as u32);
    (route_key(replica) >> shift) as u16
}

/// Fail-closed errors returned by Merkle sync construction and [`SyncSession`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncError {
    /// Underlying wire codec error.
    Wire(WireError),
    /// Frame target CRDT tag did not match the session's CRDT type.
    TagMismatch,
    /// Merkle depth was outside `1..=MAX_MERKLE_DEPTH`.
    InvalidDepth,
    /// Chunk byte limit was outside `MIN_SYNC_CHUNK_BYTES..=MAX_SYNC_CHUNK_BYTES`,
    /// or a single delta item could not fit inside the agreed chunk limit.
    InvalidChunkSize,
    /// Received digest slice violated bucket routing or bucket set constraints.
    InvalidSlice,
    /// Reconstructed peer digest did not hash to the peer's advertised Merkle root.
    DigestRootMismatch,
    /// A non-final delta chunk failed to advance the peer's reconstructed digest.
    NoProgress,
    /// Merkle negotiation exceeded [`MAX_NEGOTIATION_ROUNDS`].
    NegotiationLimitExceeded,
    /// Delta chunk or slice continuation count exceeded the state-derived cap.
    ChunkLimitExceeded,
    /// Responder `Hello` rate limit exceeded.
    RateLimited,
    /// Received frame was unexpected for the current role/state or violated protocol rules.
    ProtocolViolation,
}

impl From<WireError> for SyncError {
    fn from(err: WireError) -> Self {
        Self::Wire(err)
    }
}

impl fmt::Display for SyncError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Wire(e) => e.fmt(f),
            Self::TagMismatch => f.write_str("sync frame target tag mismatch"),
            Self::InvalidDepth => f.write_str("invalid Merkle depth"),
            Self::InvalidChunkSize => f.write_str("invalid sync chunk size"),
            Self::InvalidSlice => f.write_str("invalid digest slice"),
            Self::DigestRootMismatch => f.write_str("reconstructed digest Merkle root mismatch"),
            Self::NoProgress => f.write_str("delta chunk made no progress"),
            Self::NegotiationLimitExceeded => {
                f.write_str("Merkle negotiation round limit exceeded")
            }
            Self::ChunkLimitExceeded => {
                f.write_str("sync chunk or slice continuation limit exceeded")
            }
            Self::RateLimited => f.write_str("sync Hello rate limit exceeded"),
            Self::ProtocolViolation => f.write_str("sync protocol state violation"),
        }
    }
}

impl core::error::Error for SyncError {}

/// Full 0-based level-order binary Merkle tree over replica buckets (`<= 511` nodes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextMerkle {
    depth: u8,
    nodes: Vec<[u8; 32]>,
}

impl ContextMerkle {
    /// Builds the normative injective Merkle tree from an ordered slice of
    /// [`CausalContext`] references in `O(total_intervals + contexts * 2^depth)`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn from_contexts(
        target_tag: WireTag,
        depth: u8,
        contexts: &[&CausalContext],
    ) -> Result<Self, SyncError> {
        if depth == 0 || depth > MAX_MERKLE_DEPTH {
            return Err(SyncError::InvalidDepth);
        }
        let ctx_count = u8::try_from(contexts.len()).map_err(|_| SyncError::ProtocolViolation)?;
        let leaf_count = 1usize << depth;

        #[cfg(target_arch = "wasm32")]
        {
            let leaf_offset = leaf_count - 1;
            let mut nodes = vec![[0u8; 32]; leaf_offset + leaf_count];
            for b in 0..leaf_count {
                #[allow(clippy::cast_possible_truncation)]
                let b16 = b as u16;
                let mut h = Sha256::new();
                h.update(LEAF_DOMAIN);
                h.update(&[target_tag as u8, depth]);
                h.update(&b16.to_le_bytes());
                h.update(&[ctx_count]);
                for ctx in contexts {
                    h.update_ranges_for_bucket(ctx.ranges(), depth, b16);
                }
                nodes[leaf_offset + b] = h.finalize();
            }
            Ok(Self::finish_internal_nodes(depth, nodes))
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut leaf_hashers: Vec<Sha256> = Vec::with_capacity(leaf_count);
            for b in 0..leaf_count {
                let mut h = Sha256::new();
                h.update(LEAF_DOMAIN);
                h.update(&[target_tag as u8, depth]);
                #[allow(clippy::cast_possible_truncation)]
                h.update(&(b as u16).to_le_bytes());
                h.update(&[ctx_count]);
                leaf_hashers.push(h);
            }

            let mut buckets: Vec<Vec<(ReplicaId, u64, u64)>> = vec![Vec::new(); leaf_count];
            for ctx in contexts {
                for b in &mut buckets {
                    b.clear();
                }
                let mut last: Option<(ReplicaId, usize)> = None;
                for &(r, lo, hi) in ctx.ranges() {
                    let b_idx = match last {
                        Some((lr, lb)) if lr == r => lb,
                        _ => {
                            let b = usize::from(bucket_of(r, depth));
                            last = Some((r, b));
                            b
                        }
                    };
                    buckets[b_idx].push((r, lo, hi));
                }
                for (h, ranges) in leaf_hashers.iter_mut().zip(&buckets) {
                    h.update_ranges_body(ranges);
                }
            }

            let leaves: Vec<[u8; 32]> = leaf_hashers.into_iter().map(Sha256::finalize).collect();
            Self::from_leaf_hashes(depth, &leaves)
        }
    }

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub(crate) fn finish_internal_nodes(depth: u8, mut nodes: Vec<[u8; 32]>) -> Self {
        for level in (0..depth).rev() {
            let level_start = (1usize << level) - 1;
            let level_len = 1usize << level;
            for pos in 0..level_len {
                let idx = level_start + pos;
                let mut h = Sha256::new();
                h.update(NODE_DOMAIN);
                h.update(&[level]);
                #[allow(clippy::cast_possible_truncation)]
                h.update(&(pos as u16).to_le_bytes());
                h.update(&nodes[2 * idx + 1]);
                h.update(&nodes[2 * idx + 2]);
                nodes[idx] = h.finalize();
            }
        }
        Self { depth, nodes }
    }

    /// Builds the normative level-order internal nodes above precomputed `leaves`
    /// (`leaves.len() == 2^depth`).
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn from_leaf_hashes(depth: u8, leaves: &[[u8; 32]]) -> Result<Self, SyncError> {
        if depth == 0 || depth > MAX_MERKLE_DEPTH {
            return Err(SyncError::InvalidDepth);
        }
        let leaf_count = 1usize << depth;
        if leaves.len() != leaf_count {
            return Err(SyncError::ProtocolViolation);
        }
        let leaf_offset = leaf_count - 1;
        let total = leaf_offset + leaf_count;
        let mut nodes = vec![[0u8; 32]; total];
        nodes[leaf_offset..].copy_from_slice(leaves);
        Ok(Self::finish_internal_nodes(depth, nodes))
    }

    /// Returns the Merkle depth (`1..=8`).
    pub const fn depth(&self) -> u8 {
        self.depth
    }

    /// Returns the 32-byte Merkle root hash.
    pub fn root(&self) -> [u8; 32] {
        self.nodes[0]
    }

    /// Returns the full 0-based level-order node array (`2^(depth+1) - 1` hashes).
    pub fn nodes(&self) -> &[[u8; 32]] {
        &self.nodes
    }

    /// Returns the number of leaf buckets (`2^depth`).
    pub const fn leaf_count(&self) -> usize {
        1usize << self.depth
    }

    /// Returns the slice of leaf bucket hashes in bucket order `0..2^depth`.
    pub fn leaves(&self) -> &[[u8; 32]] {
        let offset = (1usize << self.depth) - 1;
        &self.nodes[offset..]
    }

    /// Returns the node hash at `(level, pos)` (`0 <= level <= depth`, `pos < 2^level`).
    pub fn node_at(&self, level: u8, pos: u16) -> Option<[u8; 32]> {
        if level > self.depth {
            return None;
        }
        let width = 1u16 << level;
        if pos >= width {
            return None;
        }
        let idx = ((1usize << level) - 1) + usize::from(pos);
        self.nodes.get(idx).copied()
    }

    /// Returns the strictly ascending leaf bucket indices whose hashes differ
    /// between `self` and `other` (must share identical depth).
    pub fn diff_leaves(&self, other: &Self) -> Vec<u16> {
        if self.depth != other.depth {
            return Vec::new();
        }
        let mut diff = Vec::new();
        for (idx, (a, b)) in self.leaves().iter().zip(other.leaves()).enumerate() {
            if a != b {
                #[allow(clippy::cast_possible_truncation)]
                diff.push(idx as u16);
            }
        }
        diff
    }
}

/// Deterministic wire-size hint for CRDT leaf atoms used to compute bounded
/// sync weights and state-derived chunk limits.
pub trait SyncWeight {
    /// Conservative upper-bound wire size of `self` in bytes.
    fn wire_size_hint(&self) -> usize;
}

impl SyncWeight for u8 {
    fn wire_size_hint(&self) -> usize {
        1
    }
}

impl SyncWeight for u32 {
    fn wire_size_hint(&self) -> usize {
        5
    }
}

impl SyncWeight for u64 {
    fn wire_size_hint(&self) -> usize {
        10
    }
}

impl SyncWeight for i64 {
    fn wire_size_hint(&self) -> usize {
        10
    }
}

impl SyncWeight for char {
    fn wire_size_hint(&self) -> usize {
        4
    }
}

impl SyncWeight for String {
    fn wire_size_hint(&self) -> usize {
        self.len().saturating_add(4)
    }
}

impl SyncWeight for Vec<u8> {
    fn wire_size_hint(&self) -> usize {
        self.len().saturating_add(4)
    }
}

/// Trait implemented by CRDTs participating in [`SyncSession`] anti-entropy.
pub trait SyncableCrdt: DeltaCrdt + WireEncode + WireDecode
where
    Self::Digest: WireEncode + WireDecode,
{
    /// Monotonic counter incremented on every mutation, compaction, or join.
    fn state_version(&self) -> u64;

    /// Builds the normative replica-bucket Merkle tree for `self` at `depth`.
    fn merkle_tree(&self, depth: u8) -> Result<ContextMerkle, SyncError>;

    /// Builds the normative replica-bucket Merkle tree directly from `digest`.
    fn merkle_of_digest(depth: u8, digest: &Self::Digest) -> Result<ContextMerkle, SyncError>;

    /// Restricts `digest` to replicas routing into `buckets`.
    fn filter_digest_buckets(digest: &Self::Digest, depth: u8, buckets: &[u16]) -> Self::Digest;

    /// Restricts `digest` to replicas NOT routing into `buckets`.
    fn exclude_digest_buckets(digest: &Self::Digest, depth: u8, buckets: &[u16]) -> Self::Digest;

    /// Componentwise union of two digests.
    fn union_digests(a: &Self::Digest, b: &Self::Digest) -> Self::Digest;

    /// Merges multiple disjoint-bucket digests into one canonical digest without
    /// quadratic per-batch re-copying.
    fn merge_digests(mut digests: Vec<Self::Digest>) -> Option<Self::Digest> {
        if digests.is_empty() {
            return None;
        }
        while digests.len() > 1 {
            let mut next = Vec::with_capacity(digests.len().div_ceil(2));
            let mut it = digests.into_iter();
            while let Some(a) = it.next() {
                if let Some(b) = it.next() {
                    next.push(Self::union_digests(&a, &b));
                } else {
                    next.push(a);
                }
            }
            digests = next;
        }
        digests.pop()
    }

    /// Returns `true` iff every replica present in `digest` routes into `buckets`.
    fn digest_all_replicas_in_buckets(digest: &Self::Digest, depth: u8, buckets: &[u16]) -> bool;

    /// Returns `self.digest()` restricted to `buckets`.
    fn digest_buckets(&self, depth: u8, buckets: &[u16]) -> Self::Digest {
        Self::filter_digest_buckets(&self.digest(), depth, buckets)
    }

    /// Deterministic worst-case total sync weight of `self` in bytes.
    fn sync_weight(&self) -> usize;

    /// Computes a bounded delta against `peer` targeting at most `budget` weighted
    /// bytes, returning `(delta, complete)`.
    fn delta_since_weighted(&self, peer: &Self::Digest, budget: usize) -> (Self, bool);
}

fn causal_digest_filter(d: &CausalDigest, depth: u8, buckets: &[u16]) -> CausalDigest {
    CausalDigest {
        ctx: d.ctx.filter_buckets(depth, buckets),
        live: d.live.filter_buckets(depth, buckets),
    }
}

fn causal_digest_exclude(d: &CausalDigest, depth: u8, buckets: &[u16]) -> CausalDigest {
    CausalDigest {
        ctx: d.ctx.exclude_buckets(depth, buckets),
        live: d.live.exclude_buckets(depth, buckets),
    }
}

fn causal_digest_union(a: &CausalDigest, b: &CausalDigest) -> CausalDigest {
    CausalDigest {
        ctx: a.ctx.union(&b.ctx),
        live: a.live.union(&b.live),
    }
}

fn causal_digest_union_many(digests: Vec<CausalDigest>) -> Option<CausalDigest> {
    if digests.is_empty() {
        return None;
    }
    let mut ctxs = Vec::with_capacity(digests.len());
    let mut lives = Vec::with_capacity(digests.len());
    for d in digests {
        ctxs.push(d.ctx);
        lives.push(d.live);
    }
    Some(CausalDigest {
        ctx: CausalContext::union_many(ctxs.into_iter()),
        live: CausalContext::union_many(lives.into_iter()),
    })
}

fn causal_digest_in_buckets(d: &CausalDigest, depth: u8, buckets: &[u16]) -> bool {
    d.ctx.all_replicas_in_buckets(depth, buckets) && d.live.all_replicas_in_buckets(depth, buckets)
}

impl<T: Ord + Clone + WireAtom + SyncWeight> SyncableCrdt for AwOrSet<T> {
    fn state_version(&self) -> u64 {
        Self::state_version(self)
    }

    fn merkle_tree(&self, depth: u8) -> Result<ContextMerkle, SyncError> {
        let live = self.live_context();
        ContextMerkle::from_contexts(Self::WIRE_TAG, depth, &[self.context(), &live])
    }

    fn merkle_of_digest(depth: u8, digest: &CausalDigest) -> Result<ContextMerkle, SyncError> {
        ContextMerkle::from_contexts(Self::WIRE_TAG, depth, &[&digest.ctx, &digest.live])
    }

    fn filter_digest_buckets(digest: &CausalDigest, depth: u8, buckets: &[u16]) -> CausalDigest {
        causal_digest_filter(digest, depth, buckets)
    }

    fn exclude_digest_buckets(digest: &CausalDigest, depth: u8, buckets: &[u16]) -> CausalDigest {
        causal_digest_exclude(digest, depth, buckets)
    }

    fn union_digests(a: &CausalDigest, b: &CausalDigest) -> CausalDigest {
        causal_digest_union(a, b)
    }

    fn merge_digests(digests: Vec<CausalDigest>) -> Option<CausalDigest> {
        causal_digest_union_many(digests)
    }

    fn digest_all_replicas_in_buckets(digest: &CausalDigest, depth: u8, buckets: &[u16]) -> bool {
        causal_digest_in_buckets(digest, depth, buckets)
    }

    fn sync_weight(&self) -> usize {
        let mut total = self
            .context()
            .interval_count()
            .saturating_mul(CausalContext::MAX_INTERVAL_WIRE_BYTES);
        for (elem, dots) in self.raw_entries() {
            let item_w = elem.wire_size_hint().saturating_add(SYNC_DOT_ITEM_OVERHEAD);
            total = total.saturating_add(dots.len().saturating_mul(item_w));
        }
        total
    }

    fn delta_since_weighted(&self, peer: &CausalDigest, budget: usize) -> (Self, bool) {
        self.delta_since_bounded(peer, budget, |elem| {
            elem.wire_size_hint().saturating_add(SYNC_DOT_ITEM_OVERHEAD)
        })
    }
}

impl<T: Ord + Clone + WireAtom + SyncWeight> SyncableCrdt for MvRegister<T> {
    fn state_version(&self) -> u64 {
        Self::state_version(self)
    }

    fn merkle_tree(&self, depth: u8) -> Result<ContextMerkle, SyncError> {
        let live = self.live_context();
        ContextMerkle::from_contexts(Self::WIRE_TAG, depth, &[self.context(), &live])
    }

    fn merkle_of_digest(depth: u8, digest: &CausalDigest) -> Result<ContextMerkle, SyncError> {
        ContextMerkle::from_contexts(Self::WIRE_TAG, depth, &[&digest.ctx, &digest.live])
    }

    fn filter_digest_buckets(digest: &CausalDigest, depth: u8, buckets: &[u16]) -> CausalDigest {
        causal_digest_filter(digest, depth, buckets)
    }

    fn exclude_digest_buckets(digest: &CausalDigest, depth: u8, buckets: &[u16]) -> CausalDigest {
        causal_digest_exclude(digest, depth, buckets)
    }

    fn union_digests(a: &CausalDigest, b: &CausalDigest) -> CausalDigest {
        causal_digest_union(a, b)
    }

    fn merge_digests(digests: Vec<CausalDigest>) -> Option<CausalDigest> {
        causal_digest_union_many(digests)
    }

    fn digest_all_replicas_in_buckets(digest: &CausalDigest, depth: u8, buckets: &[u16]) -> bool {
        causal_digest_in_buckets(digest, depth, buckets)
    }

    fn sync_weight(&self) -> usize {
        let mut total = self
            .context()
            .interval_count()
            .saturating_mul(CausalContext::MAX_INTERVAL_WIRE_BYTES);
        for (_, val) in self.entries() {
            total =
                total.saturating_add(val.wire_size_hint().saturating_add(SYNC_DOT_ITEM_OVERHEAD));
        }
        total
    }

    fn delta_since_weighted(&self, peer: &CausalDigest, budget: usize) -> (Self, bool) {
        self.delta_since_bounded(peer, budget, |val| {
            val.wire_size_hint().saturating_add(SYNC_DOT_ITEM_OVERHEAD)
        })
    }
}

impl<K: Ord + Clone + WireAtom + SyncWeight, V: Ord + Clone + WireAtom + SyncWeight> SyncableCrdt
    for LwwMap<K, V>
{
    fn state_version(&self) -> u64 {
        Self::state_version(self)
    }

    fn merkle_tree(&self, depth: u8) -> Result<ContextMerkle, SyncError> {
        let live = self.live_context();
        ContextMerkle::from_contexts(Self::WIRE_TAG, depth, &[self.context(), &live])
    }

    fn merkle_of_digest(depth: u8, digest: &CausalDigest) -> Result<ContextMerkle, SyncError> {
        ContextMerkle::from_contexts(Self::WIRE_TAG, depth, &[&digest.ctx, &digest.live])
    }

    fn filter_digest_buckets(digest: &CausalDigest, depth: u8, buckets: &[u16]) -> CausalDigest {
        causal_digest_filter(digest, depth, buckets)
    }

    fn exclude_digest_buckets(digest: &CausalDigest, depth: u8, buckets: &[u16]) -> CausalDigest {
        causal_digest_exclude(digest, depth, buckets)
    }

    fn union_digests(a: &CausalDigest, b: &CausalDigest) -> CausalDigest {
        causal_digest_union(a, b)
    }

    fn merge_digests(digests: Vec<CausalDigest>) -> Option<CausalDigest> {
        causal_digest_union_many(digests)
    }

    fn digest_all_replicas_in_buckets(digest: &CausalDigest, depth: u8, buckets: &[u16]) -> bool {
        causal_digest_in_buckets(digest, depth, buckets)
    }

    fn sync_weight(&self) -> usize {
        let mut total = self
            .context()
            .interval_count()
            .saturating_mul(CausalContext::MAX_INTERVAL_WIRE_BYTES);
        for (key, vals) in self.raw_entries() {
            let kw = key.wire_size_hint();
            for (_, lv) in vals {
                total = total.saturating_add(
                    kw.saturating_add(lv.value.wire_size_hint())
                        .saturating_add(SYNC_DOT_ITEM_OVERHEAD),
                );
            }
        }
        total
    }

    fn delta_since_weighted(&self, peer: &CausalDigest, budget: usize) -> (Self, bool) {
        self.delta_since_bounded(peer, budget, |k, lv| {
            k.wire_size_hint()
                .saturating_add(lv.value.wire_size_hint())
                .saturating_add(SYNC_DOT_ITEM_OVERHEAD)
        })
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn select_fugue_digest_buckets(
    digest: &FugueDigest,
    depth: u8,
    buckets: &[u16],
    exclude: bool,
) -> FugueDigest {
    FugueDigest {
        ctx: digest.ctx.select_buckets(depth, buckets, exclude),
        deleted: digest.deleted.select_buckets(depth, buckets, exclude),
        pruned: digest.pruned.select_buckets(depth, buckets, exclude),
        cleared_ro: digest.cleared_ro.select_buckets(depth, buckets, exclude),
        orphans: digest.orphans.select_buckets(depth, buckets, exclude),
    }
}

fn fugue_node_weight<T: SyncWeight>(node: &FugueNode<T>) -> usize {
    let extra = node
        .value
        .as_ref()
        .map_or(0, |v| v.wire_size_hint().saturating_sub(4));
    SYNC_FUGUE_NODE_WEIGHT.saturating_add(extra)
}

impl<T: Ord + Clone + WireAtom + SyncWeight> SyncableCrdt for Fugue<T> {
    fn state_version(&self) -> u64 {
        Self::state_version(self)
    }

    fn merkle_tree(&self, depth: u8) -> Result<ContextMerkle, SyncError> {
        let orphans = self.orphan_context();
        ContextMerkle::from_contexts(
            Self::WIRE_TAG,
            depth,
            &[
                self.context(),
                self.deleted_context(),
                self.pruned_context(),
                self.cleared_ro_context(),
                &orphans,
            ],
        )
    }

    fn merkle_of_digest(depth: u8, digest: &FugueDigest) -> Result<ContextMerkle, SyncError> {
        ContextMerkle::from_contexts(
            Self::WIRE_TAG,
            depth,
            &[
                &digest.ctx,
                &digest.deleted,
                &digest.pruned,
                &digest.cleared_ro,
                &digest.orphans,
            ],
        )
    }

    fn filter_digest_buckets(digest: &FugueDigest, depth: u8, buckets: &[u16]) -> FugueDigest {
        select_fugue_digest_buckets(digest, depth, buckets, false)
    }

    fn exclude_digest_buckets(digest: &FugueDigest, depth: u8, buckets: &[u16]) -> FugueDigest {
        select_fugue_digest_buckets(digest, depth, buckets, true)
    }

    fn union_digests(a: &FugueDigest, b: &FugueDigest) -> FugueDigest {
        FugueDigest {
            ctx: a.ctx.union(&b.ctx),
            deleted: a.deleted.union(&b.deleted),
            pruned: a.pruned.union(&b.pruned),
            cleared_ro: a.cleared_ro.union(&b.cleared_ro),
            orphans: a.orphans.union(&b.orphans),
        }
    }

    fn merge_digests(digests: Vec<FugueDigest>) -> Option<FugueDigest> {
        if digests.is_empty() {
            return None;
        }
        let n = digests.len();
        let mut ctxs = Vec::with_capacity(n);
        let mut dels = Vec::with_capacity(n);
        let mut pruneds = Vec::with_capacity(n);
        let mut cleareds = Vec::with_capacity(n);
        let mut orphans = Vec::with_capacity(n);
        for d in digests {
            ctxs.push(d.ctx);
            dels.push(d.deleted);
            pruneds.push(d.pruned);
            cleareds.push(d.cleared_ro);
            orphans.push(d.orphans);
        }
        Some(FugueDigest {
            ctx: CausalContext::union_many(ctxs.into_iter()),
            deleted: CausalContext::union_many(dels.into_iter()),
            pruned: CausalContext::union_many(pruneds.into_iter()),
            cleared_ro: CausalContext::union_many(cleareds.into_iter()),
            orphans: CausalContext::union_many(orphans.into_iter()),
        })
    }

    fn digest_all_replicas_in_buckets(digest: &FugueDigest, depth: u8, buckets: &[u16]) -> bool {
        [
            &digest.ctx,
            &digest.deleted,
            &digest.pruned,
            &digest.cleared_ro,
            &digest.orphans,
        ]
        .iter()
        .all(|c| c.all_replicas_in_buckets(depth, buckets))
    }

    fn sync_weight(&self) -> usize {
        let intervals = self
            .context()
            .interval_count()
            .saturating_add(self.deleted_context().interval_count())
            .saturating_add(self.pruned_context().interval_count())
            .saturating_add(self.cleared_ro_context().interval_count());
        let mut total = intervals.saturating_mul(CausalContext::MAX_INTERVAL_WIRE_BYTES);
        for (_, node) in self.iter_nodes() {
            total = total.saturating_add(fugue_node_weight(node));
        }
        total
    }

    fn delta_since_weighted(&self, peer: &FugueDigest, budget: usize) -> (Self, bool) {
        self.delta_since_bounded(peer, budget, fugue_node_weight)
    }
}

/// Per-replica cache preventing repeated `O(state)` Merkle tree rebuilds across
/// repeated `Hello` frames while the CRDT state version is unchanged.
///
/// Bind one `MerkleCache` to a single CRDT instance. Any local mutation,
/// tombstone compaction, or join bumps `state_version`, invalidating the cache
/// automatically.
#[derive(Clone, Debug, Default)]
pub struct MerkleCache {
    cached: Option<(u64, u8, ContextMerkle)>,
    builds: u64,
    hits: u64,
}

impl MerkleCache {
    /// Creates an empty Merkle cache.
    pub const fn new() -> Self {
        Self {
            cached: None,
            builds: 0,
            hits: 0,
        }
    }

    /// Drops any cached Merkle tree.
    pub fn invalidate(&mut self) {
        self.cached = None;
    }

    /// Returns the number of Merkle trees built on cache misses.
    pub const fn builds(&self) -> u64 {
        self.builds
    }

    /// Returns the number of cache hits served without rebuilding.
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Returns the cached Merkle tree for `(state.state_version(), depth)`,
    /// rebuilding and caching it on a miss.
    pub fn get_or_build<T: SyncableCrdt>(
        &mut self,
        state: &T,
        depth: u8,
    ) -> Result<&ContextMerkle, SyncError>
    where
        T::Digest: WireEncode + WireDecode,
    {
        let ver = state.state_version();
        let is_hit = match &self.cached {
            Some((cv, cd, _)) => *cv == ver && *cd == depth,
            None => false,
        };
        if is_hit {
            self.hits = self.hits.wrapping_add(1);
        } else {
            let tree = state.merkle_tree(depth)?;
            self.cached = Some((ver, depth, tree));
            self.builds = self.builds.wrapping_add(1);
        }
        self.cached
            .as_ref()
            .map(|(_, _, tree)| tree)
            .ok_or(SyncError::InvalidDepth)
    }
}

/// Optional touched-bucket digest slice carried inside [`SyncFrame::Ack`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AckSlice {
    /// Merkle depth agreed for the session (`1..=8`).
    pub depth: u8,
    /// `true` if additional bucket batches follow via `PullSlice`/`DigestSlice`.
    pub more_batches: bool,
    /// `true` if this single bucket's digest continues in subsequent parts.
    pub more_parts: bool,
    /// Strictly ascending bucket indices (`< 2^depth`; length 1 if `more_parts`).
    pub buckets: Vec<u16>,
    /// Full `DCRD` digest bytes (or part 0 bytes when `more_parts == true`).
    pub digest_bytes: Vec<u8>,
}

/// Canonical wire protocol frames for Merkle/digest anti-entropy (`WireTag::SyncFrame`, `0x09`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SyncFrame {
    /// `0x01`: Initiator greeting proposing Merkle depth, root hash, and chunk cap.
    Hello {
        /// Target CRDT state wire tag.
        target: WireTag,
        /// Proposed Merkle depth (`1..=8`).
        depth: u8,
        /// Initiator's Merkle root hash at `depth`.
        root_hash: [u8; 32],
        /// Initiator's maximum frame byte size (`MIN_SYNC_CHUNK_BYTES..=MAX_SYNC_CHUNK_BYTES`).
        max_chunk_bytes: usize,
    },
    /// `0x02`: Responder fast-path confirmation that root hashes match.
    InSync {
        /// Target CRDT state wire tag.
        target: WireTag,
        /// Matching Merkle root hash.
        root_hash: [u8; 32],
    },
    /// `0x03`: Level-by-level 4-ary Merkle subtree hash probe.
    Probe {
        /// Target CRDT state wire tag.
        target: WireTag,
        /// Tree level (`1..=8`).
        level: u8,
        /// Strictly ascending `(pos, hash)` pairs at `level`.
        entries: Vec<(u16, [u8; 32])>,
        /// Responder's negotiated `min(hello.max_chunk_bytes, responder.max_chunk_bytes)`
        /// carried on the first reply to `Hello`; `None` on subsequent probes.
        max_chunk_bytes: Option<usize>,
    },
    /// `0x04`: Initiator request for Responder's digest restricted to `buckets`.
    RequestSlice {
        /// Target CRDT state wire tag.
        target: WireTag,
        /// Agreed Merkle depth (`1..=8`).
        depth: u8,
        /// Strictly ascending differing bucket indices (`< 2^depth`).
        buckets: Vec<u16>,
    },
    /// `0x05`: Responder digest slice frame (whole batch or multi-part single bucket).
    DigestSlice {
        /// Target CRDT state wire tag.
        target: WireTag,
        /// Agreed Merkle depth (`1..=8`).
        depth: u8,
        /// Responder's full Merkle root hash corresponding to this digest state.
        root_hash: [u8; 32],
        /// `true` if further bucket batches remain after this bucket/batch.
        more_batches: bool,
        /// `true` if further byte parts remain for this single bucket (`buckets.len() == 1`).
        more_parts: bool,
        /// Zero-based part index (`0` for single-part batches or first part).
        part: u64,
        /// Strictly ascending bucket indices covered by this slice.
        buckets: Vec<u16>,
        /// Full encoded `DCRD` digest message, or a contiguous part thereof.
        digest_bytes: Vec<u8>,
    },
    /// `0x06`: Initiator bounded delta chunk.
    DeltaChunk {
        /// Target CRDT state wire tag.
        target: WireTag,
        /// 1-based monotonic chunk sequence number.
        seq: u64,
        /// `true` on the final chunk of the sync session.
        complete: bool,
        /// Full encoded `DCRD` CRDT delta message.
        delta_bytes: Vec<u8>,
    },
    /// `0x07`: Responder acknowledgment of `DeltaChunk`, carrying touched-bucket
    /// digest slice when `complete == false` or `slice: None` on completion.
    Ack {
        /// Target CRDT state wire tag.
        target: WireTag,
        /// Sequence number of the acknowledged `DeltaChunk`.
        seq: u64,
        /// Responder's updated Merkle root hash after joining the chunk.
        root_hash: [u8; 32],
        /// Optional touched-bucket digest slice (part 0 if multi-part/multi-batch).
        slice: Option<AckSlice>,
    },
    /// `0x08`: Initiator pull request for the next continuation `DigestSlice`
    /// frame when `more_parts || more_batches` was set.
    PullSlice {
        /// Target CRDT state wire tag.
        target: WireTag,
        /// Expected part number (`part + 1` for `more_parts`, `0` for next batch).
        next_part: u64,
        /// Initiator's Merkle root hash.
        root_hash: [u8; 32],
    },
}

impl SyncFrame {
    /// Returns the target CRDT state [`WireTag`] of this frame.
    pub const fn target(&self) -> WireTag {
        match self {
            Self::Hello { target, .. }
            | Self::InSync { target, .. }
            | Self::Probe { target, .. }
            | Self::RequestSlice { target, .. }
            | Self::DigestSlice { target, .. }
            | Self::DeltaChunk { target, .. }
            | Self::Ack { target, .. }
            | Self::PullSlice { target, .. } => *target,
        }
    }

    /// Computes the exact canonical `DCRD` v1 encoded wire length of this frame
    /// in bytes without allocating.
    pub fn encoded_len(&self) -> usize {
        // 6-byte DCRD header + 1-byte variant + 1-byte target = 8 bytes
        match self {
            Self::Hello {
                max_chunk_bytes, ..
            } => 41 + uleb_len(*max_chunk_bytes as u64),
            Self::InSync { .. } => 40,
            Self::Probe {
                entries,
                max_chunk_bytes,
                ..
            } => {
                let mut n = 10 + uleb_len(entries.len() as u64);
                for &(pos, _) in entries {
                    n += uleb_len(u64::from(pos)) + 32;
                }
                if let Some(mc) = max_chunk_bytes {
                    n += uleb_len(*mc as u64);
                }
                n
            }
            Self::RequestSlice { buckets, .. } => {
                let mut n = 9 + uleb_len(buckets.len() as u64);
                for &b in buckets {
                    n += uleb_len(u64::from(b));
                }
                n
            }
            Self::DigestSlice {
                part,
                buckets,
                digest_bytes,
                ..
            } => slice_frame_overhead(buckets, *part, digest_bytes.len()) + digest_bytes.len(),
            Self::DeltaChunk {
                seq, delta_bytes, ..
            } => delta_chunk_overhead(*seq, delta_bytes.len()) + delta_bytes.len(),
            Self::Ack { seq, slice, .. } => match slice {
                None => 41 + uleb_len(*seq),
                Some(s) => {
                    slice_frame_overhead(&s.buckets, *seq, s.digest_bytes.len())
                        + s.digest_bytes.len()
                }
            },
            Self::PullSlice { next_part, .. } => 40 + uleb_len(*next_part),
        }
    }
}

fn validate_depth_wire(depth: u8) -> Result<(), WireError> {
    if depth == 0 || depth > MAX_MERKLE_DEPTH {
        return Err(WireError::InvalidData);
    }
    Ok(())
}

fn write_buckets_wire(w: &mut WireWriter, depth: u8, buckets: &[u16]) -> Result<(), WireError> {
    validate_depth_wire(depth)?;
    if buckets.is_empty() || bucket_bitset(depth, buckets).is_none() {
        return Err(WireError::InvalidData);
    }
    w.write_usize(buckets.len())?;
    for &b in buckets {
        w.write_u64(u64::from(b))?;
    }
    Ok(())
}

fn read_buckets_wire(r: &mut WireReader<'_>, depth: u8) -> Result<Vec<u16>, WireError> {
    validate_depth_wire(depth)?;
    let max_buckets = 1usize << depth;
    let count = r.read_len(1)?;
    if count == 0 || count > max_buckets {
        return Err(WireError::InvalidData);
    }
    let mut out = Vec::with_capacity(count);
    let mut prev: Option<u16> = None;
    for _ in 0..count {
        let raw = r.read_u64()?;
        let b = u16::try_from(raw).map_err(|_| WireError::InvalidData)?;
        if usize::from(b) >= max_buckets {
            return Err(WireError::InvalidData);
        }
        if let Some(p) = prev {
            if b <= p {
                return Err(WireError::InvalidData);
            }
        }
        prev = Some(b);
        out.push(b);
    }
    Ok(out)
}

impl WireEncode for SyncFrame {
    const WIRE_TAG: WireTag = WireTag::SyncFrame;

    #[allow(clippy::too_many_lines)]
    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError> {
        let target = self.target();
        if !target.is_crdt_state() {
            return Err(WireError::InvalidData);
        }
        match self {
            Self::Hello {
                depth,
                root_hash,
                max_chunk_bytes,
                ..
            } => {
                validate_depth_wire(*depth)?;
                if *max_chunk_bytes < MIN_SYNC_CHUNK_BYTES
                    || *max_chunk_bytes > MAX_SYNC_CHUNK_BYTES
                {
                    return Err(WireError::InvalidData);
                }
                w.write_u8(VARIANT_HELLO)?;
                w.write_u8(target as u8)?;
                w.write_u8(*depth)?;
                w.write_raw_bytes(root_hash)?;
                w.write_u64(*max_chunk_bytes as u64)
            }
            Self::InSync { root_hash, .. } => {
                w.write_u8(VARIANT_IN_SYNC)?;
                w.write_u8(target as u8)?;
                w.write_raw_bytes(root_hash)
            }
            Self::Probe {
                level,
                entries,
                max_chunk_bytes,
                ..
            } => {
                validate_depth_wire(*level)?;
                let max_pos = 1usize << *level;
                if entries.is_empty() || entries.len() > max_pos {
                    return Err(WireError::InvalidData);
                }
                if let Some(mc) = *max_chunk_bytes {
                    if !(MIN_SYNC_CHUNK_BYTES..=MAX_SYNC_CHUNK_BYTES).contains(&mc) {
                        return Err(WireError::InvalidData);
                    }
                }
                let mut prev: Option<u16> = None;
                for &(pos, _) in entries {
                    if usize::from(pos) >= max_pos {
                        return Err(WireError::InvalidData);
                    }
                    if let Some(p) = prev {
                        if pos <= p {
                            return Err(WireError::InvalidData);
                        }
                    }
                    prev = Some(pos);
                }
                w.write_u8(VARIANT_PROBE)?;
                w.write_u8(target as u8)?;
                w.write_u8(*level)?;
                w.write_usize(entries.len())?;
                for &(pos, hash) in entries {
                    w.write_u64(u64::from(pos))?;
                    w.write_raw_bytes(&hash)?;
                }
                match *max_chunk_bytes {
                    None => w.write_u8(0),
                    Some(mc) => {
                        w.write_u8(1)?;
                        w.write_u64(mc as u64)
                    }
                }
            }
            Self::RequestSlice { depth, buckets, .. } => {
                w.write_u8(VARIANT_REQUEST_SLICE)?;
                w.write_u8(target as u8)?;
                w.write_u8(*depth)?;
                write_buckets_wire(w, *depth, buckets)
            }
            Self::DigestSlice {
                depth,
                root_hash,
                more_batches,
                more_parts,
                part,
                buckets,
                digest_bytes,
                ..
            } => {
                if (*more_parts || *part > 0) && buckets.len() != 1 {
                    return Err(WireError::InvalidData);
                }
                let flags = u8::from(*more_batches) | (u8::from(*more_parts) << 1);
                w.write_u8(VARIANT_DIGEST_SLICE)?;
                w.write_u8(target as u8)?;
                w.write_u8(*depth)?;
                w.write_raw_bytes(root_hash)?;
                w.write_u8(flags)?;
                w.write_u64(*part)?;
                write_buckets_wire(w, *depth, buckets)?;
                w.write_bytes(digest_bytes)
            }
            Self::DeltaChunk {
                seq,
                complete,
                delta_bytes,
                ..
            } => {
                if *seq == 0 {
                    return Err(WireError::InvalidData);
                }
                w.write_u8(VARIANT_DELTA_CHUNK)?;
                w.write_u8(target as u8)?;
                w.write_u64(*seq)?;
                w.write_u8(u8::from(*complete))?;
                w.write_bytes(delta_bytes)
            }
            Self::Ack {
                seq,
                root_hash,
                slice,
                ..
            } => {
                w.write_u8(VARIANT_ACK)?;
                w.write_u8(target as u8)?;
                w.write_u64(*seq)?;
                w.write_raw_bytes(root_hash)?;
                match slice {
                    None => w.write_u8(0),
                    Some(s) => {
                        if s.more_parts && s.buckets.len() != 1 {
                            return Err(WireError::InvalidData);
                        }
                        let flags =
                            1u8 | (u8::from(s.more_batches) << 1) | (u8::from(s.more_parts) << 2);
                        w.write_u8(flags)?;
                        w.write_u8(s.depth)?;
                        write_buckets_wire(w, s.depth, &s.buckets)?;
                        w.write_bytes(&s.digest_bytes)
                    }
                }
            }
            Self::PullSlice {
                next_part,
                root_hash,
                ..
            } => {
                w.write_u8(VARIANT_PULL_SLICE)?;
                w.write_u8(target as u8)?;
                w.write_u64(*next_part)?;
                w.write_raw_bytes(root_hash)
            }
        }
    }
}

impl WireDecode for SyncFrame {
    #[allow(clippy::too_many_lines)]
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let variant = r.read_u8()?;
        let target = WireTag::from_u8(r.read_u8()?)?;
        if !target.is_crdt_state() {
            return Err(WireError::InvalidData);
        }
        match variant {
            VARIANT_HELLO => {
                let depth = r.read_u8()?;
                validate_depth_wire(depth)?;
                let root_hash = r.read_fixed_32()?;
                let raw_chunk = r.read_u64()?;
                let max_chunk_bytes =
                    usize::try_from(raw_chunk).map_err(|_| WireError::InvalidData)?;
                if !(MIN_SYNC_CHUNK_BYTES..=MAX_SYNC_CHUNK_BYTES).contains(&max_chunk_bytes) {
                    return Err(WireError::InvalidData);
                }
                Ok(Self::Hello {
                    target,
                    depth,
                    root_hash,
                    max_chunk_bytes,
                })
            }
            VARIANT_IN_SYNC => {
                let root_hash = r.read_fixed_32()?;
                Ok(Self::InSync { target, root_hash })
            }
            VARIANT_PROBE => {
                let level = r.read_u8()?;
                validate_depth_wire(level)?;
                let max_pos = 1usize << level;
                let count = r.read_len(33)?;
                if count == 0 || count > max_pos {
                    return Err(WireError::InvalidData);
                }
                let mut entries = Vec::with_capacity(count);
                let mut prev: Option<u16> = None;
                for _ in 0..count {
                    let raw_pos = r.read_u64()?;
                    let pos = u16::try_from(raw_pos).map_err(|_| WireError::InvalidData)?;
                    if usize::from(pos) >= max_pos {
                        return Err(WireError::InvalidData);
                    }
                    if let Some(p) = prev {
                        if pos <= p {
                            return Err(WireError::InvalidData);
                        }
                    }
                    prev = Some(pos);
                    let hash = r.read_fixed_32()?;
                    entries.push((pos, hash));
                }
                let max_chunk_bytes = match r.read_u8()? {
                    0 => None,
                    1 => {
                        let raw_chunk = r.read_u64()?;
                        let mc = usize::try_from(raw_chunk).map_err(|_| WireError::InvalidData)?;
                        if !(MIN_SYNC_CHUNK_BYTES..=MAX_SYNC_CHUNK_BYTES).contains(&mc) {
                            return Err(WireError::InvalidData);
                        }
                        Some(mc)
                    }
                    _ => return Err(WireError::InvalidData),
                };
                Ok(Self::Probe {
                    target,
                    level,
                    entries,
                    max_chunk_bytes,
                })
            }
            VARIANT_REQUEST_SLICE => {
                let depth = r.read_u8()?;
                let buckets = read_buckets_wire(r, depth)?;
                Ok(Self::RequestSlice {
                    target,
                    depth,
                    buckets,
                })
            }
            VARIANT_DIGEST_SLICE => {
                let depth = r.read_u8()?;
                validate_depth_wire(depth)?;
                let root_hash = r.read_fixed_32()?;
                let flags = r.read_u8()?;
                if (flags & !0x03) != 0 {
                    return Err(WireError::InvalidData);
                }
                let more_batches = (flags & 0x01) != 0;
                let more_parts = (flags & 0x02) != 0;
                let part = r.read_u64()?;
                let buckets = read_buckets_wire(r, depth)?;
                if (more_parts || part > 0) && buckets.len() != 1 {
                    return Err(WireError::InvalidData);
                }
                let digest_bytes = r.read_bytes(MAX_STRING_BYTES)?.to_vec();
                Ok(Self::DigestSlice {
                    target,
                    depth,
                    root_hash,
                    more_batches,
                    more_parts,
                    part,
                    buckets,
                    digest_bytes,
                })
            }
            VARIANT_DELTA_CHUNK => {
                let seq = r.read_u64()?;
                if seq == 0 {
                    return Err(WireError::InvalidData);
                }
                let complete = match r.read_u8()? {
                    0 => false,
                    1 => true,
                    _ => return Err(WireError::InvalidData),
                };
                let delta_bytes = r.read_bytes(MAX_STRING_BYTES)?.to_vec();
                Ok(Self::DeltaChunk {
                    target,
                    seq,
                    complete,
                    delta_bytes,
                })
            }
            VARIANT_ACK => {
                let seq = r.read_u64()?;
                let root_hash = r.read_fixed_32()?;
                let flags = r.read_u8()?;
                if (flags & !0x07) != 0 {
                    return Err(WireError::InvalidData);
                }
                let has_slice = (flags & 0x01) != 0;
                let more_batches = (flags & 0x02) != 0;
                let more_parts = (flags & 0x04) != 0;
                if !has_slice {
                    if more_batches || more_parts {
                        return Err(WireError::InvalidData);
                    }
                    return Ok(Self::Ack {
                        target,
                        seq,
                        root_hash,
                        slice: None,
                    });
                }
                let depth = r.read_u8()?;
                let buckets = read_buckets_wire(r, depth)?;
                if more_parts && buckets.len() != 1 {
                    return Err(WireError::InvalidData);
                }
                let digest_bytes = r.read_bytes(MAX_STRING_BYTES)?.to_vec();
                Ok(Self::Ack {
                    target,
                    seq,
                    root_hash,
                    slice: Some(AckSlice {
                        depth,
                        more_batches,
                        more_parts,
                        buckets,
                        digest_bytes,
                    }),
                })
            }
            VARIANT_PULL_SLICE => {
                let next_part = r.read_u64()?;
                let root_hash = r.read_fixed_32()?;
                Ok(Self::PullSlice {
                    target,
                    next_part,
                    root_hash,
                })
            }
            _ => Err(WireError::InvalidData),
        }
    }
}

/// Configuration parameters for a [`SyncSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyncConfig {
    /// Preferred Merkle tree depth (`1..=8`).
    pub depth: u8,
    /// Maximum encoded byte length of any single `SyncFrame` (`1024..=1 MiB`).
    pub max_chunk_bytes: usize,
    /// Maximum `Hello` frames accepted by a responder within one session.
    pub max_hellos_per_session: u32,
    /// Maximum cumulative digest-slice payload bytes accepted in one session
    /// across both initial `DigestSlice` and `Ack` slices (`1..=16 MiB`).
    pub max_session_slice_bytes: usize,
}

impl Default for SyncConfig {
    fn default() -> Self {
        Self {
            depth: DEFAULT_MERKLE_DEPTH,
            max_chunk_bytes: 512 * 1024,
            max_hellos_per_session: DEFAULT_MAX_HELLOS_PER_SESSION,
            max_session_slice_bytes: DEFAULT_MAX_SESSION_SLICE_BYTES,
        }
    }
}

impl SyncConfig {
    fn validate(&self) -> Result<(), SyncError> {
        if self.depth == 0 || self.depth > MAX_MERKLE_DEPTH {
            return Err(SyncError::InvalidDepth);
        }
        if !(MIN_SYNC_CHUNK_BYTES..=MAX_SYNC_CHUNK_BYTES).contains(&self.max_chunk_bytes) {
            return Err(SyncError::InvalidChunkSize);
        }
        if self.max_session_slice_bytes == 0 || self.max_session_slice_bytes > MAX_WIRE_BYTES {
            return Err(SyncError::InvalidChunkSize);
        }
        Ok(())
    }
}

/// Summary statistics from a completed [`sync_unidirectional`] run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SyncStats {
    /// Total wire frames exchanged.
    pub frames: usize,
    /// Total encoded `SyncFrame` bytes exchanged across both directions.
    pub wire_bytes: usize,
    /// Number of Merkle negotiation rounds executed.
    pub negotiation_rounds: u32,
    /// Number of digest slice frames sent (including Ack slices and continuations).
    pub slice_frames: usize,
    /// Number of `DeltaChunk` frames sent.
    pub delta_chunks: usize,
    /// `true` iff the session terminated on the 1-RTT `InSync` fast path.
    pub in_sync: bool,
}

const fn uleb_len(mut v: u64) -> usize {
    let mut n = 1usize;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

fn slice_frame_overhead(buckets: &[u16], seq_or_part: u64, payload_len: usize) -> usize {
    let mut n = 42usize
        + uleb_len(seq_or_part)
        + uleb_len(buckets.len() as u64)
        + uleb_len(payload_len as u64);
    for &b in buckets {
        n += uleb_len(u64::from(b));
    }
    n
}

fn delta_chunk_overhead(seq: u64, payload_len: usize) -> usize {
    9usize + uleb_len(seq) + uleb_len(payload_len as u64)
}

fn derive_max_delta_chunks(total_weight: usize, agreed_max_chunk: usize) -> usize {
    let denom = (agreed_max_chunk / 4).max(1);
    (total_weight / denom).saturating_add(64).max(256)
}

fn derive_max_slice_frames(agreed_max_chunk: usize) -> usize {
    let min_payload = agreed_max_chunk
        .saturating_sub(MAX_SLICE_FRAME_OVERHEAD)
        .max(1);
    (MAX_WIRE_BYTES / min_payload).saturating_add(256)
}

#[derive(Clone, Debug)]
struct QueuedSlice {
    buckets: Vec<u16>,
    part: u64,
    more_batches: bool,
    more_parts: bool,
    digest_bytes: Vec<u8>,
}

fn split_slice_batches<T: SyncableCrdt>(
    full_digest: &T::Digest,
    depth: u8,
    buckets: &[u16],
    agreed_max_chunk: usize,
    ack_seq: Option<u64>,
) -> Result<VecDeque<QueuedSlice>, SyncError>
where
    T::Digest: WireEncode + WireDecode,
{
    let mut raw_batches: Vec<(Vec<u16>, Vec<u8>)> = Vec::new();
    let mut stack: Vec<(usize, usize)> = vec![(0, buckets.len())];
    while let Some((lo, hi)) = stack.pop() {
        let slice = &buckets[lo..hi];
        let sub = T::filter_digest_buckets(full_digest, depth, slice);
        let enc = sub.encode_to_vec()?;
        let seq_or_part = if raw_batches.is_empty() {
            ack_seq.unwrap_or(0)
        } else {
            0
        };
        let fits =
            slice_frame_overhead(slice, seq_or_part, enc.len()) + enc.len() <= agreed_max_chunk;
        if fits || slice.len() == 1 {
            raw_batches.push((slice.to_vec(), enc));
        } else {
            let mid = lo + (hi - lo) / 2;
            stack.push((mid, hi));
            stack.push((lo, mid));
        }
    }

    let mut queue = VecDeque::new();
    let batch_count = raw_batches.len();
    for (batch_idx, (batch_buckets, enc)) in raw_batches.into_iter().enumerate() {
        let more_batches = batch_idx + 1 < batch_count;
        let is_first = queue.is_empty();
        let first_seq_or_part = if is_first { ack_seq.unwrap_or(0) } else { 0 };
        let fits_single = slice_frame_overhead(&batch_buckets, first_seq_or_part, enc.len())
            + enc.len()
            <= agreed_max_chunk;
        if fits_single {
            queue.push_back(QueuedSlice {
                buckets: batch_buckets,
                part: 0,
                more_batches,
                more_parts: false,
                digest_bytes: enc,
            });
            continue;
        }
        // Single bucket exceeding one frame: split into guaranteed non-empty parts.
        let mut offset = 0usize;
        let mut part = 0u64;
        while offset < enc.len() {
            let seq_or_part = if queue.is_empty() {
                ack_seq.unwrap_or(0)
            } else {
                part
            };
            let overhead = slice_frame_overhead(&batch_buckets, seq_or_part, agreed_max_chunk);
            if overhead >= agreed_max_chunk {
                return Err(SyncError::InvalidChunkSize);
            }
            let cap = (agreed_max_chunk - overhead).min(MAX_STRING_BYTES);
            let remaining = enc.len() - offset;
            let take = cap.min(remaining);
            if take == 0 {
                return Err(SyncError::InvalidChunkSize);
            }
            let next_offset = offset + take;
            let more_parts = next_offset < enc.len();
            queue.push_back(QueuedSlice {
                buckets: batch_buckets.clone(),
                part,
                more_batches,
                more_parts,
                digest_bytes: enc[offset..next_offset].to_vec(),
            });
            offset = next_offset;
            part += 1;
        }
    }
    Ok(queue)
}

fn expand_to_leaves(nodes: &[u16], level: u8, depth: u8) -> Vec<u16> {
    if level >= depth {
        return nodes.to_vec();
    }
    let shift = depth - level;
    let fanout = 1u16 << shift;
    let mut out = Vec::with_capacity(nodes.len() * usize::from(fanout));
    for &pos in nodes {
        let base = pos << shift;
        for c in 0..fanout {
            out.push(base + c);
        }
    }
    out
}

#[derive(Clone, Debug)]
struct SliceReassembler<D> {
    depth: u8,
    root_hash: [u8; 32],
    allowed_buckets: Option<Vec<u16>>,
    exact_required: bool,
    seen_mask: [u64; 4],
    covered_buckets: Vec<u16>,
    in_progress_bucket: Option<u16>,
    expected_part: u64,
    part_buf: Vec<u8>,
    batches: Vec<D>,
}

impl<D: WireDecode> SliceReassembler<D> {
    fn new(
        depth: u8,
        root_hash: [u8; 32],
        allowed_buckets: Option<Vec<u16>>,
        exact_required: bool,
    ) -> Self {
        Self {
            depth,
            root_hash,
            allowed_buckets,
            exact_required,
            seen_mask: [0u64; 4],
            covered_buckets: Vec::new(),
            in_progress_bucket: None,
            expected_part: 0,
            part_buf: Vec::new(),
            batches: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push<T: SyncableCrdt<Digest = D>>(
        &mut self,
        depth: u8,
        root_hash: [u8; 32],
        more_batches: bool,
        more_parts: bool,
        part: u64,
        buckets: &[u16],
        digest_bytes: &[u8],
        session_slice_bytes: &mut usize,
        max_session_slice_bytes: usize,
    ) -> Result<bool, SyncError> {
        if depth != self.depth {
            return Err(SyncError::InvalidDepth);
        }
        if root_hash != self.root_hash {
            return Err(SyncError::DigestRootMismatch);
        }
        if buckets.is_empty() || bucket_bitset(depth, buckets).is_none() {
            return Err(SyncError::InvalidSlice);
        }
        if (more_parts || part > 0) && buckets.len() != 1 {
            return Err(SyncError::ProtocolViolation);
        }
        if (more_parts || part > 0) && digest_bytes.is_empty() {
            return Err(SyncError::ProtocolViolation);
        }
        if let Some(allowed) = &self.allowed_buckets {
            for &b in buckets {
                if allowed.binary_search(&b).is_err() {
                    return Err(SyncError::InvalidSlice);
                }
            }
        }
        let next_session_bytes = session_slice_bytes
            .checked_add(digest_bytes.len())
            .ok_or(SyncError::Wire(WireError::PayloadTooLarge))?;
        if next_session_bytes > max_session_slice_bytes {
            return Err(SyncError::Wire(WireError::PayloadTooLarge));
        }
        *session_slice_bytes = next_session_bytes;

        let complete_raw = if let Some(active_bucket) = self.in_progress_bucket {
            if buckets.len() != 1 || buckets[0] != active_bucket || part != self.expected_part {
                return Err(SyncError::ProtocolViolation);
            }
            let new_len = self
                .part_buf
                .len()
                .checked_add(digest_bytes.len())
                .ok_or(SyncError::Wire(WireError::PayloadTooLarge))?;
            if new_len > MAX_WIRE_BYTES {
                return Err(SyncError::Wire(WireError::PayloadTooLarge));
            }
            self.part_buf.extend_from_slice(digest_bytes);
            if more_parts {
                self.expected_part += 1;
                return Ok(false);
            }
            self.in_progress_bucket = None;
            self.expected_part = 0;
            core::mem::take(&mut self.part_buf)
        } else {
            if part != 0 {
                return Err(SyncError::ProtocolViolation);
            }
            for &b in buckets {
                if bucket_in_bitset(&self.seen_mask, b) {
                    return Err(SyncError::InvalidSlice);
                }
            }
            if more_parts {
                self.in_progress_bucket = Some(buckets[0]);
                self.expected_part = 1;
                self.part_buf.clear();
                self.part_buf.extend_from_slice(digest_bytes);
                return Ok(false);
            }
            digest_bytes.to_vec()
        };

        for &b in buckets {
            if bucket_in_bitset(&self.seen_mask, b) {
                return Err(SyncError::InvalidSlice);
            }
            self.seen_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
            self.covered_buckets.push(b);
        }

        let decoded = D::decode_from_slice(&complete_raw)?;
        if !T::digest_all_replicas_in_buckets(&decoded, depth, buckets) {
            return Err(SyncError::InvalidSlice);
        }
        self.batches.push(decoded);

        if more_batches {
            Ok(false)
        } else {
            self.covered_buckets.sort_unstable();
            if self.exact_required {
                if let Some(allowed) = &self.allowed_buckets {
                    if &self.covered_buckets != allowed {
                        return Err(SyncError::InvalidSlice);
                    }
                }
            }
            Ok(true)
        }
    }

    fn finish<T: SyncableCrdt<Digest = D>>(self) -> Result<(Vec<u16>, D), SyncError> {
        let digest = T::merge_digests(self.batches).ok_or(SyncError::InvalidSlice)?;
        Ok((self.covered_buckets, digest))
    }
}

#[derive(Clone, Debug)]
enum SessionState<D> {
    InitReady,
    InitWaitHelloReply {
        my_root: [u8; 32],
    },
    InitWaitProbe {
        my_root: [u8; 32],
        last_level: u8,
        last_sent: Vec<u16>,
    },
    InitWaitInitialSlice {
        my_root: [u8; 32],
        allowed_buckets: Vec<u16>,
        exact_required: bool,
        reassembler: Option<SliceReassembler<D>>,
    },
    InitWaitAck {
        my_root: [u8; 32],
        peer_digest: D,
        sent_seq: u64,
        sent_complete: bool,
        max_delta_chunks: usize,
        reassembler: Option<SliceReassembler<D>>,
    },
    RespIdle,
    RespWaitProbe {
        agreed_depth: u8,
        agreed_max_chunk: usize,
        last_level: u8,
        last_sent: Vec<u16>,
    },
    RespWaitRequestSlice {
        agreed_depth: u8,
        agreed_max_chunk: usize,
        allowed_buckets: Vec<u16>,
    },
    RespSendingSlices {
        agreed_depth: u8,
        agreed_max_chunk: usize,
        root_hash: [u8; 32],
        next_delta_seq: u64,
        queue: VecDeque<QueuedSlice>,
    },
    RespWaitDeltaChunk {
        agreed_depth: u8,
        agreed_max_chunk: usize,
        expected_seq: u64,
    },
    Done {
        is_responder: bool,
    },
}

/// Stateful, fail-closed turn-by-turn anti-entropy synchronization session.
///
/// The `Initiator` brings the `Responder` to `Responder ⊔ Initiator`. Run two
/// sessions back-to-back (or call [`sync_bidirectional`]) for symmetric convergence.
#[derive(Clone, Debug)]
pub struct SyncSession<T: SyncableCrdt>
where
    T::Digest: WireEncode + WireDecode,
{
    cfg: SyncConfig,
    agreed_max_chunk: usize,
    state: SessionState<T::Digest>,
    cache: MerkleCache,
    negotiation_rounds: u32,
    slice_frames: usize,
    slice_bytes_received: usize,
    delta_chunks: usize,
    hellos_seen: u32,
    in_sync_fast_path: bool,
}

impl<T: SyncableCrdt> SyncSession<T>
where
    T::Digest: WireEncode + WireDecode,
{
    /// Creates a new `Initiator` (sender) session.
    pub fn new_initiator(cfg: SyncConfig) -> Result<Self, SyncError> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            agreed_max_chunk: cfg.max_chunk_bytes,
            state: SessionState::InitReady,
            cache: MerkleCache::new(),
            negotiation_rounds: 0,
            slice_frames: 0,
            slice_bytes_received: 0,
            delta_chunks: 0,
            hellos_seen: 0,
            in_sync_fast_path: false,
        })
    }

    /// Creates a new `Responder` (receiver) session.
    pub fn new_responder(cfg: SyncConfig) -> Result<Self, SyncError> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            agreed_max_chunk: cfg.max_chunk_bytes,
            state: SessionState::RespIdle,
            cache: MerkleCache::new(),
            negotiation_rounds: 0,
            slice_frames: 0,
            slice_bytes_received: 0,
            delta_chunks: 0,
            hellos_seen: 0,
            in_sync_fast_path: false,
        })
    }

    /// Returns the negotiated maximum frame byte size active for this session.
    pub const fn agreed_max_chunk_bytes(&self) -> usize {
        self.agreed_max_chunk
    }

    /// Returns cumulative digest-slice payload bytes accepted in this session.
    pub const fn slice_bytes_received(&self) -> usize {
        self.slice_bytes_received
    }

    /// Returns `true` when the session has completed cleanly.
    pub const fn is_done(&self) -> bool {
        matches!(self.state, SessionState::Done { .. })
    }

    /// Returns the number of Merkle negotiation rounds executed so far.
    pub const fn negotiation_rounds(&self) -> u32 {
        self.negotiation_rounds
    }

    /// Returns the number of slice frames handled so far.
    pub const fn slice_frames(&self) -> usize {
        self.slice_frames
    }

    /// Returns the number of `DeltaChunk` frames handled so far.
    pub const fn delta_chunks(&self) -> usize {
        self.delta_chunks
    }

    /// Returns `true` if the session completed via the 1-RTT `InSync` fast path.
    pub const fn in_sync_fast_path(&self) -> bool {
        self.in_sync_fast_path
    }

    /// Starts an `Initiator` session, returning the initial `Hello` frame.
    pub fn start(&mut self, state: &T) -> Result<SyncFrame, SyncError> {
        let mut cache = core::mem::take(&mut self.cache);
        let res = self.start_with_cache(state, &mut cache);
        self.cache = cache;
        res
    }

    /// Starts an `Initiator` session using a caller-supplied [`MerkleCache`].
    pub fn start_with_cache(
        &mut self,
        state: &T,
        cache: &mut MerkleCache,
    ) -> Result<SyncFrame, SyncError> {
        if !matches!(self.state, SessionState::InitReady) {
            return Err(SyncError::ProtocolViolation);
        }
        let tree = cache.get_or_build(state, self.cfg.depth)?;
        let my_root = tree.root();
        self.negotiation_rounds = 1;
        self.state = SessionState::InitWaitHelloReply { my_root };
        Ok(SyncFrame::Hello {
            target: T::WIRE_TAG,
            depth: self.cfg.depth,
            root_hash: my_root,
            max_chunk_bytes: self.cfg.max_chunk_bytes,
        })
    }

    /// Processes an incoming [`SyncFrame`] for either role using the session's
    /// internal [`MerkleCache`].
    pub fn step(
        &mut self,
        state: &mut T,
        incoming: &SyncFrame,
    ) -> Result<Option<SyncFrame>, SyncError> {
        let mut cache = core::mem::take(&mut self.cache);
        let res = self.step_with_cache(state, incoming, &mut cache);
        self.cache = cache;
        res
    }

    /// Processes an incoming [`SyncFrame`] for an `Initiator` (read-only state)
    /// using the session's internal [`MerkleCache`].
    pub fn step_initiator(
        &mut self,
        state: &T,
        incoming: &SyncFrame,
    ) -> Result<Option<SyncFrame>, SyncError> {
        let mut cache = core::mem::take(&mut self.cache);
        let res = self.step_initiator_with_cache(state, incoming, &mut cache);
        self.cache = cache;
        res
    }

    /// Processes an incoming [`SyncFrame`] for either role using an external
    /// [`MerkleCache`].
    pub fn step_with_cache(
        &mut self,
        state: &mut T,
        incoming: &SyncFrame,
        cache: &mut MerkleCache,
    ) -> Result<Option<SyncFrame>, SyncError> {
        if incoming.target() != T::WIRE_TAG {
            return Err(SyncError::TagMismatch);
        }
        let is_responder = matches!(
            self.state,
            SessionState::RespIdle
                | SessionState::RespWaitProbe { .. }
                | SessionState::RespWaitRequestSlice { .. }
                | SessionState::RespSendingSlices { .. }
                | SessionState::RespWaitDeltaChunk { .. }
                | SessionState::Done { is_responder: true }
        );
        if is_responder {
            self.step_responder_with_cache(state, incoming, cache)
        } else {
            self.step_initiator_with_cache(state, incoming, cache)
        }
    }

    fn bump_negotiation(&mut self) -> Result<(), SyncError> {
        self.negotiation_rounds = self.negotiation_rounds.saturating_add(1);
        if self.negotiation_rounds > MAX_NEGOTIATION_ROUNDS {
            return Err(SyncError::NegotiationLimitExceeded);
        }
        Ok(())
    }

    fn emit_delta_chunk(
        &mut self,
        state: &T,
        my_root: [u8; 32],
        peer_digest: T::Digest,
        seq: u64,
        max_delta_chunks: usize,
    ) -> Result<SyncFrame, SyncError> {
        if self.delta_chunks >= max_delta_chunks {
            return Err(SyncError::ChunkLimitExceeded);
        }
        let agreed_max_chunk = self.agreed_max_chunk;
        let max_overhead = delta_chunk_overhead(seq, agreed_max_chunk);
        if max_overhead >= agreed_max_chunk {
            return Err(SyncError::InvalidChunkSize);
        }
        let mut budget = agreed_max_chunk - max_overhead;
        loop {
            let (delta, mut complete) = state.delta_since_weighted(&peer_digest, budget);
            if delta.is_bottom() {
                complete = true;
            }
            let delta_bytes = delta.encode_to_vec()?;
            let frame_len = delta_chunk_overhead(seq, delta_bytes.len()) + delta_bytes.len();
            if frame_len <= agreed_max_chunk {
                self.delta_chunks += 1;
                self.state = SessionState::InitWaitAck {
                    my_root,
                    peer_digest,
                    sent_seq: seq,
                    sent_complete: complete,
                    max_delta_chunks,
                    reassembler: None,
                };
                return Ok(SyncFrame::DeltaChunk {
                    target: T::WIRE_TAG,
                    seq,
                    complete,
                    delta_bytes,
                });
            }
            if budget <= 1 {
                return Err(SyncError::InvalidChunkSize);
            }
            budget /= 2;
        }
    }

    /// Processes an incoming [`SyncFrame`] for an `Initiator` using an external
    /// [`MerkleCache`].
    #[allow(clippy::too_many_lines)]
    pub fn step_initiator_with_cache(
        &mut self,
        state: &T,
        incoming: &SyncFrame,
        cache: &mut MerkleCache,
    ) -> Result<Option<SyncFrame>, SyncError> {
        if incoming.target() != T::WIRE_TAG {
            return Err(SyncError::TagMismatch);
        }
        if incoming.encoded_len() > self.agreed_max_chunk {
            return Err(SyncError::InvalidChunkSize);
        }
        let depth = self.cfg.depth;
        let max_slice_frames = derive_max_slice_frames(self.agreed_max_chunk);
        let max_session_slice_bytes = self.cfg.max_session_slice_bytes;

        match &mut self.state {
            SessionState::InitWaitHelloReply { my_root } => {
                let my_root = *my_root;
                match incoming {
                    SyncFrame::InSync { root_hash, .. } => {
                        if *root_hash != my_root {
                            return Err(SyncError::DigestRootMismatch);
                        }
                        self.in_sync_fast_path = true;
                        self.state = SessionState::Done {
                            is_responder: false,
                        };
                        Ok(None)
                    }
                    SyncFrame::Probe {
                        level,
                        entries,
                        max_chunk_bytes,
                        ..
                    } => {
                        let Some(peer_agreed) = *max_chunk_bytes else {
                            return Err(SyncError::ProtocolViolation);
                        };
                        if !(MIN_SYNC_CHUNK_BYTES..=self.cfg.max_chunk_bytes).contains(&peer_agreed)
                        {
                            return Err(SyncError::InvalidChunkSize);
                        }
                        if incoming.encoded_len() > peer_agreed {
                            return Err(SyncError::InvalidChunkSize);
                        }
                        self.agreed_max_chunk = peer_agreed;

                        let expected_level = PROBE_STRIDE.min(depth);
                        if *level != expected_level {
                            return Err(SyncError::ProtocolViolation);
                        }
                        let expected_count = 1usize << expected_level;
                        if entries.len() != expected_count {
                            return Err(SyncError::ProtocolViolation);
                        }
                        let my_tree = cache.get_or_build(state, depth)?;
                        let mut diffs = Vec::new();
                        for (idx, &(pos, hash)) in entries.iter().enumerate() {
                            if usize::from(pos) != idx {
                                return Err(SyncError::ProtocolViolation);
                            }
                            let local = my_tree
                                .node_at(*level, pos)
                                .ok_or(SyncError::InvalidDepth)?;
                            if local != hash {
                                diffs.push(pos);
                            }
                        }
                        if diffs.is_empty() {
                            return Err(SyncError::DigestRootMismatch);
                        }
                        self.bump_negotiation()?;
                        if *level == depth {
                            self.state = SessionState::InitWaitInitialSlice {
                                my_root,
                                allowed_buckets: diffs.clone(),
                                exact_required: true,
                                reassembler: None,
                            };
                            Ok(Some(SyncFrame::RequestSlice {
                                target: T::WIRE_TAG,
                                depth,
                                buckets: diffs,
                            }))
                        } else {
                            let next_level = (*level + PROBE_STRIDE).min(depth);
                            let stride = next_level - *level;
                            let fanout = 1u16 << stride;
                            let mut next_entries =
                                Vec::with_capacity(diffs.len() * usize::from(fanout));
                            let mut sent_pos =
                                Vec::with_capacity(diffs.len() * usize::from(fanout));
                            for &parent in &diffs {
                                let base = parent << stride;
                                for c in 0..fanout {
                                    let child = base + c;
                                    let h = my_tree
                                        .node_at(next_level, child)
                                        .ok_or(SyncError::InvalidDepth)?;
                                    next_entries.push((child, h));
                                    sent_pos.push(child);
                                }
                            }
                            let probe_frame = SyncFrame::Probe {
                                target: T::WIRE_TAG,
                                level: next_level,
                                entries: next_entries,
                                max_chunk_bytes: None,
                            };
                            if probe_frame.encoded_len() > self.agreed_max_chunk {
                                let leaf_buckets = expand_to_leaves(&diffs, *level, depth);
                                self.state = SessionState::InitWaitInitialSlice {
                                    my_root,
                                    allowed_buckets: leaf_buckets.clone(),
                                    exact_required: true,
                                    reassembler: None,
                                };
                                return Ok(Some(SyncFrame::RequestSlice {
                                    target: T::WIRE_TAG,
                                    depth,
                                    buckets: leaf_buckets,
                                }));
                            }
                            if next_level == depth {
                                self.state = SessionState::InitWaitInitialSlice {
                                    my_root,
                                    allowed_buckets: sent_pos,
                                    exact_required: false,
                                    reassembler: None,
                                };
                            } else {
                                self.state = SessionState::InitWaitProbe {
                                    my_root,
                                    last_level: next_level,
                                    last_sent: sent_pos,
                                };
                            }
                            Ok(Some(probe_frame))
                        }
                    }
                    _ => Err(SyncError::ProtocolViolation),
                }
            }
            SessionState::InitWaitProbe {
                my_root,
                last_level,
                last_sent,
            } => {
                let my_root = *my_root;
                let last_level = *last_level;
                let last_sent = last_sent.clone();
                if let SyncFrame::DigestSlice {
                    depth: s_depth,
                    root_hash,
                    more_batches,
                    more_parts,
                    part,
                    buckets,
                    digest_bytes,
                    ..
                } = incoming
                {
                    if *s_depth != depth {
                        return Err(SyncError::InvalidDepth);
                    }
                    self.slice_frames += 1;
                    if self.slice_frames > max_slice_frames {
                        return Err(SyncError::ChunkLimitExceeded);
                    }
                    let allowed_buckets = expand_to_leaves(&last_sent, last_level, depth);
                    let mut reasm = SliceReassembler::new(
                        depth,
                        *root_hash,
                        Some(allowed_buckets.clone()),
                        false,
                    );
                    let done = reasm.push::<T>(
                        *s_depth,
                        *root_hash,
                        *more_batches,
                        *more_parts,
                        *part,
                        buckets,
                        digest_bytes,
                        &mut self.slice_bytes_received,
                        max_session_slice_bytes,
                    )?;
                    if !done {
                        self.state = SessionState::InitWaitInitialSlice {
                            my_root,
                            allowed_buckets,
                            exact_required: false,
                            reassembler: Some(reasm),
                        };
                        let next_part = if *more_parts { *part + 1 } else { 0 };
                        return Ok(Some(SyncFrame::PullSlice {
                            target: T::WIRE_TAG,
                            next_part,
                            root_hash: my_root,
                        }));
                    }
                    let peer_root = reasm.root_hash;
                    let (covered, peer_slice) = reasm.finish::<T>()?;
                    let my_digest = state.digest();
                    let peer_digest = T::union_digests(
                        &T::exclude_digest_buckets(&my_digest, depth, &covered),
                        &peer_slice,
                    );
                    let recon_root = T::merkle_of_digest(depth, &peer_digest)?.root();
                    if recon_root != peer_root {
                        return Err(SyncError::DigestRootMismatch);
                    }
                    let max_delta_chunks =
                        derive_max_delta_chunks(state.sync_weight(), self.agreed_max_chunk);
                    let frame =
                        self.emit_delta_chunk(state, my_root, peer_digest, 1, max_delta_chunks)?;
                    return Ok(Some(frame));
                }
                let SyncFrame::Probe {
                    level,
                    entries,
                    max_chunk_bytes,
                    ..
                } = incoming
                else {
                    return Err(SyncError::ProtocolViolation);
                };
                if max_chunk_bytes.is_some() {
                    return Err(SyncError::ProtocolViolation);
                }
                let expected_level = (last_level + PROBE_STRIDE).min(depth);
                if *level != expected_level || entries.is_empty() {
                    return Err(SyncError::ProtocolViolation);
                }
                let stride_in = *level - last_level;
                let my_tree = cache.get_or_build(state, depth)?;
                let mut diffs = Vec::new();
                let mut prev: Option<u16> = None;
                for &(pos, hash) in entries {
                    if let Some(p) = prev {
                        if pos <= p {
                            return Err(SyncError::ProtocolViolation);
                        }
                    }
                    prev = Some(pos);
                    let parent = pos >> stride_in;
                    if last_sent.binary_search(&parent).is_err() {
                        return Err(SyncError::ProtocolViolation);
                    }
                    let local = my_tree
                        .node_at(*level, pos)
                        .ok_or(SyncError::InvalidDepth)?;
                    if local != hash {
                        diffs.push(pos);
                    }
                }
                if diffs.is_empty() {
                    return Err(SyncError::DigestRootMismatch);
                }
                self.bump_negotiation()?;
                if *level == depth {
                    self.state = SessionState::InitWaitInitialSlice {
                        my_root,
                        allowed_buckets: diffs.clone(),
                        exact_required: true,
                        reassembler: None,
                    };
                    Ok(Some(SyncFrame::RequestSlice {
                        target: T::WIRE_TAG,
                        depth,
                        buckets: diffs,
                    }))
                } else {
                    let next_level = (*level + PROBE_STRIDE).min(depth);
                    let stride = next_level - *level;
                    let fanout = 1u16 << stride;
                    let mut next_entries = Vec::with_capacity(diffs.len() * usize::from(fanout));
                    let mut sent_pos = Vec::with_capacity(diffs.len() * usize::from(fanout));
                    for &parent in &diffs {
                        let base = parent << stride;
                        for c in 0..fanout {
                            let child = base + c;
                            let h = my_tree
                                .node_at(next_level, child)
                                .ok_or(SyncError::InvalidDepth)?;
                            next_entries.push((child, h));
                            sent_pos.push(child);
                        }
                    }
                    let probe_frame = SyncFrame::Probe {
                        target: T::WIRE_TAG,
                        level: next_level,
                        entries: next_entries,
                        max_chunk_bytes: None,
                    };
                    if probe_frame.encoded_len() > self.agreed_max_chunk {
                        let leaf_buckets = expand_to_leaves(&diffs, *level, depth);
                        self.state = SessionState::InitWaitInitialSlice {
                            my_root,
                            allowed_buckets: leaf_buckets.clone(),
                            exact_required: true,
                            reassembler: None,
                        };
                        return Ok(Some(SyncFrame::RequestSlice {
                            target: T::WIRE_TAG,
                            depth,
                            buckets: leaf_buckets,
                        }));
                    }
                    if next_level == depth {
                        self.state = SessionState::InitWaitInitialSlice {
                            my_root,
                            allowed_buckets: sent_pos,
                            exact_required: false,
                            reassembler: None,
                        };
                    } else {
                        self.state = SessionState::InitWaitProbe {
                            my_root,
                            last_level: next_level,
                            last_sent: sent_pos,
                        };
                    }
                    Ok(Some(probe_frame))
                }
            }
            SessionState::InitWaitInitialSlice {
                my_root,
                allowed_buckets,
                exact_required,
                reassembler,
            } => {
                let SyncFrame::DigestSlice {
                    depth: s_depth,
                    root_hash,
                    more_batches,
                    more_parts,
                    part,
                    buckets,
                    digest_bytes,
                    ..
                } = incoming
                else {
                    return Err(SyncError::ProtocolViolation);
                };
                if *s_depth != depth {
                    return Err(SyncError::InvalidDepth);
                }
                self.slice_frames += 1;
                if self.slice_frames > max_slice_frames {
                    return Err(SyncError::ChunkLimitExceeded);
                }
                let my_root = *my_root;
                let reasm = reassembler.get_or_insert_with(|| {
                    SliceReassembler::new(
                        depth,
                        *root_hash,
                        Some(allowed_buckets.clone()),
                        *exact_required,
                    )
                });
                let done = reasm.push::<T>(
                    *s_depth,
                    *root_hash,
                    *more_batches,
                    *more_parts,
                    *part,
                    buckets,
                    digest_bytes,
                    &mut self.slice_bytes_received,
                    max_session_slice_bytes,
                )?;
                if !done {
                    let next_part = if *more_parts { *part + 1 } else { 0 };
                    return Ok(Some(SyncFrame::PullSlice {
                        target: T::WIRE_TAG,
                        next_part,
                        root_hash: my_root,
                    }));
                }
                let Some(finished) = reassembler.take() else {
                    return Err(SyncError::ProtocolViolation);
                };
                let peer_root = finished.root_hash;
                let (covered, peer_slice) = finished.finish::<T>()?;
                let my_digest = state.digest();
                let peer_digest = T::union_digests(
                    &T::exclude_digest_buckets(&my_digest, depth, &covered),
                    &peer_slice,
                );
                let recon_root = T::merkle_of_digest(depth, &peer_digest)?.root();
                if recon_root != peer_root {
                    return Err(SyncError::DigestRootMismatch);
                }
                let max_delta_chunks =
                    derive_max_delta_chunks(state.sync_weight(), self.agreed_max_chunk);
                let frame =
                    self.emit_delta_chunk(state, my_root, peer_digest, 1, max_delta_chunks)?;
                Ok(Some(frame))
            }
            SessionState::InitWaitAck {
                my_root,
                peer_digest,
                sent_seq,
                sent_complete,
                max_delta_chunks,
                reassembler,
            } => {
                let my_root = *my_root;
                let sent_seq = *sent_seq;
                let sent_complete = *sent_complete;
                let max_delta_chunks = *max_delta_chunks;
                let ack_slice_cap = max_slice_frames.saturating_add(max_delta_chunks);

                let finished = match incoming {
                    SyncFrame::Ack {
                        seq,
                        root_hash,
                        slice,
                        ..
                    } => {
                        if reassembler.is_some() || *seq != sent_seq {
                            return Err(SyncError::ProtocolViolation);
                        }
                        if sent_complete {
                            if slice.is_some() {
                                return Err(SyncError::ProtocolViolation);
                            }
                            self.state = SessionState::Done {
                                is_responder: false,
                            };
                            return Ok(None);
                        }
                        let Some(ack_slice) = slice else {
                            return Err(SyncError::NoProgress);
                        };
                        if ack_slice.depth != depth {
                            return Err(SyncError::InvalidDepth);
                        }
                        self.slice_frames += 1;
                        if self.slice_frames > ack_slice_cap {
                            return Err(SyncError::ChunkLimitExceeded);
                        }
                        let mut reasm = SliceReassembler::new(depth, *root_hash, None, false);
                        let done = reasm.push::<T>(
                            ack_slice.depth,
                            *root_hash,
                            ack_slice.more_batches,
                            ack_slice.more_parts,
                            0,
                            &ack_slice.buckets,
                            &ack_slice.digest_bytes,
                            &mut self.slice_bytes_received,
                            max_session_slice_bytes,
                        )?;
                        if !done {
                            *reassembler = Some(reasm);
                            let next_part = u64::from(ack_slice.more_parts);
                            return Ok(Some(SyncFrame::PullSlice {
                                target: T::WIRE_TAG,
                                next_part,
                                root_hash: my_root,
                            }));
                        }
                        reasm
                    }
                    SyncFrame::DigestSlice {
                        depth: s_depth,
                        root_hash,
                        more_batches,
                        more_parts,
                        part,
                        buckets,
                        digest_bytes,
                        ..
                    } => {
                        if sent_complete {
                            return Err(SyncError::ProtocolViolation);
                        }
                        let Some(reasm) = reassembler.as_mut() else {
                            return Err(SyncError::ProtocolViolation);
                        };
                        self.slice_frames += 1;
                        if self.slice_frames > ack_slice_cap {
                            return Err(SyncError::ChunkLimitExceeded);
                        }
                        let done = reasm.push::<T>(
                            *s_depth,
                            *root_hash,
                            *more_batches,
                            *more_parts,
                            *part,
                            buckets,
                            digest_bytes,
                            &mut self.slice_bytes_received,
                            max_session_slice_bytes,
                        )?;
                        if !done {
                            let next_part = if *more_parts { *part + 1 } else { 0 };
                            return Ok(Some(SyncFrame::PullSlice {
                                target: T::WIRE_TAG,
                                next_part,
                                root_hash: my_root,
                            }));
                        }
                        match reassembler.take() {
                            Some(r) => r,
                            None => return Err(SyncError::ProtocolViolation),
                        }
                    }
                    _ => return Err(SyncError::ProtocolViolation),
                };

                let ack_root = finished.root_hash;
                let (touched, touched_slice) = finished.finish::<T>()?;
                let new_peer_digest = T::union_digests(
                    &T::exclude_digest_buckets(peer_digest, depth, &touched),
                    &touched_slice,
                );
                if new_peer_digest == *peer_digest {
                    return Err(SyncError::NoProgress);
                }
                let recon_root = T::merkle_of_digest(depth, &new_peer_digest)?.root();
                if recon_root != ack_root {
                    return Err(SyncError::DigestRootMismatch);
                }
                let next_seq = sent_seq + 1;
                let frame = self.emit_delta_chunk(
                    state,
                    my_root,
                    new_peer_digest,
                    next_seq,
                    max_delta_chunks,
                )?;
                Ok(Some(frame))
            }
            _ => Err(SyncError::ProtocolViolation),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn step_responder_with_cache(
        &mut self,
        state: &mut T,
        incoming: &SyncFrame,
        cache: &mut MerkleCache,
    ) -> Result<Option<SyncFrame>, SyncError> {
        if let SyncFrame::Hello {
            depth,
            root_hash,
            max_chunk_bytes,
            ..
        } = incoming
        {
            self.hellos_seen = self.hellos_seen.saturating_add(1);
            if self.hellos_seen > self.cfg.max_hellos_per_session {
                return Err(SyncError::RateLimited);
            }
            if *depth == 0 || *depth > MAX_MERKLE_DEPTH {
                return Err(SyncError::InvalidDepth);
            }
            if !(MIN_SYNC_CHUNK_BYTES..=MAX_SYNC_CHUNK_BYTES).contains(max_chunk_bytes) {
                return Err(SyncError::InvalidChunkSize);
            }
            let agreed_depth = *depth;
            let agreed_max_chunk = (*max_chunk_bytes).min(self.cfg.max_chunk_bytes);
            if incoming.encoded_len() > self.cfg.max_chunk_bytes {
                return Err(SyncError::InvalidChunkSize);
            }
            self.agreed_max_chunk = agreed_max_chunk;
            self.bump_negotiation()?;
            self.slice_frames = 0;
            self.slice_bytes_received = 0;
            self.delta_chunks = 0;
            self.in_sync_fast_path = false;

            let my_tree = cache.get_or_build(state, agreed_depth)?;
            if my_tree.root() == *root_hash {
                self.in_sync_fast_path = true;
                self.state = SessionState::Done { is_responder: true };
                return Ok(Some(SyncFrame::InSync {
                    target: T::WIRE_TAG,
                    root_hash: my_tree.root(),
                }));
            }
            let probe_level = PROBE_STRIDE.min(agreed_depth);
            let width = 1u16 << probe_level;
            let mut entries = Vec::with_capacity(usize::from(width));
            let mut sent = Vec::with_capacity(usize::from(width));
            for pos in 0..width {
                let h = my_tree
                    .node_at(probe_level, pos)
                    .ok_or(SyncError::InvalidDepth)?;
                entries.push((pos, h));
                sent.push(pos);
            }
            if probe_level == agreed_depth {
                self.state = SessionState::RespWaitRequestSlice {
                    agreed_depth,
                    agreed_max_chunk,
                    allowed_buckets: sent,
                };
            } else {
                self.state = SessionState::RespWaitProbe {
                    agreed_depth,
                    agreed_max_chunk,
                    last_level: probe_level,
                    last_sent: sent,
                };
            }
            return Ok(Some(SyncFrame::Probe {
                target: T::WIRE_TAG,
                level: probe_level,
                entries,
                max_chunk_bytes: Some(agreed_max_chunk),
            }));
        }

        if incoming.encoded_len() > self.agreed_max_chunk {
            return Err(SyncError::InvalidChunkSize);
        }

        match &mut self.state {
            SessionState::RespWaitProbe {
                agreed_depth,
                agreed_max_chunk,
                last_level,
                last_sent,
            } => {
                let agreed_depth = *agreed_depth;
                let agreed_max_chunk = *agreed_max_chunk;
                let last_level = *last_level;
                let last_sent = last_sent.clone();
                if let SyncFrame::RequestSlice { depth, buckets, .. } = incoming {
                    if *depth != agreed_depth {
                        return Err(SyncError::InvalidDepth);
                    }
                    if buckets.is_empty() || bucket_bitset(agreed_depth, buckets).is_none() {
                        return Err(SyncError::InvalidSlice);
                    }
                    let allowed_buckets = expand_to_leaves(&last_sent, last_level, agreed_depth);
                    for &b in buckets {
                        if allowed_buckets.binary_search(&b).is_err() {
                            return Err(SyncError::InvalidSlice);
                        }
                    }
                    self.bump_negotiation()?;
                    let my_root = cache.get_or_build(state, agreed_depth)?.root();
                    let full_digest = state.digest();
                    let mut queue = split_slice_batches::<T>(
                        &full_digest,
                        agreed_depth,
                        buckets,
                        agreed_max_chunk,
                        None,
                    )?;
                    let first = queue.pop_front().ok_or(SyncError::InvalidSlice)?;
                    self.slice_frames += 1;
                    if queue.is_empty() {
                        self.state = SessionState::RespWaitDeltaChunk {
                            agreed_depth,
                            agreed_max_chunk,
                            expected_seq: 1,
                        };
                    } else {
                        self.state = SessionState::RespSendingSlices {
                            agreed_depth,
                            agreed_max_chunk,
                            root_hash: my_root,
                            next_delta_seq: 1,
                            queue,
                        };
                    }
                    return Ok(Some(SyncFrame::DigestSlice {
                        target: T::WIRE_TAG,
                        depth: agreed_depth,
                        root_hash: my_root,
                        more_batches: first.more_batches,
                        more_parts: first.more_parts,
                        part: first.part,
                        buckets: first.buckets,
                        digest_bytes: first.digest_bytes,
                    }));
                }
                let SyncFrame::Probe {
                    level,
                    entries,
                    max_chunk_bytes,
                    ..
                } = incoming
                else {
                    return Err(SyncError::ProtocolViolation);
                };
                if max_chunk_bytes.is_some() {
                    return Err(SyncError::ProtocolViolation);
                }
                let expected_level = (last_level + PROBE_STRIDE).min(agreed_depth);
                if *level != expected_level || entries.is_empty() {
                    return Err(SyncError::ProtocolViolation);
                }
                let stride_in = *level - last_level;
                let my_tree = cache.get_or_build(state, agreed_depth)?;
                let my_root = my_tree.root();
                let mut diffs = Vec::new();
                let mut prev: Option<u16> = None;
                for &(pos, hash) in entries {
                    if let Some(p) = prev {
                        if pos <= p {
                            return Err(SyncError::ProtocolViolation);
                        }
                    }
                    prev = Some(pos);
                    let parent = pos >> stride_in;
                    if last_sent.binary_search(&parent).is_err() {
                        return Err(SyncError::ProtocolViolation);
                    }
                    let local = my_tree
                        .node_at(*level, pos)
                        .ok_or(SyncError::InvalidDepth)?;
                    if local != hash {
                        diffs.push(pos);
                    }
                }
                if diffs.is_empty() {
                    return Err(SyncError::DigestRootMismatch);
                }
                self.bump_negotiation()?;
                if *level == agreed_depth {
                    let full_digest = state.digest();
                    let mut queue = split_slice_batches::<T>(
                        &full_digest,
                        agreed_depth,
                        &diffs,
                        agreed_max_chunk,
                        None,
                    )?;
                    let first = queue.pop_front().ok_or(SyncError::InvalidSlice)?;
                    self.slice_frames += 1;
                    if queue.is_empty() {
                        self.state = SessionState::RespWaitDeltaChunk {
                            agreed_depth,
                            agreed_max_chunk,
                            expected_seq: 1,
                        };
                    } else {
                        self.state = SessionState::RespSendingSlices {
                            agreed_depth,
                            agreed_max_chunk,
                            root_hash: my_root,
                            next_delta_seq: 1,
                            queue,
                        };
                    }
                    Ok(Some(SyncFrame::DigestSlice {
                        target: T::WIRE_TAG,
                        depth: agreed_depth,
                        root_hash: my_root,
                        more_batches: first.more_batches,
                        more_parts: first.more_parts,
                        part: first.part,
                        buckets: first.buckets,
                        digest_bytes: first.digest_bytes,
                    }))
                } else {
                    let next_level = (*level + PROBE_STRIDE).min(agreed_depth);
                    let stride = next_level - *level;
                    let fanout = 1u16 << stride;
                    let mut next_entries = Vec::with_capacity(diffs.len() * usize::from(fanout));
                    let mut sent_pos = Vec::with_capacity(diffs.len() * usize::from(fanout));
                    for &parent in &diffs {
                        let base = parent << stride;
                        for c in 0..fanout {
                            let child = base + c;
                            let h = my_tree
                                .node_at(next_level, child)
                                .ok_or(SyncError::InvalidDepth)?;
                            next_entries.push((child, h));
                            sent_pos.push(child);
                        }
                    }
                    let probe_frame = SyncFrame::Probe {
                        target: T::WIRE_TAG,
                        level: next_level,
                        entries: next_entries,
                        max_chunk_bytes: None,
                    };
                    if probe_frame.encoded_len() > agreed_max_chunk {
                        let leaf_buckets = expand_to_leaves(&diffs, *level, agreed_depth);
                        let full_digest = state.digest();
                        let mut queue = split_slice_batches::<T>(
                            &full_digest,
                            agreed_depth,
                            &leaf_buckets,
                            agreed_max_chunk,
                            None,
                        )?;
                        let first = queue.pop_front().ok_or(SyncError::InvalidSlice)?;
                        self.slice_frames += 1;
                        if queue.is_empty() {
                            self.state = SessionState::RespWaitDeltaChunk {
                                agreed_depth,
                                agreed_max_chunk,
                                expected_seq: 1,
                            };
                        } else {
                            self.state = SessionState::RespSendingSlices {
                                agreed_depth,
                                agreed_max_chunk,
                                root_hash: my_root,
                                next_delta_seq: 1,
                                queue,
                            };
                        }
                        return Ok(Some(SyncFrame::DigestSlice {
                            target: T::WIRE_TAG,
                            depth: agreed_depth,
                            root_hash: my_root,
                            more_batches: first.more_batches,
                            more_parts: first.more_parts,
                            part: first.part,
                            buckets: first.buckets,
                            digest_bytes: first.digest_bytes,
                        }));
                    }
                    if next_level == agreed_depth {
                        self.state = SessionState::RespWaitRequestSlice {
                            agreed_depth,
                            agreed_max_chunk,
                            allowed_buckets: sent_pos,
                        };
                    } else {
                        self.state = SessionState::RespWaitProbe {
                            agreed_depth,
                            agreed_max_chunk,
                            last_level: next_level,
                            last_sent: sent_pos,
                        };
                    }
                    Ok(Some(probe_frame))
                }
            }
            SessionState::RespWaitRequestSlice {
                agreed_depth,
                agreed_max_chunk,
                allowed_buckets,
            } => {
                let agreed_depth = *agreed_depth;
                let agreed_max_chunk = *agreed_max_chunk;
                let allowed_buckets = allowed_buckets.clone();
                let SyncFrame::RequestSlice { depth, buckets, .. } = incoming else {
                    return Err(SyncError::ProtocolViolation);
                };
                if *depth != agreed_depth {
                    return Err(SyncError::InvalidDepth);
                }
                if buckets.is_empty() || bucket_bitset(agreed_depth, buckets).is_none() {
                    return Err(SyncError::InvalidSlice);
                }
                for &b in buckets {
                    if allowed_buckets.binary_search(&b).is_err() {
                        return Err(SyncError::InvalidSlice);
                    }
                }
                self.bump_negotiation()?;
                let my_root = cache.get_or_build(state, agreed_depth)?.root();
                let full_digest = state.digest();
                let mut queue = split_slice_batches::<T>(
                    &full_digest,
                    agreed_depth,
                    buckets,
                    agreed_max_chunk,
                    None,
                )?;
                let first = queue.pop_front().ok_or(SyncError::InvalidSlice)?;
                self.slice_frames += 1;
                if queue.is_empty() {
                    self.state = SessionState::RespWaitDeltaChunk {
                        agreed_depth,
                        agreed_max_chunk,
                        expected_seq: 1,
                    };
                } else {
                    self.state = SessionState::RespSendingSlices {
                        agreed_depth,
                        agreed_max_chunk,
                        root_hash: my_root,
                        next_delta_seq: 1,
                        queue,
                    };
                }
                Ok(Some(SyncFrame::DigestSlice {
                    target: T::WIRE_TAG,
                    depth: agreed_depth,
                    root_hash: my_root,
                    more_batches: first.more_batches,
                    more_parts: first.more_parts,
                    part: first.part,
                    buckets: first.buckets,
                    digest_bytes: first.digest_bytes,
                }))
            }
            SessionState::RespSendingSlices {
                agreed_depth,
                agreed_max_chunk,
                root_hash,
                next_delta_seq,
                queue,
            } => {
                let SyncFrame::PullSlice { next_part, .. } = incoming else {
                    return Err(SyncError::ProtocolViolation);
                };
                let max_chunks =
                    derive_max_delta_chunks(MAX_WIRE_BYTES.saturating_mul(4), *agreed_max_chunk);
                let max_slice_frames =
                    derive_max_slice_frames(*agreed_max_chunk).saturating_add(max_chunks);
                if self.slice_frames >= max_slice_frames {
                    return Err(SyncError::ChunkLimitExceeded);
                }
                let Some(next) = queue.front() else {
                    return Err(SyncError::ProtocolViolation);
                };
                if next.part != *next_part {
                    return Err(SyncError::ProtocolViolation);
                }
                let Some(item) = queue.pop_front() else {
                    return Err(SyncError::ProtocolViolation);
                };
                let agreed_depth = *agreed_depth;
                let agreed_max_chunk = *agreed_max_chunk;
                let root_hash = *root_hash;
                let next_delta_seq = *next_delta_seq;
                self.slice_frames += 1;
                if queue.is_empty() {
                    self.state = SessionState::RespWaitDeltaChunk {
                        agreed_depth,
                        agreed_max_chunk,
                        expected_seq: next_delta_seq,
                    };
                }
                Ok(Some(SyncFrame::DigestSlice {
                    target: T::WIRE_TAG,
                    depth: agreed_depth,
                    root_hash,
                    more_batches: item.more_batches,
                    more_parts: item.more_parts,
                    part: item.part,
                    buckets: item.buckets,
                    digest_bytes: item.digest_bytes,
                }))
            }
            SessionState::RespWaitDeltaChunk {
                agreed_depth,
                agreed_max_chunk,
                expected_seq,
            } => {
                let agreed_depth = *agreed_depth;
                let agreed_max_chunk = *agreed_max_chunk;
                let expected_seq = *expected_seq;
                let SyncFrame::DeltaChunk {
                    seq,
                    complete,
                    delta_bytes,
                    ..
                } = incoming
                else {
                    return Err(SyncError::ProtocolViolation);
                };
                if *seq != expected_seq {
                    return Err(SyncError::ProtocolViolation);
                }
                let max_chunks =
                    derive_max_delta_chunks(MAX_WIRE_BYTES.saturating_mul(4), agreed_max_chunk);
                if self.delta_chunks >= max_chunks {
                    return Err(SyncError::ChunkLimitExceeded);
                }
                let delta = T::decode_from_slice(delta_bytes)?;
                if !*complete && delta.is_bottom() {
                    return Err(SyncError::ProtocolViolation);
                }
                let prev_tree = if *complete {
                    None
                } else {
                    Some(cache.get_or_build(state, agreed_depth)?.clone())
                };
                state.join(&delta);
                self.delta_chunks += 1;
                let new_tree = cache.get_or_build(state, agreed_depth)?;
                let new_root = new_tree.root();
                if *complete {
                    self.state = SessionState::Done { is_responder: true };
                    return Ok(Some(SyncFrame::Ack {
                        target: T::WIRE_TAG,
                        seq: *seq,
                        root_hash: new_root,
                        slice: None,
                    }));
                }
                let touched = match prev_tree {
                    Some(prev) => prev.diff_leaves(new_tree),
                    None => Vec::new(),
                };
                if touched.is_empty() {
                    self.state = SessionState::RespWaitDeltaChunk {
                        agreed_depth,
                        agreed_max_chunk,
                        expected_seq: expected_seq + 1,
                    };
                    return Ok(Some(SyncFrame::Ack {
                        target: T::WIRE_TAG,
                        seq: *seq,
                        root_hash: new_root,
                        slice: None,
                    }));
                }
                let full_digest = state.digest();
                let mut queue = split_slice_batches::<T>(
                    &full_digest,
                    agreed_depth,
                    &touched,
                    agreed_max_chunk,
                    Some(*seq),
                )?;
                let first = queue.pop_front().ok_or(SyncError::InvalidSlice)?;
                self.slice_frames += 1;
                let next_seq = expected_seq + 1;
                if queue.is_empty() {
                    self.state = SessionState::RespWaitDeltaChunk {
                        agreed_depth,
                        agreed_max_chunk,
                        expected_seq: next_seq,
                    };
                } else {
                    self.state = SessionState::RespSendingSlices {
                        agreed_depth,
                        agreed_max_chunk,
                        root_hash: new_root,
                        next_delta_seq: next_seq,
                        queue,
                    };
                }
                Ok(Some(SyncFrame::Ack {
                    target: T::WIRE_TAG,
                    seq: *seq,
                    root_hash: new_root,
                    slice: Some(AckSlice {
                        depth: agreed_depth,
                        more_batches: first.more_batches,
                        more_parts: first.more_parts,
                        buckets: first.buckets,
                        digest_bytes: first.digest_bytes,
                    }),
                }))
            }
            _ => Err(SyncError::ProtocolViolation),
        }
    }
}

/// Runs a complete wire-serialized unidirectional sync bringing `receiver` to
/// `receiver ⊔ sender` using distinct initiator (`sender_cfg`) and responder
/// (`receiver_cfg`) configurations.
pub fn sync_unidirectional_with_configs<T: SyncableCrdt>(
    sender: &T,
    receiver: &mut T,
    sender_cfg: &SyncConfig,
    receiver_cfg: &SyncConfig,
) -> Result<SyncStats, SyncError>
where
    T::Digest: WireEncode + WireDecode,
{
    let mut init = SyncSession::<T>::new_initiator(*sender_cfg)?;
    let mut resp = SyncSession::<T>::new_responder(*receiver_cfg)?;
    let mut stats = SyncStats::default();

    let mut cur_frame = init.start(sender)?;
    let mut to_responder = true;

    loop {
        let encoded = cur_frame.encode_to_vec()?;
        stats.frames += 1;
        stats.wire_bytes += encoded.len();
        let decoded = SyncFrame::decode_from_slice(&encoded)?;

        let next = if to_responder {
            resp.step(receiver, &decoded)?
        } else {
            init.step_initiator(sender, &decoded)?
        };
        to_responder = !to_responder;

        match next {
            Some(frame) => cur_frame = frame,
            None => break,
        }
    }

    if !init.is_done() || !resp.is_done() {
        return Err(SyncError::ProtocolViolation);
    }
    stats.negotiation_rounds = init.negotiation_rounds().max(resp.negotiation_rounds());
    stats.slice_frames = init.slice_frames();
    stats.delta_chunks = init.delta_chunks();
    stats.in_sync = init.in_sync_fast_path();
    Ok(stats)
}

/// Runs a complete wire-serialized unidirectional sync bringing `receiver` to
/// `receiver ⊔ sender`.
pub fn sync_unidirectional<T: SyncableCrdt>(
    sender: &T,
    receiver: &mut T,
    cfg: &SyncConfig,
) -> Result<SyncStats, SyncError>
where
    T::Digest: WireEncode + WireDecode,
{
    sync_unidirectional_with_configs(sender, receiver, cfg, cfg)
}

/// Runs two consecutive unidirectional sync sessions (`a -> b`, then `b -> a`)
/// using distinct per-peer configurations so both replicas converge to `a ⊔ b`.
pub fn sync_bidirectional_with_configs<T: SyncableCrdt>(
    a: &mut T,
    b: &mut T,
    cfg_a: &SyncConfig,
    cfg_b: &SyncConfig,
) -> Result<(SyncStats, SyncStats), SyncError>
where
    T::Digest: WireEncode + WireDecode,
{
    let s1 = sync_unidirectional_with_configs(a, b, cfg_a, cfg_b)?;
    let s2 = sync_unidirectional_with_configs(b, a, cfg_b, cfg_a)?;
    Ok((s1, s2))
}

/// Runs two consecutive unidirectional sync sessions (`a -> b`, then `b -> a`)
/// so both replicas converge to `a ⊔ b`.
pub fn sync_bidirectional<T: SyncableCrdt>(
    a: &mut T,
    b: &mut T,
    cfg: &SyncConfig,
) -> Result<(SyncStats, SyncStats), SyncError>
where
    T::Digest: WireEncode + WireDecode,
{
    sync_bidirectional_with_configs(a, b, cfg, cfg)
}
