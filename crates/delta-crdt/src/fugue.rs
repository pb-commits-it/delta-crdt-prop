//! `Fugue` (`FugueMax`) maximal-non-interleaving sequence/text delta-state CRDT
//! with combined-DAG causal readiness and decentralized 2-round tombstone GC.
//!
//! Implements the `FugueMax` tree algorithm (Weidner & Kleppmann, 2023):
//! - Left children of a parent sort ascending by [`Dot`].
//! - Right children of a parent sort descending by tree order of `right_origin`
//!   (`None` / end-of-document first), tie-breaking ascending by [`Dot`].
//! - Causal readiness is computed iteratively via Kahn's topological sort over
//!   the combined `(parent -> n, Side::Right right_origin -> n)` dependency DAG,
//!   buffering out-of-order orphans and neutralizing adversarial post-join
//!   cycles with zero recursion and zero panics.
//! - Tombstone-avoiding `insert()` ensures peers stop referencing any node as
//!   soon as its deletion is observed, allowing 2-round [`StabilityTracker`] GC
//!   to prune leaves, collapse zero-sibling degree-1 chains, and clear dead
//!   `right_origin` anchors while preserving visible order and bit-identical
//!   semilattice convergence.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;

use crate::context::{CausalContext, ContextError};
use crate::dot::{Dot, ReplicaId};
use crate::map::OrderedMap;
use crate::order::{NIL, OrderList, SiblingTrees};
use crate::stability::{StabilityReport, StabilityTracker};
use crate::wire::{WireAtom, WireDecode, WireEncode, WireError, WireReader, WireTag, WireWriter};
use crate::{DeltaCrdt, JoinSemilattice};

/// Side of a parent node where a [`Fugue`] tree node is attached.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Side {
    /// Attached to the left of `parent` (visited before `parent`).
    Left = 0,
    /// Attached to the right of `parent` (visited after `parent`).
    Right = 1,
}

impl Side {
    fn from_u8(raw: u8) -> Result<Self, WireError> {
        match raw {
            0 => Ok(Self::Left),
            1 => Ok(Self::Right),
            _ => Err(WireError::InvalidData),
        }
    }
}

/// Errors returned by [`Fugue`] local sequence operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FugueError {
    /// Provided visible index was out of bounds for the current sequence length.
    IndexOutOfBounds {
        /// Requested index.
        index: usize,
        /// Current visible sequence length.
        len: usize,
    },
    /// Underlying causal context sequence number overflowed `u64::MAX`.
    Context(ContextError),
}

impl From<ContextError> for FugueError {
    fn from(err: ContextError) -> Self {
        Self::Context(err)
    }
}

impl fmt::Display for FugueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IndexOutOfBounds { index, len } => {
                write!(f, "sequence index {index} out of bounds for length {len}")
            }
            Self::Context(err) => err.fmt(f),
        }
    }
}

impl core::error::Error for FugueError {}

/// Structural node inside a [`Fugue`] sequence tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FugueNode<T> {
    /// Parent node ID (`None` denotes the virtual root).
    pub parent: Option<Dot>,
    /// Left or right attachment relative to `parent`.
    pub side: Side,
    /// Right neighbor at insertion time for `Side::Right` nodes (`None` = end).
    pub right_origin: Option<Dot>,
    /// Live element payload, or `None` once deleted (payload stripped immediately).
    pub value: Option<T>,
}

/// Synchronization digest for [`Fugue`] peer-digest anti-entropy (`delta_since`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FugueDigest {
    /// Observed structural insertions (`nodes.keys() ∪ pruned`).
    pub ctx: CausalContext,
    /// Observed deletions (`pruned ⊆ deleted`).
    pub deleted: CausalContext,
    /// Permanently pruned tombstones (`pruned ⊆ ctx ∩ deleted`).
    pub pruned: CausalContext,
    /// Nodes whose `right_origin` has been canonically cleared to `None`.
    pub cleared_ro: CausalContext,
    /// Held nodes stranded by GC: their parent or `right_origin` is already
    /// pruned locally, so no later delivery can attach them. A peer that still
    /// holds such a node with a resolvable edge re-sends it in `delta_since`.
    pub orphans: CausalContext,
}

impl FugueDigest {
    /// Returns `true` iff all five digest contexts are empty.
    pub fn is_empty(&self) -> bool {
        self.ctx.is_empty()
            && self.deleted.is_empty()
            && self.pruned.is_empty()
            && self.cleared_ro.is_empty()
            && self.orphans.is_empty()
    }

    /// Encodes the digest body with an explicit `has_orphans` (`0 | 1`) flag so
    /// it can be embedded inside composite messages without relying on EOF.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn encode_body_framed(&self, w: &mut WireWriter) -> Result<(), WireError> {
        self.ctx.encode_body(w)?;
        self.deleted.encode_body(w)?;
        self.pruned.encode_body(w)?;
        self.cleared_ro.encode_body(w)?;
        if self.orphans.is_empty() {
            w.write_u8(0)
        } else {
            w.write_u8(1)?;
            self.orphans.encode_body(w)
        }
    }

    /// Decodes a framed digest body written by [`Self::encode_body_framed`].
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn decode_body_framed(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let [ctx, deleted, pruned, cleared_ro] = decode_fugue_contexts(r)?;
        let orphans = match r.read_u8()? {
            0 => CausalContext::new(),
            1 => {
                let orphans = CausalContext::decode_body(r)?;
                if orphans.is_empty()
                    || !orphans.is_subset_of(&ctx)
                    || !orphans.is_disjoint(&pruned)
                {
                    return Err(WireError::InvalidData);
                }
                orphans
            }
            _ => return Err(WireError::InvalidData),
        };
        Ok(Self {
            ctx,
            deleted,
            pruned,
            cleared_ro,
            orphans,
        })
    }
}

impl WireEncode for FugueDigest {
    const WIRE_TAG: WireTag = WireTag::FugueDigest;

    /// `orphans` is an optional trailing field, written only when non-empty,
    /// so a digest without stranded nodes is byte-identical to the original
    /// four-context format (readable by older peers).
    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError> {
        self.ctx.encode_body(w)?;
        self.deleted.encode_body(w)?;
        self.pruned.encode_body(w)?;
        self.cleared_ro.encode_body(w)?;
        if self.orphans.is_empty() {
            return Ok(());
        }
        self.orphans.encode_body(w)
    }
}

/// Decodes and validates the four leading contexts shared by `Fugue` states
/// and digests (`pruned ⊆ ctx ∩ deleted`, `cleared_ro ∩ pruned = ∅`).
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn decode_fugue_contexts(r: &mut WireReader<'_>) -> Result<[CausalContext; 4], WireError> {
    let (ctx, deleted) = CausalContext::decode_pair(r)?;
    let (pruned, cleared_ro) = CausalContext::decode_pair(r)?;
    if !pruned.is_subset_of(&ctx)
        || !pruned.is_subset_of(&deleted)
        || !cleared_ro.intersect(&pruned).is_empty()
    {
        return Err(WireError::InvalidData);
    }
    Ok([ctx, deleted, pruned, cleared_ro])
}

impl WireDecode for FugueDigest {
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let [ctx, deleted, pruned, cleared_ro] = decode_fugue_contexts(r)?;
        // Optional trailing field; an explicitly encoded empty set is not
        // canonical.
        let orphans = if r.remaining() == 0 {
            CausalContext::new()
        } else {
            let orphans = CausalContext::decode_body(r)?;
            if orphans.is_empty() || !orphans.is_subset_of(&ctx) || !orphans.is_disjoint(&pruned) {
                return Err(WireError::InvalidData);
            }
            orphans
        };
        Ok(Self {
            ctx,
            deleted,
            pruned,
            cleared_ro,
            orphans,
        })
    }
}

/// Maximal-non-interleaving `FugueMax` sequence/text delta-state CRDT.
#[derive(Clone, Debug)]
pub struct Fugue<T> {
    nodes: OrderedMap<Dot, FugueNode<T>>,
    ctx: CausalContext,
    deleted: CausalContext,
    pruned: CausalContext,
    cleared_ro: CausalContext,
    visible: Vec<Dot>,
    cache: OrderCache,
    state_version: u64,
}

impl<T: PartialEq> PartialEq for Fugue<T> {
    fn eq(&self, other: &Self) -> bool {
        self.nodes == other.nodes
            && self.ctx == other.ctx
            && self.deleted == other.deleted
            && self.pruned == other.pruned
            && self.cleared_ro == other.cleared_ro
    }
}

impl<T: Eq> Eq for Fugue<T> {}

impl<T> Default for Fugue<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// Derived caches that let a remote insert skip the full rebuild (not part of
/// the lattice state; ignored by equality and the wire format).
#[derive(Clone, Debug, Default)]
struct OrderCache {
    /// `true` when every node is ready and the caches below are exact.
    valid: bool,
    /// Parents that already have at least one `Side::Left` child.
    has_left: CausalContext,
    /// Parents that already have at least one `Side::Right` child.
    has_right: CausalContext,
    /// Bit 0: virtual root has a left child; bit 1: it has a right child.
    root_slots: u8,
    /// Visible index of the most recent incremental insert (search hint).
    hint: usize,
}

impl OrderCache {
    fn empty() -> Self {
        Self {
            valid: true,
            ..Self::default()
        }
    }

    /// Records that `(parent, side)` now has at least one child.
    ///
    /// The slot sets only ever over-approximate occupancy (GC may empty a
    /// slot without clearing it), which merely forces a safe rebuild.
    fn occupy(&mut self, parent: Option<Dot>, side: Side) {
        match parent {
            None => self.root_slots |= 1 << side as u8,
            Some(p) if side == Side::Left => {
                self.has_left.insert_dot(p);
            }
            Some(p) => {
                self.has_right.insert_dot(p);
            }
        }
    }
}

/// Memoized parent resolution across pruned ancestors for one join.
///
/// For every pruned node still present in either operand, records the first
/// non-pruned (or unknown) ancestor edge reached by repeatedly following
/// parent edges through pruned nodes. Built once in `O(p log p)` with path
/// memoization, so each surviving node resolves in `O(log p)` instead of
/// re-walking a pruned chain that may be arbitrarily long.
struct PrunedResolver {
    /// Sorted pruned-and-present dots with their resolved edge, or `None`
    /// when the chain runs into a cycle (left unresolved).
    resolved: Vec<(Dot, Option<ParentEdge>)>,
}

/// A node's `(parent, side)` attachment.
type ParentEdge = (Option<Dot>, Side);

impl PrunedResolver {
    fn new<T>(
        a: &OrderedMap<Dot, FugueNode<T>>,
        b: &OrderedMap<Dot, FugueNode<T>>,
        all_pruned: &CausalContext,
    ) -> Self {
        // One merged edge per pruned dot present in either operand.
        let mut edges: Vec<(Dot, ParentEdge)> = Vec::new();
        for (&d, na) in a {
            if all_pruned.contains(d) {
                let edge = match b.get(&d) {
                    Some(nb) => {
                        choose_parent_edge((na.parent, na.side), (nb.parent, nb.side), all_pruned)
                    }
                    None => (na.parent, na.side),
                };
                edges.push((d, edge));
            }
        }
        for (&d, nb) in b {
            if all_pruned.contains(d) && a.get(&d).is_none() {
                edges.push((d, (nb.parent, nb.side)));
            }
        }
        crate::map::compact_sort_by(&mut edges, |x, y| x.0.cmp(&y.0));

        // 0 = unvisited, 1 = on the current path, 2 = done.
        let n = edges.len();
        let mut state = vec![0u8; n];
        let mut result: Vec<Option<ParentEdge>> = vec![None; n];
        let find = |d: Dot| edges.binary_search_by(|e| e.0.cmp(&d)).ok();
        let mut path: Vec<usize> = Vec::new();
        for start in 0..n {
            if state[start] != 0 {
                continue;
            }
            let mut cur = start;
            let outcome = loop {
                state[cur] = 1;
                path.push(cur);
                let (next_p, next_s) = edges[cur].1;
                match next_p.filter(|p| all_pruned.contains(*p)).and_then(find) {
                    None => break Some((next_p, next_s)),
                    Some(j) if state[j] == 2 => break result[j],
                    Some(j) if state[j] == 1 => break None,
                    Some(j) => cur = j,
                }
            };
            for i in path.drain(..) {
                state[i] = 2;
                result[i] = outcome;
            }
        }
        Self {
            resolved: edges
                .into_iter()
                .zip(result)
                .map(|((d, _), r)| (d, r))
                .collect(),
        }
    }

    /// Resolves a node's `(parent, side)` past pruned ancestors, returning
    /// the new edge and whether it moved.
    fn resolve(
        &self,
        parent: Option<Dot>,
        side: Side,
        all_pruned: &CausalContext,
    ) -> (Option<Dot>, Side, bool) {
        let Some(p) = parent.filter(|p| all_pruned.contains(*p)) else {
            return (parent, side, false);
        };
        match self.resolved.binary_search_by(|e| e.0.cmp(&p)) {
            Ok(i) => match self.resolved[i].1 {
                Some((np, ns)) => (np, ns, true),
                None => (parent, side, false),
            },
            Err(_) => (parent, side, false),
        }
    }
}

/// Live reference counts for the worklist tombstone GC (see
/// [`Fugue::compact_tombstones`]).
struct GcWork {
    parent: Vec<usize>,
    side: Vec<usize>,
    ro: Vec<usize>,
    /// Bits: 1 = has `right_origin`, 2 = `del_stable_2`, 4 = `ctx_stable_2`,
    /// 8 = `ctx_stable_1`, 16 = removed.
    bits: Vec<u8>,
    /// Per `(slot, side)` group: child count and XOR of the child indices.
    sib: Vec<usize>,
    sib_xor: Vec<usize>,
    ro_ref: Vec<usize>,
    pruned: Vec<Dot>,
    cleared: Vec<Dot>,
    reparented: Vec<Dot>,
    work: Vec<usize>,
}

impl GcWork {
    /// Drops `j`'s `right_origin` reference from the counts.
    fn drop_ro(&mut self, j: usize) {
        self.bits[j] &= !1;
        if self.ro[j] != NIL {
            self.ro_ref[self.ro[j]] -= 1;
            self.work.push(self.ro[j]);
            self.ro[j] = NIL;
        }
    }

    /// Marks `i` removed (pruned) and releases its `right_origin` reference.
    fn remove(&mut self, i: usize, dots: &[Dot]) {
        self.drop_ro(i);
        self.bits[i] |= 16;
        self.pruned.push(dots[i]);
    }

    /// Clears the dead `right_origin` of `j` when it is the only right child.
    fn try_clear<T>(&mut self, j: usize, dots: &[Dot], nodes: &mut OrderedMap<Dot, FugueNode<T>>) {
        let p = self.parent[j];
        if self.bits[j] & (1 | 4 | 16) != (1 | 4)
            || self.side[j] != 1
            || p == NIL
            || self.sib[2 * p + 1] != 1
        {
            return;
        }
        if let Some(node) = nodes.get_mut(&dots[j]) {
            node.right_origin = None;
        }
        self.cleared.push(dots[j]);
        self.drop_ro(j);
    }
}

impl<T> Fugue<T> {
    /// Creates an empty `Fugue` sequence (bottom element).
    pub fn new() -> Self {
        Self {
            nodes: OrderedMap::new(),
            ctx: CausalContext::new(),
            deleted: CausalContext::new(),
            pruned: CausalContext::new(),
            cleared_ro: CausalContext::new(),
            visible: Vec::new(),
            cache: OrderCache::empty(),
            state_version: 0,
        }
    }

    /// Returns the monotonic state version counter, bumped on every mutation,
    /// tombstone compaction, or join.
    pub const fn state_version(&self) -> u64 {
        self.state_version
    }

    pub(crate) fn iter_nodes(&self) -> impl ExactSizeIterator<Item = (&Dot, &FugueNode<T>)> {
        self.nodes.iter()
    }

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn from_raw_parts(
        raw_nodes: Vec<(Dot, FugueNode<T>)>,
        ctx: CausalContext,
        deleted: CausalContext,
        pruned: CausalContext,
        cleared_ro: CausalContext,
    ) -> Self {
        let mut fugue = Self {
            nodes: OrderedMap::from_sorted_unique(raw_nodes),
            ctx,
            deleted,
            pruned,
            cleared_ro,
            visible: Vec::new(),
            cache: OrderCache::empty(),
            state_version: 0,
        };
        if !fugue.nodes.is_empty() {
            fugue.rebuild_visible();
        }
        fugue
    }

    /// Returns the number of currently visible (live) elements.
    pub fn len(&self) -> usize {
        self.visible.len()
    }

    /// Returns `true` if there are no currently visible elements.
    pub fn is_empty(&self) -> bool {
        self.visible.is_empty()
    }

    /// Returns the total number of structural nodes currently retained in memory
    /// (live elements + surviving tombstones + buffered orphans).
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the number of surviving tombstone nodes currently retained.
    pub fn tombstone_count(&self) -> usize {
        self.nodes.values().filter(|n| n.value.is_none()).count()
    }

    /// Returns the visible element at `index`, if in bounds.
    pub fn get(&self, index: usize) -> Option<&T> {
        let dot = *self.visible.get(index)?;
        self.nodes.get(&dot)?.value.as_ref()
    }

    /// Returns the [`Dot`] identifier of the visible element at `index`.
    pub fn dot_at(&self, index: usize) -> Option<Dot> {
        self.visible.get(index).copied()
    }

    /// Iterates over all visible elements in sequence order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &T> + DoubleEndedIterator {
        self.visible
            .iter()
            .filter_map(|dot| self.nodes.get(dot).and_then(|n| n.value.as_ref()))
            .collect::<Vec<&T>>()
            .into_iter()
    }

    /// Returns a reference to the observed structural insertion context.
    pub fn context(&self) -> &CausalContext {
        &self.ctx
    }

    /// Returns a reference to the observed deletion context.
    pub fn deleted_context(&self) -> &CausalContext {
        &self.deleted
    }

    /// Returns a reference to the permanently pruned tombstone context.
    pub fn pruned_context(&self) -> &CausalContext {
        &self.pruned
    }

    /// Returns a reference to the context of nodes with cleared `right_origin`.
    pub fn cleared_ro_context(&self) -> &CausalContext {
        &self.cleared_ro
    }

    /// Returns the held nodes stranded by GC: their parent or `right_origin`
    /// is pruned here, so they can only be re-attached by a peer's copy.
    pub fn orphan_context(&self) -> CausalContext {
        let stranded: Vec<Dot> = self
            .nodes
            .iter()
            .filter(|(_, n)| self.is_stranded(n))
            .map(|(d, _)| *d)
            .collect();
        CausalContext::from_sorted_dots(&stranded).unwrap_or_default()
    }

    /// Returns a copy of `node` whose parent edge has been resolved past every
    /// ancestor in `peer_pruned` (with `resolver`, built over the pruned
    /// ancestors still held here) and whose `right_origin` is cleared if it
    /// points into `peer_pruned`, or `None` if local state cannot resolve it.
    fn attachable_copy(
        node: &FugueNode<T>,
        peer_pruned: &CausalContext,
        resolver: &PrunedResolver,
    ) -> Option<FugueNode<T>>
    where
        T: Clone,
    {
        let (parent, side, moved) = resolver.resolve(node.parent, node.side, peer_pruned);
        if parent.is_some_and(|p| peer_pruned.contains(p)) {
            return None;
        }
        let mut copy = node.clone();
        copy.parent = parent;
        copy.side = side;
        if moved || side == Side::Left || copy.right_origin.is_some_and(|r| peer_pruned.contains(r))
        {
            copy.right_origin = None;
        }
        Some(copy)
    }

    fn is_stranded(&self, node: &FugueNode<T>) -> bool {
        node.parent.is_some_and(|p| self.pruned.contains(p))
            || (node.side == Side::Right
                && node.right_origin.is_some_and(|r| self.pruned.contains(r)))
    }

    /// Produces a [`StabilityReport`] for decentralized tombstone GC gossip.
    pub fn stability_report(&self, replica: ReplicaId) -> StabilityReport {
        StabilityReport {
            replica,
            ctx: self.ctx.clone(),
            deleted: self.deleted.clone(),
        }
    }

    /// Returns `true` if the visible node `left` (or the root, `None`) is an
    /// ancestor of `right`, where `left` and `right` are adjacent in the visible
    /// order (only deleted nodes lie between them).
    ///
    /// Walks up from `right`. Stepping from a `Side::Right` child to a live
    /// parent other than `left` proves the answer is `false`: that parent would
    /// sit strictly between `left` and `right`, contradicting adjacency. This
    /// stops typical walks after a step or two instead of climbing to the root.
    fn left_is_ancestor_of_right(&self, left: Option<Dot>, right: Dot) -> bool {
        let Some(anc) = left else {
            return true;
        };
        let mut cur = right;
        for _ in 0..=self.nodes.len() {
            if cur == anc {
                return true;
            }
            let Some(node) = self.nodes.get(&cur) else {
                return false;
            };
            let Some(parent) = node.parent else {
                return false;
            };
            if node.side == Side::Right
                && parent != anc
                && self.nodes.get(&parent).is_some_and(|p| p.value.is_some())
            {
                return false;
            }
            cur = parent;
        }
        false
    }

    /// Rebuilds the cached `visible` order (and the incremental-insert caches)
    /// from scratch in `O(n log n)` worst case.
    ///
    /// 1. Kahn topological readiness over the combined `(parent -> n,
    ///    Side::Right right_origin -> n)` DAG excludes orphans and cycles.
    /// 2. Nodes are placed in ready order into an order-maintenance list as
    ///    `[begin, self, end]` item runs. Each node is first inserted into its
    ///    `(parent, side)` sibling AA-tree; the comparator only reads labels of
    ///    already-placed `right_origin` nodes (`O(1)`), so the sibling's
    ///    predecessor (and thus the insertion point) costs `O(log k)`.
    /// 3. Walking the list once emits live nodes in `FugueMax` order.
    #[allow(clippy::too_many_lines)]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn rebuild_visible(&mut self) {
        self.visible.clear();
        self.cache = OrderCache::default();
        let node_len = self.nodes.len();
        if node_len == 0 {
            return;
        }
        let sentinel_root = node_len;
        let sentinel_missing = node_len + 1;

        #[cfg(not(target_arch = "wasm32"))]
        let dots: Vec<Dot> = self.nodes.keys().copied().collect();
        #[cfg(target_arch = "wasm32")]
        let dots: Vec<Dot> = Vec::new();
        let dot_at = |i: usize| -> Dot {
            #[cfg(not(target_arch = "wasm32"))]
            {
                dots[i]
            }
            #[cfg(target_arch = "wasm32")]
            {
                let _ = &dots;
                self.nodes.as_slice()[i].0
            }
        };
        let resolve = |target: Option<Dot>, self_idx: usize| -> usize {
            match target {
                None => sentinel_root,
                Some(d) => {
                    #[cfg(not(target_arch = "wasm32"))]
                    let found = dots.binary_search(&d);
                    #[cfg(target_arch = "wasm32")]
                    let found = self.nodes.as_slice().binary_search_by_key(&d, |&(k, _)| k);
                    match found {
                        Ok(i) if i != self_idx => i,
                        _ => sentinel_missing,
                    }
                }
            }
        };

        // Bit 0: 1 if Side::Right. Bit 1: 1 if live (`value.is_some()`).
        let mut flags: Vec<u8> = Vec::with_capacity(node_len);
        let mut parent_idx = vec![sentinel_missing; node_len];
        let mut ro_idx = vec![sentinel_root; node_len];
        for (idx, (_, node)) in self.nodes.iter().enumerate() {
            flags.push((node.side as u8) | (u8::from(node.value.is_some()) << 1));
            parent_idx[idx] = resolve(node.parent, idx);
            if node.side == Side::Right {
                ro_idx[idx] = resolve(node.right_origin, idx);
            }
        }
        let ready_order = compute_dag_readiness(&parent_idx, &ro_idx, sentinel_root);

        let mut order = OrderList::new(3 * (node_len + 1), 3 * sentinel_root);
        let mut trees = SiblingTrees::new(2 * (node_len + 1), node_len);
        for &c in &ready_order {
            let p = parent_idx[c];
            let side = usize::from(flags[c] & 1);
            let pred = if side == 0 {
                trees.insert(2 * p, c, &|a: usize, b: usize| a.cmp(&b))
            } else {
                let order_ref = &order;
                let ro_ref = &ro_idx;
                trees.insert(2 * p + 1, c, &|a: usize, b: usize| {
                    let (ra, rb) = (ro_ref[a], ro_ref[b]);
                    if ra == rb {
                        a.cmp(&b)
                    } else if ra == sentinel_root {
                        Ordering::Less
                    } else if rb == sentinel_root {
                        Ordering::Greater
                    } else {
                        // Descending tree order of `right_origin`, then ascending `Dot`.
                        order_ref
                            .label(3 * rb + 1)
                            .cmp(&order_ref.label(3 * ra + 1))
                            .then_with(|| a.cmp(&b))
                    }
                })
            };
            let anchor = if pred == NIL {
                3 * p + side
            } else {
                3 * pred + 2
            };
            order.insert_run_after(anchor, 3 * c);
        }

        let mut item = order.next(3 * sentinel_root);
        while item != NIL {
            let node = item / 3;
            if item % 3 == 1 && node < node_len && (flags[node] & 2) != 0 {
                self.visible.push(dot_at(node));
            }
            item = order.next(item);
        }

        // Slot occupancy, collected in node (= `Dot`) order so no sort is needed.
        let mut occupied = vec![0u8; node_len + 1];
        for &c in &ready_order {
            occupied[parent_idx[c]] |= 1 << (flags[c] & 1);
        }
        self.cache.root_slots = occupied[node_len];
        for bit in 0..2 {
            let dots_with: Vec<Dot> = (0..node_len)
                .filter(|&i| occupied[i] & (1 << bit) != 0)
                .map(dot_at)
                .collect();
            let set = CausalContext::from_sorted_dots(&dots_with).unwrap_or_default();
            if bit == 0 {
                self.cache.has_left = set;
            } else {
                self.cache.has_right = set;
            }
        }
        self.cache.valid = ready_order.len() == node_len;
    }
}

/// Kahn topological readiness over the combined `(parent -> n, Side::Right
/// right_origin -> n)` DAG in `O(n)`. Nodes with a missing dependency or on a
/// cycle never become ready and are excluded from the visible order.
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn compute_dag_readiness(
    parent_idx: &[usize],
    ro_idx: &[usize],
    sentinel_root: usize,
) -> Vec<usize> {
    let node_len = parent_idx.len();
    let mut in_deg = vec![0usize; node_len];
    let mut dep_head = vec![NIL; node_len];
    let mut dep_to = Vec::with_capacity(node_len);
    let mut dep_next = Vec::with_capacity(node_len);
    let mut ready_order = Vec::with_capacity(node_len);

    for idx in 0..node_len {
        let mut deg = 0usize;
        for (k, &dep) in [parent_idx[idx], ro_idx[idx]].iter().enumerate() {
            if dep == sentinel_root || (k == 1 && dep == parent_idx[idx]) {
                continue;
            }
            if dep >= node_len {
                deg = NIL;
                break;
            }
            dep_to.push(idx);
            dep_next.push(dep_head[dep]);
            dep_head[dep] = dep_to.len() - 1;
            deg += 1;
        }
        in_deg[idx] = deg;
        if deg == 0 {
            ready_order.push(idx);
        }
    }

    let mut head = 0usize;
    while head < ready_order.len() {
        let cur = ready_order[head];
        head += 1;
        let mut edge = dep_head[cur];
        while edge != NIL {
            let dep = dep_to[edge];
            if in_deg[dep] != NIL && in_deg[dep] > 0 {
                in_deg[dep] -= 1;
                if in_deg[dep] == 0 {
                    ready_order.push(dep);
                }
            }
            edge = dep_next[edge];
        }
    }
    ready_order
}

impl Fugue<char> {
    /// Collects all currently visible characters into a UTF-8 `String`.
    pub fn to_text(&self) -> String {
        let mut out = String::with_capacity(self.visible.len());
        for &dot in &self.visible {
            if let Some(ch) = self.nodes.get(&dot).and_then(|n| n.value) {
                out.push(ch);
            }
        }
        out
    }

    /// Appends the UTF-8 encoding of all currently visible characters into `out`.
    pub fn write_utf8_to(&self, out: &mut Vec<u8>) {
        let mut tmp = [0u8; 4];
        for &dot in &self.visible {
            if let Some(ch) = self.nodes.get(&dot).and_then(|n| n.value) {
                out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
    }
}

impl<T: Clone> Fugue<T> {
    /// Collects all currently visible elements into a `Vec<T>`.
    pub fn to_vec(&self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.visible.len());
        for &dot in &self.visible {
            if let Some(val) = self.nodes.get(&dot).and_then(|n| n.value.as_ref()) {
                out.push(val.clone());
            }
        }
        out
    }
}

impl<T: Ord + Clone> Fugue<T> {
    /// Inserts `value` at visible position `index` (`0 <= index <= self.len()`)
    /// on behalf of `replica`, returning the minimal single-node delta.
    ///
    /// Anchors strictly onto live visible neighbors (or virtual `ROOT`/`END`),
    /// never referencing any locally deleted node.
    pub fn insert(
        &mut self,
        replica: ReplicaId,
        index: usize,
        value: T,
    ) -> Result<Self, FugueError> {
        let len = self.visible.len();
        if index > len {
            return Err(FugueError::IndexOutOfBounds { index, len });
        }

        let left_anchor = if index == 0 {
            None
        } else {
            Some(self.visible[index - 1])
        };
        let right_anchor = if index == len {
            None
        } else {
            Some(self.visible[index])
        };

        let (parent, side, right_origin) = match right_anchor {
            Some(right_dot) if self.left_is_ancestor_of_right(left_anchor, right_dot) => {
                (Some(right_dot), Side::Left, None)
            }
            _ => (left_anchor, Side::Right, right_anchor),
        };

        let dot = self.ctx.next_dot(replica)?;
        let node = FugueNode {
            parent,
            side,
            right_origin,
            value: Some(value),
        };

        self.nodes.insert(dot, node.clone());
        self.visible.insert(index, dot);
        self.cache.occupy(parent, side);
        self.cache.hint = index;
        self.state_version = self.state_version.wrapping_add(1);

        let delta_visible = if parent.is_none() && right_origin.is_none() {
            vec![dot]
        } else {
            Vec::new()
        };
        let delta_nodes = OrderedMap::from_sorted_unique(vec![(dot, node)]);

        Ok(Self {
            nodes: delta_nodes,
            ctx: CausalContext::from_dot(dot),
            deleted: CausalContext::new(),
            pruned: CausalContext::new(),
            cleared_ro: CausalContext::new(),
            visible: delta_visible,
            // The lone node may be an orphan inside the delta, so the delta's
            // caches are not exact: any join into it rebuilds.
            cache: OrderCache::default(),
            state_version: 0,
        })
    }

    /// Like [`DeltaCrdt::delta_since`], but carries structural nodes only up
    /// to a total `weight` of `budget` (at least one node), returning
    /// `(delta, complete)`. Use `|_| 1` to bound the node count, or an
    /// encoded-size estimate to bound message bytes.
    ///
    /// Every chunk is a valid sub-state (`δ ⊑ self`); applying it and asking
    /// again with the peer's new digest yields the next chunk, so a large
    /// state can reach a peer in messages of bounded size. `complete` is
    /// `false` while nodes or context facts remain. The context differences
    /// (`deleted`, `pruned`, `cleared_ro`) share at most half of the budget
    /// and are split across chunks as leading interval subsets, so one
    /// incomplete chunk may carry only part of them.
    pub fn delta_since_bounded(
        &self,
        peer: &FugueDigest,
        budget: usize,
        weight: impl Fn(&FugueNode<T>) -> usize,
    ) -> (Self, bool) {
        // Context differences first, each capped to its share of the budget
        // (interval subsets stay valid: deletions, prunes and cleared
        // anchors are independent facts). Nodes get the rest.
        let mut complete = true;
        let mut used = 0usize;
        let take = |ctx: CausalContext, used: &mut usize, complete: &mut bool| {
            let allowance =
                (budget / 2).saturating_sub(*used) / CausalContext::MAX_INTERVAL_WIRE_BYTES;
            let (part, whole) = ctx.take_intervals(allowance.max(1));
            *complete &= whole;
            *used = used.saturating_add(
                part.interval_count()
                    .saturating_mul(CausalContext::MAX_INTERVAL_WIRE_BYTES),
            );
            part
        };
        let delta_pruned = take(
            self.pruned.difference(&peer.pruned),
            &mut used,
            &mut complete,
        );
        let deleted_part = take(
            self.deleted.difference(&peer.deleted),
            &mut used,
            &mut complete,
        );
        // A peer drops cleared markers of dots it has pruned, so never send
        // those (they would be re-sent forever).
        let delta_cleared_ro = take(
            self.cleared_ro
                .difference(&peer.cleared_ro)
                .difference(&peer.pruned),
            &mut used,
            &mut complete,
        );
        let mut raw_nodes = Vec::new();
        let mut sent = Vec::new();
        // Memoized walk past the peer's pruned ancestors, built on first use.
        let mut resolver: Option<PrunedResolver> = None;
        for (&dot, node) in &self.nodes {
            // Unseen nodes and nodes the peer reports stranded (or whose
            // re-parenting this chunk announces). Whenever the
            // node's parent or `right_origin` is pruned at the peer, send a
            // copy re-attached past those ancestors (a stranded node without
            // such a copy is skipped, so sync always progresses).
            // Also re-send nodes whose re-parenting / cleared anchor travels in
            // this chunk: a peer holding the old edge may lack the pruned
            // ancestor and could not apply the re-parenting itself.
            let unseen = !peer.ctx.contains(dot);
            let repair = (peer.orphans.contains(dot) || delta_cleared_ro.contains(dot))
                && !self.is_stranded(node);
            if !unseen && !repair {
                continue;
            }
            let needs_reattach = node.parent.is_some_and(|p| peer.pruned.contains(p))
                || (node.side == Side::Right
                    && node.right_origin.is_some_and(|r| peer.pruned.contains(r)));
            let copy = if needs_reattach {
                let r = resolver.get_or_insert_with(|| {
                    PrunedResolver::new(&self.nodes, &OrderedMap::new(), &peer.pruned)
                });
                match Self::attachable_copy(node, &peer.pruned, r) {
                    Some(copy) => copy,
                    None if unseen => node.clone(),
                    None => continue,
                }
            } else {
                node.clone()
            };
            let w = weight(&copy);
            if used > 0 && used.saturating_add(w) > budget {
                complete = false;
                break;
            }
            used = used.saturating_add(w);
            raw_nodes.push((dot, copy));
            sent.push(dot);
        }
        // `ctx \ peer.ctx` is exactly the unseen nodes plus unseen pruned dots.
        let delta_ctx = CausalContext::from_sorted_dots(&sent)
            .unwrap_or_default()
            .union(&delta_pruned);
        let delta_deleted = deleted_part.union(&self.deleted.intersect(&delta_ctx));
        let delta = Self::from_raw_parts(
            raw_nodes,
            delta_ctx,
            delta_deleted,
            delta_pruned,
            delta_cleared_ro,
        );
        (delta, complete)
    }

    /// Inserts `values` as one contiguous run at visible position `index` on
    /// behalf of `replica`, returning one combined delta.
    ///
    /// Equivalent to calling [`Self::insert`] for each value at `index`,
    /// `index + 1`, ... but atomic (bounds and sequence space are checked
    /// before anything changes) and linear: the visible order is spliced once
    /// and the delta is built once, so pasting `k` characters into an
    /// `n`-element document costs `O(n + k log k)` rather than `O(k · n)`.
    pub fn insert_slice(
        &mut self,
        replica: ReplicaId,
        index: usize,
        values: &[T],
    ) -> Result<Self, FugueError> {
        let len = self.visible.len();
        if index > len {
            return Err(FugueError::IndexOutOfBounds { index, len });
        }
        let Some(first) = values.first() else {
            return Ok(Self::bottom());
        };
        let count = u64::try_from(values.len()).unwrap_or(u64::MAX);
        if self.ctx.max_seq(replica).checked_add(count).is_none() {
            return Err(FugueError::Context(ContextError::SequenceOverflow(replica)));
        }
        let right_anchor = self.visible.get(index).copied();
        // The first value anchors exactly like `insert`; every later value is
        // the right child of its fresh (childless) predecessor.
        let first_delta = self.insert(replica, index, first.clone())?;
        let Some((&first_dot, first_node)) = first_delta.nodes.iter().next() else {
            return Ok(first_delta);
        };
        let mut raw_nodes = Vec::with_capacity(values.len());
        raw_nodes.push((first_dot, first_node.clone()));
        let mut prev = first_dot;
        let mut run: Vec<Dot> = Vec::with_capacity(values.len() - 1);
        for value in &values[1..] {
            let dot = self.ctx.next_dot(replica)?;
            let node = FugueNode {
                parent: Some(prev),
                side: Side::Right,
                right_origin: right_anchor,
                value: Some(value.clone()),
            };
            self.cache.occupy(Some(prev), Side::Right);
            raw_nodes.push((dot, node));
            run.push(dot);
            prev = dot;
        }
        // The run's dots are consecutive sequence numbers of one replica, so
        // they are contiguous in key order: one splice on every target.
        self.nodes.insert_run(raw_nodes[1..].to_vec());
        let len = run.len();
        self.visible.extend(run);
        self.visible[index + 1..].rotate_right(len);
        self.cache.hint = index + values.len() - 1;
        self.state_version = self.state_version.wrapping_add(1);
        let dots: Vec<Dot> = raw_nodes.iter().map(|(d, _)| *d).collect();
        let ctx = CausalContext::from_sorted_dots(&dots).unwrap_or_default();
        // The delta is a chain hanging off the first node. Inside the delta
        // that node is ready only when it has no anchors (empty document);
        // then the whole chain is visible in order, otherwise none of it is.
        // Setting this directly avoids a rebuild of a possibly huge paste.
        let first = &raw_nodes[0].1;
        let visible = if first.parent.is_none() && first.right_origin.is_none() {
            dots
        } else {
            Vec::new()
        };
        Ok(Self {
            nodes: OrderedMap::from_sorted_unique(raw_nodes),
            ctx,
            deleted: CausalContext::new(),
            pruned: CausalContext::new(),
            cleared_ro: CausalContext::new(),
            visible,
            cache: OrderCache::default(),
            state_version: 0,
        })
    }

    /// Deletes the visible element at `index` (`index < self.len()`), stripping
    /// its payload immediately and returning the minimal deletion delta.
    pub fn delete(&mut self, index: usize) -> Result<Self, FugueError> {
        let len = self.visible.len();
        if index >= len {
            return Err(FugueError::IndexOutOfBounds { index, len });
        }
        let dot = self.visible.remove(index);
        if let Some(node) = self.nodes.get_mut(&dot) {
            node.value = None;
        }
        self.deleted.insert_dot(dot);
        self.state_version = self.state_version.wrapping_add(1);

        Ok(Self {
            nodes: OrderedMap::new(),
            ctx: CausalContext::new(),
            deleted: CausalContext::from_dot(dot),
            pruned: CausalContext::new(),
            cleared_ro: CausalContext::new(),
            visible: Vec::new(),
            cache: OrderCache::empty(),
            state_version: 0,
        })
    }

    /// Deletes all currently visible elements in `O(n log n)` worst case,
    /// stripping payloads immediately, resetting the visible search hint, and
    /// returning the minimal deletion delta (or bottom if already empty).
    #[must_use]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn clear(&mut self) -> Self {
        let removed = core::mem::take(&mut self.visible);
        if removed.is_empty() {
            return Self::bottom();
        }
        for &dot in &removed {
            if let Some(node) = self.nodes.get_mut(&dot) {
                node.value = None;
            }
        }
        let del_ctx = CausalContext::from_dot_set(removed);
        self.deleted = self.deleted.union(&del_ctx);
        self.cache.hint = 0;
        self.state_version = self.state_version.wrapping_add(1);
        Self {
            nodes: OrderedMap::new(),
            ctx: CausalContext::new(),
            deleted: del_ctx,
            pruned: CausalContext::new(),
            cleared_ro: CausalContext::new(),
            visible: Vec::new(),
            cache: OrderCache::empty(),
            state_version: 0,
        }
    }

    /// Runs decentralized 2-round causal-stability tombstone compaction against
    /// `tracker`, returning the minimal GC delta (`pruned`, `cleared_ro`, and
    /// any re-parented surviving children).
    ///
    /// A single worklist pass with live child / sibling / `right_origin`
    /// reference counts applies the three rules until none applies, in
    /// `O(n log n)` total (a fully deleted chain no longer needs one full
    /// rescan per pruned leaf):
    /// - clear the `right_origin` of a `ctx_stable_2` node that is the only
    ///   `Side::Right` child of its parent;
    /// - prune a `del_stable_2` leaf with no children and no `right_origin`
    ///   references;
    /// - collapse a `del_stable_2` degree-1 tombstone `T` that is the only
    ///   child on its `(parent, side)` slot by re-parenting its `ctx_stable_1`
    ///   child into `T`'s place.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn compact_tombstones(&mut self, tracker: &StabilityTracker) -> Self {
        let del_s2 = tracker.del_stable_2(&self.ctx).intersect(&self.deleted);
        let ctx_s2 = tracker.ctx_stable_2(&self.ctx);
        let ctx_s1 = tracker.ctx_stable_1();
        if del_s2.is_empty() && ctx_s2.is_empty() {
            return Self::bottom();
        }
        let n = self.nodes.len();
        let root = n;
        let dots: Vec<Dot> = self.nodes.keys().copied().collect();
        let slot_of = |target: Option<Dot>, me: usize| -> usize {
            match target {
                None => root,
                Some(d) => match dots.binary_search(&d) {
                    Ok(i) if i != me => i,
                    _ => NIL,
                },
            }
        };
        // Per node: parent slot, side bit, resolved `right_origin` slot, and
        // flag bits (1 = has `right_origin`, 2 = del_stable_2, 4 = ctx_stable_2,
        // 8 = ctx_stable_1, 16 = removed).
        let mut parent = vec![NIL; n];
        let mut side = vec![0usize; n];
        let mut ro = vec![NIL; n];
        let mut bits = vec![0u8; n];
        // Per `(slot, side)` group: child count and XOR of child indices, so a
        // group with exactly one child names it in `O(1)`.
        let mut sib = vec![0usize; 2 * (n + 1)];
        let mut sib_xor = vec![0usize; 2 * (n + 1)];
        let mut ro_ref = vec![0usize; n];
        for (i, (&dot, node)) in self.nodes.iter().enumerate() {
            parent[i] = slot_of(node.parent, i);
            side[i] = node.side as usize;
            if parent[i] != NIL {
                sib[2 * parent[i] + side[i]] += 1;
                sib_xor[2 * parent[i] + side[i]] ^= i;
            }
            if node.side == Side::Right && node.right_origin.is_some() {
                bits[i] |= 1;
                let r = slot_of(node.right_origin, i);
                if r < n {
                    ro[i] = r;
                    ro_ref[r] += 1;
                }
            }
            bits[i] |= (u8::from(del_s2.contains(dot)) << 1)
                | (u8::from(ctx_s2.contains(dot)) << 2)
                | (u8::from(ctx_s1.contains(dot)) << 3);
        }

        let mut gc = GcWork {
            parent,
            side,
            ro,
            bits,
            sib,
            sib_xor,
            ro_ref,
            pruned: Vec::new(),
            cleared: Vec::new(),
            reparented: Vec::new(),
            work: Vec::new(),
        };
        for j in 0..n {
            gc.try_clear(j, &dots, &mut self.nodes);
        }
        gc.work.extend((0..n).rev());

        while let Some(i) = gc.work.pop() {
            if i >= n || gc.bits[i] & (2 | 16) != 2 || gc.ro_ref[i] != 0 {
                continue;
            }
            let children = gc.sib[2 * i] + gc.sib[2 * i + 1];
            let p = gc.parent[i];
            if children == 0 {
                // Prune a stable leaf.
                gc.remove(i, &dots);
                if p != NIL {
                    let g = 2 * p + gc.side[i];
                    gc.sib[g] -= 1;
                    gc.sib_xor[g] ^= i;
                    gc.work.push(p);
                    if gc.side[i] == 1 && gc.sib[g] == 1 {
                        gc.try_clear(gc.sib_xor[g], &dots, &mut self.nodes);
                    }
                }
                continue;
            }
            if children != 1 || gc.bits[i] & 4 == 0 || p == NIL || gc.sib[2 * p + gc.side[i]] != 1 {
                continue;
            }
            let c_group = if gc.sib[2 * i] == 1 { 2 * i } else { 2 * i + 1 };
            let c = gc.sib_xor[c_group];
            if c == i || c == p || gc.bits[c] & 8 == 0 {
                continue;
            }
            // Collapse: `c` takes `i`'s place on `(p, side[i])`.
            let Some((t_parent, t_side)) = self.nodes.get(&dots[i]).map(|t| (t.parent, t.side))
            else {
                continue;
            };
            if let Some(child) = self.nodes.get_mut(&dots[c]) {
                child.parent = t_parent;
                child.side = t_side;
                child.right_origin = None;
            }
            gc.sib[c_group] -= 1;
            gc.sib_xor[2 * p + gc.side[i]] ^= i ^ c;
            gc.parent[c] = p;
            gc.side[c] = gc.side[i];
            gc.drop_ro(c);
            gc.cleared.push(dots[c]);
            gc.reparented.push(dots[c]);
            gc.remove(i, &dots);
            gc.work.push(p);
            gc.work.push(c);
        }
        let GcWork {
            pruned,
            cleared,
            reparented,
            ..
        } = gc;

        if pruned.is_empty() && cleared.is_empty() {
            return Self::bottom();
        }
        let gc_pruned = CausalContext::from_dot_set(pruned);
        self.nodes.retain(|d, _| !gc_pruned.contains(*d));
        // Hand freed tombstone memory back (matters for the capped WASM heap).
        self.nodes.shrink_to_fit();
        self.visible.shrink_to_fit();
        self.pruned = self.pruned.union(&gc_pruned);
        let gc_cleared_ro = CausalContext::from_dot_set(cleared).difference(&gc_pruned);
        self.cleared_ro = self
            .cleared_ro
            .union(&gc_cleared_ro)
            .difference(&self.pruned);
        let reparented = CausalContext::from_dot_set(reparented);
        self.state_version = self.state_version.wrapping_add(1);
        self.build_gc_delta(gc_pruned, gc_cleared_ro, &reparented)
    }

    fn build_gc_delta(
        &self,
        gc_pruned: CausalContext,
        gc_cleared_ro: CausalContext,
        reparented: &CausalContext,
    ) -> Self {
        if gc_pruned.is_empty() && gc_cleared_ro.is_empty() {
            return Self::bottom();
        }
        let surviving = reparented.difference(&gc_pruned);
        let mut raw_nodes = Vec::new();
        if !surviving.is_empty() {
            for (&dot, node) in &self.nodes {
                if surviving.contains(dot) {
                    raw_nodes.push((dot, node.clone()));
                }
            }
        }
        let delta_ctx = gc_pruned.union(&surviving);
        let delta_deleted = gc_pruned.union(&surviving.intersect(&self.deleted));
        Self::from_raw_parts(
            raw_nodes,
            delta_ctx,
            delta_deleted,
            gc_pruned,
            gc_cleared_ro,
        )
    }

    fn join_fast_unpruned(&mut self, other: &Self) {
        let del_changed = self.deleted.join_changed(&other.deleted);
        let _ = self.ctx.join_changed(&other.ctx);
        let mut struct_changed = false;
        let mut val_changed = false;
        let mut new_dots: Vec<Dot> = Vec::new();

        if del_changed {
            for (&dot, node) in &mut self.nodes {
                if node.value.is_some() && self.deleted.contains(dot) {
                    node.value = None;
                    val_changed = true;
                }
            }
        }

        for (&dot, other_node) in &other.nodes {
            if let Some(self_node) = self.nodes.get_mut(&dot) {
                let prev_val = self_node.value.clone();
                if self.deleted.contains(dot) {
                    self_node.value = None;
                } else if other_node.value > self_node.value {
                    self_node.value.clone_from(&other_node.value);
                }
                if self_node.value != prev_val {
                    val_changed = true;
                }
                if self.cleared_ro.contains(dot) && self_node.right_origin.is_some() {
                    self_node.right_origin = None;
                    struct_changed = true;
                }
            } else {
                let mut inserted = other_node.clone();
                if self.deleted.contains(dot) {
                    inserted.value = None;
                }
                if self.cleared_ro.contains(dot) || inserted.side == Side::Left {
                    inserted.right_origin = None;
                }
                self.nodes.insert(dot, inserted);
                new_dots.push(dot);
            }
        }

        if val_changed {
            self.visible.retain(|dot| !self.deleted.contains(*dot));
        }
        if struct_changed || (!new_dots.is_empty() && !self.try_place_new(&new_dots)) {
            self.rebuild_visible();
        }
        self.state_version = self.state_version.wrapping_add(1);
    }

    /// Places freshly joined nodes (`new_dots`, ascending) into `visible`
    /// without a rebuild when each is the first child on its `(parent, side)`
    /// slot and its parent is live (or the root).
    ///
    /// Such a node's subtree is just itself, so it sits immediately after a
    /// `Side::Right` parent or immediately before a `Side::Left` parent. Any
    /// other shape returns `false` and the caller falls back to a rebuild.
    fn try_place_new(&mut self, new_dots: &[Dot]) -> bool {
        // Each placement may memmove `visible`; big batches rebuild once instead.
        if !self.cache.valid || new_dots.len() > 64 {
            return false;
        }
        for (i, &dot) in new_dots.iter().enumerate() {
            let Some(node) = self.nodes.get(&dot) else {
                return false;
            };
            let (parent, side, live) = (node.parent, node.side, node.value.is_some());
            let ro = if side == Side::Right {
                node.right_origin
            } else {
                None
            };
            // Every dependency must already be placed: present, and not a
            // not-yet-processed node of this same batch (rules out cycles).
            for dep in [parent, ro].into_iter().flatten() {
                if !self.nodes.contains_key(&dep) || new_dots[i..].binary_search(&dep).is_ok() {
                    return false;
                }
            }
            let slot_taken = match parent {
                None => self.cache.root_slots & (1 << side as u8) != 0,
                Some(p) if side == Side::Left => self.cache.has_left.contains(p),
                Some(p) => self.cache.has_right.contains(p),
            };
            if slot_taken {
                return false;
            }
            if live {
                let idx = match parent {
                    None if side == Side::Left => 0,
                    None => self.visible.len(),
                    Some(p) => match self.find_visible(p) {
                        Some(pi) => pi + side as usize,
                        None => return false,
                    },
                };
                self.visible.insert(idx, dot);
                self.cache.hint = idx;
            }
            self.cache.occupy(parent, side);
        }
        true
    }

    /// Finds the visible index of `dot`, checking around the last incremental
    /// insert first (sequential typing hits in `O(1)`), else a linear scan.
    fn find_visible(&self, dot: Dot) -> Option<usize> {
        let hint = self.cache.hint;
        for idx in [hint, hint.wrapping_add(1), hint.wrapping_sub(1)] {
            if self.visible.get(idx) == Some(&dot) {
                return Some(idx);
            }
        }
        self.visible.iter().position(|&d| d == dot)
    }

    #[allow(clippy::too_many_arguments)]
    fn merge_single_node(
        resolver: &PrunedResolver,
        dot: Dot,
        primary: &FugueNode<T>,
        secondary: Option<&FugueNode<T>>,
        all_pruned: &CausalContext,
        all_deleted: &CausalContext,
        all_cleared_ro: &CausalContext,
        moved_dots: &mut Vec<Dot>,
    ) -> FugueNode<T> {
        let (p_a, s_a, moved_a) = resolver.resolve(primary.parent, primary.side, all_pruned);
        let (fp, fs, moved, raw_ro, raw_val) = if let Some(other_node) = secondary {
            let (p_b, s_b, moved_b) =
                resolver.resolve(other_node.parent, other_node.side, all_pruned);
            let (fp, fs) = choose_parent_edge((p_a, s_a), (p_b, s_b), all_pruned);
            // Prefer an anchor that still exists over a pruned one; otherwise
            // take the smaller, so the choice is symmetric.
            let pruned_ro = |ro: Option<Dot>| ro.is_some_and(|r| all_pruned.contains(r));
            let ro = match (
                pruned_ro(primary.right_origin),
                pruned_ro(other_node.right_origin),
            ) {
                (true, false) => other_node.right_origin,
                (false, true) => primary.right_origin,
                _ => primary.right_origin.min(other_node.right_origin),
            };
            let val = if other_node.value > primary.value {
                &other_node.value
            } else {
                &primary.value
            };
            let changed_parent = fp != primary.parent || fp != other_node.parent;
            (fp, fs, moved_a || moved_b || changed_parent, ro, val)
        } else {
            (p_a, s_a, moved_a, primary.right_origin, &primary.value)
        };
        if moved {
            moved_dots.push(dot);
        }
        FugueNode {
            parent: fp,
            side: fs,
            right_origin: if fs == Side::Left || all_cleared_ro.contains(dot) || moved {
                None
            } else {
                raw_ro
            },
            value: if all_deleted.contains(dot) {
                None
            } else {
                raw_val.clone()
            },
        }
    }

    #[allow(clippy::too_many_lines)]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn join_with_pruned(&mut self, other: &Self) {
        let all_pruned = self.pruned.union(&other.pruned);
        let all_deleted = self.deleted.union(&other.deleted).union(&all_pruned);
        let mut all_cleared_ro = self
            .cleared_ro
            .union(&other.cleared_ro)
            .difference(&all_pruned);
        let all_ctx = self.ctx.union(&other.ctx).union(&all_pruned);
        let resolver = PrunedResolver::new(&self.nodes, &other.nodes, &all_pruned);
        let mut moved_dots: Vec<Dot> = Vec::new();

        #[cfg(target_arch = "wasm32")]
        let new_nodes = {
            let a = self.nodes.as_slice();
            let b = other.nodes.as_slice();
            let mut raw = Vec::new();
            let (mut ia, mut ib) = (0, 0);
            while ia < a.len() || ib < b.len() {
                let (dot, primary, secondary) =
                    if ib >= b.len() || (ia < a.len() && a[ia].0 < b[ib].0) {
                        let r = (a[ia].0, &a[ia].1, None);
                        ia += 1;
                        r
                    } else if ia >= a.len() || b[ib].0 < a[ia].0 {
                        let r = (b[ib].0, &b[ib].1, None);
                        ib += 1;
                        r
                    } else {
                        let r = (a[ia].0, &a[ia].1, Some(&b[ib].1));
                        ia += 1;
                        ib += 1;
                        r
                    };
                if all_pruned.contains(dot) {
                    continue;
                }
                let merged = Self::merge_single_node(
                    &resolver,
                    dot,
                    primary,
                    secondary,
                    &all_pruned,
                    &all_deleted,
                    &all_cleared_ro,
                    &mut moved_dots,
                );
                raw.push((dot, merged));
            }
            OrderedMap::from_sorted_unique(raw)
        };

        #[cfg(not(target_arch = "wasm32"))]
        let new_nodes = {
            let mut map: OrderedMap<Dot, FugueNode<T>> = OrderedMap::new();
            for (&dot, self_node) in &self.nodes {
                if all_pruned.contains(dot) {
                    continue;
                }
                let merged = Self::merge_single_node(
                    &resolver,
                    dot,
                    self_node,
                    other.nodes.get(&dot),
                    &all_pruned,
                    &all_deleted,
                    &all_cleared_ro,
                    &mut moved_dots,
                );
                map.insert(dot, merged);
            }
            for (&dot, other_node) in &other.nodes {
                if all_pruned.contains(dot) || map.contains_key(&dot) {
                    continue;
                }
                let merged = Self::merge_single_node(
                    &resolver,
                    dot,
                    other_node,
                    None,
                    &all_pruned,
                    &all_deleted,
                    &all_cleared_ro,
                    &mut moved_dots,
                );
                map.insert(dot, merged);
            }
            map
        };
        all_cleared_ro = all_cleared_ro.union(&CausalContext::from_dot_set(moved_dots));

        #[cfg(not(target_arch = "wasm32"))]
        let changed = new_nodes != self.nodes
            || all_ctx != self.ctx
            || all_deleted != self.deleted
            || all_pruned != self.pruned
            || all_cleared_ro != self.cleared_ro;
        #[cfg(target_arch = "wasm32")]
        let changed = true;

        self.nodes = new_nodes;
        self.ctx = all_ctx;
        self.deleted = all_deleted;
        self.pruned = all_pruned;
        self.cleared_ro = all_cleared_ro;
        if changed {
            self.rebuild_visible();
        }
        self.state_version = self.state_version.wrapping_add(1);
    }
}

impl<T: Ord + Clone> JoinSemilattice for Fugue<T> {
    fn bottom() -> Self {
        Self::new()
    }

    fn is_bottom(&self) -> bool {
        self.nodes.is_empty()
            && self.ctx.is_empty()
            && self.deleted.is_empty()
            && self.pruned.is_empty()
            && self.cleared_ro.is_empty()
    }

    fn join(&mut self, other: &Self) {
        if other.is_bottom() {
            return;
        }

        {
            if other.nodes.is_empty()
                && other.pruned.is_empty()
                && other.cleared_ro.is_subset_of(&self.cleared_ro)
                && other.ctx.is_subset_of(&self.ctx)
            {
                if !self.deleted.join_changed(&other.deleted) {
                    return;
                }
                let mut stripped_any = false;
                for (&dot, node) in &mut self.nodes {
                    if node.value.is_some() && other.deleted.contains(dot) {
                        node.value = None;
                        stripped_any = true;
                    }
                }
                if stripped_any {
                    self.visible.retain(|dot| !other.deleted.contains(*dot));
                }
                self.state_version = self.state_version.wrapping_add(1);
                return;
            }

            // On `wasm32` the node map is a sorted `Vec`, so per-node inserts
            // cost a memmove each; large deltas take the linear merge instead.
            // Same-dot nodes must agree on structure here; a disagreement
            // (only possible from adversarial input) needs the symmetric merge
            // of `join_with_pruned` to stay commutative.
            if (cfg!(not(target_arch = "wasm32")) || other.nodes.len() <= 64)
                && other.pruned.is_subset_of(&self.pruned)
                && other.cleared_ro.is_subset_of(&self.cleared_ro)
                && other.nodes.iter().all(|(&d, n)| {
                    !self.pruned.contains(d)
                        && n.parent.is_none_or(|p| !self.pruned.contains(p))
                        && self.nodes.get(&d).is_none_or(|s| {
                            s.parent == n.parent
                                && s.side == n.side
                                && (s.right_origin == n.right_origin || self.cleared_ro.contains(d))
                        })
                })
            {
                self.join_fast_unpruned(other);
                return;
            }
        }

        self.join_with_pruned(other);
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn choose_parent_edge(
    a: (Option<Dot>, Side),
    b: (Option<Dot>, Side),
    all_pruned: &CausalContext,
) -> (Option<Dot>, Side) {
    let a_pruned = a.0.is_some_and(|p| all_pruned.contains(p));
    let b_pruned = b.0.is_some_and(|p| all_pruned.contains(p));
    if !a_pruned && b_pruned {
        return a;
    }
    if a_pruned && !b_pruned {
        return b;
    }
    if a >= b { a } else { b }
}

impl<T: Ord + Clone> DeltaCrdt for Fugue<T> {
    type Digest = FugueDigest;

    fn digest(&self) -> Self::Digest {
        FugueDigest {
            ctx: self.ctx.clone(),
            deleted: self.deleted.clone(),
            pruned: self.pruned.clone(),
            cleared_ro: self.cleared_ro.clone(),
            orphans: self.orphan_context(),
        }
    }

    /// Besides unseen nodes and context differences, the delta re-sends every
    /// node the peer reports as stranded (`peer.orphans`) whenever the local
    /// copy is not stranded itself. A peer that pruned a parent before
    /// receiving its child (for example after a lying stability report) can
    /// never attach that child on its own; the re-sent structure, merged with
    /// its copy, re-attaches it.
    fn delta_since(&self, peer: &Self::Digest) -> Self {
        self.delta_since_bounded(peer, usize::MAX, |_| 1).0
    }
}

impl<T: WireAtom> WireEncode for Fugue<T> {
    const WIRE_TAG: WireTag = WireTag::Fugue;

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError> {
        self.ctx.encode_body(w)?;
        self.deleted.encode_body(w)?;
        self.pruned.encode_body(w)?;
        self.cleared_ro.encode_body(w)?;
        w.write_usize(self.nodes.len())?;
        for (&dot, node) in &self.nodes {
            w.write_dot(dot)?;
            write_opt_dot(w, node.parent)?;
            w.write_u8(node.side as u8)?;
            write_opt_dot(w, node.right_origin)?;
            match &node.value {
                None => w.write_u8(0)?,
                Some(val) => {
                    w.write_u8(1)?;
                    val.encode_atom(w)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn write_opt_dot(w: &mut WireWriter, dot: Option<Dot>) -> Result<(), WireError> {
    match dot {
        None => w.write_u8(0),
        Some(d) => {
            w.write_u8(1)?;
            w.write_dot(d)
        }
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn read_opt_dot(r: &mut WireReader<'_>, self_dot: Dot) -> Result<Option<Dot>, WireError> {
    match r.read_u8()? {
        0 => Ok(None),
        1 => {
            let d = r.read_dot()?;
            if d == self_dot {
                return Err(WireError::InvalidData);
            }
            Ok(Some(d))
        }
        _ => Err(WireError::InvalidData),
    }
}

impl<T: WireAtom> WireDecode for Fugue<T> {
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let [ctx, deleted, pruned, cleared_ro] = decode_fugue_contexts(r)?;

        // Minimum per node: dot(2) + parent_flag(1) + side(1) + ro_flag(1) + val_flag(1) = 6 bytes.
        let node_count = r.read_len(6)?;
        if ctx.difference(&pruned).dot_count() != u64::try_from(node_count).ok() {
            return Err(WireError::InvalidData);
        }
        let mut raw_nodes: Vec<(Dot, FugueNode<T>)> = Vec::with_capacity(node_count);

        for _ in 0..node_count {
            let dot = r.read_dot()?;
            if let Some((prev_dot, _)) = raw_nodes.last() {
                if dot <= *prev_dot {
                    return Err(WireError::InvalidData);
                }
            }
            if pruned.contains(dot) || !ctx.contains(dot) {
                return Err(WireError::InvalidData);
            }

            let parent = read_opt_dot(r, dot)?;
            let side = Side::from_u8(r.read_u8()?)?;
            let right_origin = read_opt_dot(r, dot)?;
            if right_origin.is_some() && (side == Side::Left || cleared_ro.contains(dot)) {
                return Err(WireError::InvalidData);
            }
            let has_val = r.read_u8()?;
            if has_val > 1 || (has_val == 0) != deleted.contains(dot) {
                return Err(WireError::InvalidData);
            }
            let value = if has_val == 1 {
                Some(T::decode_atom(r)?)
            } else {
                None
            };

            raw_nodes.push((
                dot,
                FugueNode {
                    parent,
                    side,
                    right_origin,
                    value,
                },
            ));
        }

        Ok(Self::from_raw_parts(
            raw_nodes, ctx, deleted, pruned, cleared_ro,
        ))
    }
}
