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
}

impl WireEncode for FugueDigest {
    const WIRE_TAG: WireTag = WireTag::FugueDigest;

    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError> {
        self.ctx.encode_body(w)?;
        self.deleted.encode_body(w)?;
        self.pruned.encode_body(w)?;
        self.cleared_ro.encode_body(w)
    }
}

impl WireDecode for FugueDigest {
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let ctx = CausalContext::decode_body(r)?;
        let deleted = CausalContext::decode_body(r)?;
        let pruned = CausalContext::decode_body(r)?;
        let cleared_ro = CausalContext::decode_body(r)?;
        if !pruned.is_subset_of(&ctx) || !pruned.is_subset_of(&deleted) {
            return Err(WireError::InvalidData);
        }
        Ok(Self {
            ctx,
            deleted,
            pruned,
            cleared_ro,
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

struct DagReadiness {
    parent_idx: Vec<usize>,
    ro_idx: Vec<usize>,
    depth: Vec<u32>,
    ready_order: Vec<usize>,
}

struct GcCounts {
    dots: Vec<Dot>,
    root_slot: usize,
    child_count: Vec<usize>,
    unique_child: Vec<usize>,
    side_siblings: Vec<usize>,
    ro_ref_count: Vec<usize>,
    parent_slot: Vec<usize>,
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
        }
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

    /// Produces a [`StabilityReport`] for decentralized tombstone GC gossip.
    pub fn stability_report(&self, replica: ReplicaId) -> StabilityReport {
        StabilityReport {
            replica,
            ctx: self.ctx.clone(),
            deleted: self.deleted.clone(),
        }
    }

    /// Returns `true` if `ancestor` is an ancestor of `descendant` along parent links.
    ///
    /// `None` denotes the virtual `ROOT`, which is an ancestor of every node.
    fn is_ancestor(&self, ancestor: Option<Dot>, descendant: Dot) -> bool {
        let Some(anc) = ancestor else {
            return true;
        };
        let mut cur = Some(descendant);
        let limit = self.nodes.len();
        for _ in 0..=limit {
            let Some(id) = cur else {
                return false;
            };
            if id == anc {
                return true;
            }
            cur = self.nodes.get(&id).and_then(|n| n.parent);
        }
        false
    }

    /// Rebuilds the cached `visible` order using iterative Kahn topological
    /// readiness over the combined `(parent, Side::Right right_origin)` DAG and
    /// iterative `FugueMax` tree traversal.
    fn rebuild_visible(&mut self) {
        self.visible.clear();
        let node_len = self.nodes.len();
        if node_len == 0 {
            return;
        }

        let mut dots = Vec::with_capacity(node_len);
        let mut raw_nodes: Vec<&FugueNode<T>> = Vec::with_capacity(node_len);
        for (&dot, node) in &self.nodes {
            dots.push(dot);
            raw_nodes.push(node);
        }

        let sentinel_root = node_len;
        let dag = compute_dag_readiness(&dots, &raw_nodes, sentinel_root);
        if dag.ready_order.is_empty() {
            return;
        }

        let mut left_children: Vec<Vec<usize>> = vec![Vec::new(); node_len + 1];
        let mut right_children: Vec<Vec<usize>> = vec![Vec::new(); node_len + 1];
        for &idx in &dag.ready_order {
            let p_idx = dag.parent_idx[idx];
            match raw_nodes[idx].side {
                Side::Left => left_children[p_idx].push(idx),
                Side::Right => right_children[p_idx].push(idx),
            }
        }

        let cmp_ctx = TreeCmpCtx {
            dots: &dots,
            nodes: &raw_nodes,
            parent_idx: &dag.parent_idx,
            ro_idx: &dag.ro_idx,
            depth: &dag.depth,
            sentinel_root,
            max_steps: dag.ready_order.len().saturating_add(1),
        };

        for children in &mut left_children {
            if children.len() > 1 {
                children.sort_unstable_by(|&a, &b| dots[a].cmp(&dots[b]));
            }
        }
        for children in &mut right_children {
            if children.len() > 1 {
                children.sort_unstable_by(|&a, &b| cmp_ctx.cmp_right_siblings(a, b));
            }
        }

        let mut stack: Vec<(usize, bool)> =
            Vec::with_capacity(dag.ready_order.len().min(256).saturating_add(1));
        stack.push((sentinel_root, false));

        while let Some((cur, expanded)) = stack.pop() {
            if !expanded {
                for &rc in right_children[cur].iter().rev() {
                    stack.push((rc, false));
                }
                if cur != sentinel_root {
                    stack.push((cur, true));
                }
                for &lc in left_children[cur].iter().rev() {
                    stack.push((lc, false));
                }
            } else if raw_nodes[cur].value.is_some() {
                self.visible.push(dots[cur]);
            }
        }
    }

    fn build_gc_counts(&self) -> GcCounts {
        let n = self.nodes.len();
        let dots: Vec<Dot> = self.nodes.keys().copied().collect();
        let root_slot = n;
        let orphan_slot = n + 1;

        let mut child_count = vec![0usize; n + 1];
        let mut unique_child = vec![0usize; n + 1];
        let mut side_siblings = vec![0usize; 2 * (n + 1)];
        let mut ro_ref_count = vec![0usize; n];
        let mut parent_slot = vec![orphan_slot; n];

        for (idx, &dot) in dots.iter().enumerate() {
            if let Some(node) = self.nodes.get(&dot) {
                let p_slot = match node.parent {
                    None => root_slot,
                    Some(p) => dots.binary_search(&p).unwrap_or(orphan_slot),
                };
                parent_slot[idx] = p_slot;
                if p_slot <= root_slot {
                    child_count[p_slot] += 1;
                    unique_child[p_slot] = idx;
                    let sib_idx = p_slot * 2 + (node.side as usize);
                    side_siblings[sib_idx] += 1;
                }
                if node.side == Side::Right {
                    if let Some(ro) = node.right_origin {
                        if let Ok(target_idx) = dots.binary_search(&ro) {
                            ro_ref_count[target_idx] += 1;
                        }
                    }
                }
            }
        }

        GcCounts {
            dots,
            root_slot,
            child_count,
            unique_child,
            side_siblings,
            ro_ref_count,
            parent_slot,
        }
    }
}

fn compute_dag_readiness<T>(
    dots: &[Dot],
    raw_nodes: &[&FugueNode<T>],
    sentinel_root: usize,
) -> DagReadiness {
    let node_len = dots.len();
    let sentinel_missing = node_len + 1;

    let mut parent_idx = vec![sentinel_missing; node_len];
    let mut ro_idx = vec![sentinel_missing; node_len];
    let mut in_deg = vec![0u8; node_len];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); node_len];

    for idx in 0..node_len {
        let node = raw_nodes[idx];
        let p_slot = match node.parent {
            None => sentinel_root,
            Some(p) => match dots.binary_search(&p) {
                Ok(found) if found != idx => found,
                _ => sentinel_missing,
            },
        };
        let target_ro = if node.side == Side::Right {
            match node.right_origin {
                None => sentinel_root,
                Some(ro) => match dots.binary_search(&ro) {
                    Ok(found) if found != idx => found,
                    _ => sentinel_missing,
                },
            }
        } else {
            sentinel_root
        };

        if p_slot == sentinel_missing || target_ro == sentinel_missing {
            in_deg[idx] = u8::MAX;
            continue;
        }

        parent_idx[idx] = p_slot;
        ro_idx[idx] = target_ro;
        let mut deg = 0u8;
        if p_slot != sentinel_root {
            dependents[p_slot].push(idx);
            deg += 1;
        }
        if target_ro != sentinel_root && target_ro != p_slot {
            dependents[target_ro].push(idx);
            deg += 1;
        }
        in_deg[idx] = deg;
    }

    let mut ready_order = Vec::with_capacity(node_len);
    for (idx, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            ready_order.push(idx);
        }
    }

    let mut depth = vec![0u32; node_len];
    let mut head = 0usize;
    while head < ready_order.len() {
        let cur = ready_order[head];
        head += 1;
        let p_slot = parent_idx[cur];
        depth[cur] = if p_slot == sentinel_root {
            1
        } else {
            depth[p_slot].saturating_add(1)
        };
        for &dep in &dependents[cur] {
            if in_deg[dep] != u8::MAX && in_deg[dep] > 0 {
                in_deg[dep] -= 1;
                if in_deg[dep] == 0 {
                    ready_order.push(dep);
                }
            }
        }
    }

    DagReadiness {
        parent_idx,
        ro_idx,
        depth,
        ready_order,
    }
}

struct TreeCmpCtx<'a, T> {
    dots: &'a [Dot],
    nodes: &'a [&'a FugueNode<T>],
    parent_idx: &'a [usize],
    ro_idx: &'a [usize],
    depth: &'a [u32],
    sentinel_root: usize,
    max_steps: usize,
}

impl<T> TreeCmpCtx<'_, T> {
    /// Compares two `Side::Right` siblings under the same parent in `FugueMax` order:
    /// descending by `tree_order(right_origin)` (`None` = `+∞` first), tie-breaking
    /// ascending by `Dot`.
    fn cmp_right_siblings(&self, a: usize, b: usize) -> Ordering {
        let ra = self.ro_idx[a];
        let rb = self.ro_idx[b];
        if ra == rb {
            return self.dots[a].cmp(&self.dots[b]);
        }
        if ra == self.sentinel_root {
            return Ordering::Less;
        }
        if rb == self.sentinel_root {
            return Ordering::Greater;
        }
        self.cmp_tree(rb, ra)
            .then_with(|| self.dots[a].cmp(&self.dots[b]))
    }

    /// Iterative tail-loop `FugueMax` tree-order comparator on two ready nodes.
    fn cmp_tree(&self, mut x: usize, mut y: usize) -> Ordering {
        for _ in 0..self.max_steps {
            if x == y {
                return Ordering::Equal;
            }
            let mut cx = x;
            let mut cy = y;
            let mut dx = self.depth[cx];
            let mut dy = self.depth[cy];

            while dx > dy {
                let p = self.parent_idx[cx];
                if p == cy {
                    return match self.nodes[cx].side {
                        Side::Left => Ordering::Less,
                        Side::Right => Ordering::Greater,
                    };
                }
                cx = p;
                dx -= 1;
            }
            while dy > dx {
                let p = self.parent_idx[cy];
                if p == cx {
                    return match self.nodes[cy].side {
                        Side::Left => Ordering::Greater,
                        Side::Right => Ordering::Less,
                    };
                }
                cy = p;
                dy -= 1;
            }

            while self.parent_idx[cx] != self.parent_idx[cy] {
                cx = self.parent_idx[cx];
                cy = self.parent_idx[cy];
            }

            match (self.nodes[cx].side, self.nodes[cy].side) {
                (Side::Left, Side::Right) => return Ordering::Less,
                (Side::Right, Side::Left) => return Ordering::Greater,
                (Side::Left, Side::Left) => return self.dots[cx].cmp(&self.dots[cy]),
                (Side::Right, Side::Right) => {
                    let rx = self.ro_idx[cx];
                    let ry = self.ro_idx[cy];
                    if rx == ry {
                        return self.dots[cx].cmp(&self.dots[cy]);
                    }
                    if rx == self.sentinel_root {
                        return Ordering::Less;
                    }
                    if ry == self.sentinel_root {
                        return Ordering::Greater;
                    }
                    x = ry;
                    y = rx;
                }
            }
        }
        self.dots[x].cmp(&self.dots[y])
    }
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
            Some(right_dot) if self.is_ancestor(left_anchor, right_dot) => {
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

        let mut delta_nodes = OrderedMap::with_capacity(1);
        let delta_visible = if parent.is_none() && right_origin.is_none() {
            vec![dot]
        } else {
            Vec::new()
        };
        delta_nodes.insert(dot, node);

        Ok(Self {
            nodes: delta_nodes,
            ctx: CausalContext::from_dot(dot),
            deleted: CausalContext::new(),
            pruned: CausalContext::new(),
            cleared_ro: CausalContext::new(),
            visible: delta_visible,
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

        Ok(Self {
            nodes: OrderedMap::new(),
            ctx: CausalContext::new(),
            deleted: CausalContext::from_dot(dot),
            pruned: CausalContext::new(),
            cleared_ro: CausalContext::new(),
            visible: Vec::new(),
        })
    }

    /// Runs decentralized 2-round causal-stability tombstone compaction against
    /// `tracker`, returning the minimal GC delta (`pruned`, `cleared_ro`, and
    /// any re-parented surviving children).
    #[must_use]
    pub fn compact_tombstones(&mut self, tracker: &StabilityTracker) -> Self {
        let del_s2 = tracker.del_stable_2(&self.ctx);
        let ctx_s2 = tracker.ctx_stable_2(&self.ctx);
        let ctx_s1 = tracker.ctx_stable_1();

        if del_s2.is_empty() && ctx_s2.is_empty() {
            return Self::bottom();
        }

        let mut gc_pruned = CausalContext::new();
        let mut gc_cleared_ro = CausalContext::new();
        let mut reparented: Vec<Dot> = Vec::new();

        let max_rounds = self.nodes.len().saturating_add(1);
        for _ in 0..max_rounds {
            if self.nodes.is_empty() {
                break;
            }
            let mut counts = self.build_gc_counts();
            let cleared =
                self.gc_clear_dead_right_origins(&mut counts, &ctx_s2, &mut gc_cleared_ro);
            if self.gc_prune_leaves(&counts, &del_s2, &mut gc_pruned) {
                continue;
            }
            let collapsed = self.gc_collapse_chains(
                &counts,
                &del_s2,
                &ctx_s2,
                &ctx_s1,
                &mut gc_pruned,
                &mut gc_cleared_ro,
                &mut reparented,
            );
            if !cleared && !collapsed {
                break;
            }
        }

        self.build_gc_delta(gc_pruned, gc_cleared_ro, reparented)
    }

    fn gc_clear_dead_right_origins(
        &mut self,
        counts: &mut GcCounts,
        ctx_s2: &CausalContext,
        gc_cleared_ro: &mut CausalContext,
    ) -> bool {
        let mut progress = false;
        for (idx, &dot) in counts.dots.iter().enumerate() {
            let p_slot = counts.parent_slot[idx];
            if p_slot > counts.root_slot || !ctx_s2.contains(dot) {
                continue;
            }
            if counts.side_siblings[p_slot * 2 + (Side::Right as usize)] != 1 {
                continue;
            }
            if let Some(node) = self.nodes.get_mut(&dot) {
                if node.side == Side::Right && node.right_origin.is_some() {
                    if let Some(ro) = node.right_origin.take() {
                        if let Ok(target_idx) = counts.dots.binary_search(&ro) {
                            counts.ro_ref_count[target_idx] =
                                counts.ro_ref_count[target_idx].saturating_sub(1);
                        }
                    }
                    self.cleared_ro.insert_dot(dot);
                    gc_cleared_ro.insert_dot(dot);
                    progress = true;
                }
            }
        }
        progress
    }

    fn gc_prune_leaves(
        &mut self,
        counts: &GcCounts,
        del_s2: &CausalContext,
        gc_pruned: &mut CausalContext,
    ) -> bool {
        let mut pruned_any = false;
        for (idx, &dot) in counts.dots.iter().enumerate() {
            if counts.child_count[idx] == 0
                && counts.ro_ref_count[idx] == 0
                && self.deleted.contains(dot)
                && del_s2.contains(dot)
            {
                self.nodes.remove(&dot);
                self.pruned.insert_dot(dot);
                gc_pruned.insert_dot(dot);
                pruned_any = true;
            }
        }
        pruned_any
    }

    #[allow(clippy::too_many_arguments)]
    fn gc_collapse_chains(
        &mut self,
        counts: &GcCounts,
        del_s2: &CausalContext,
        ctx_s2: &CausalContext,
        ctx_s1: &CausalContext,
        gc_pruned: &mut CausalContext,
        gc_cleared_ro: &mut CausalContext,
        reparented: &mut Vec<Dot>,
    ) -> bool {
        let mut touched = vec![false; counts.dots.len() + 1];
        let mut progress = false;
        for (idx, &dot) in counts.dots.iter().enumerate() {
            let p_slot = counts.parent_slot[idx];
            if p_slot > counts.root_slot || touched[idx] || touched[p_slot] {
                continue;
            }
            if counts.child_count[idx] != 1 || counts.ro_ref_count[idx] != 0 {
                continue;
            }
            if !self.deleted.contains(dot) || !del_s2.contains(dot) || !ctx_s2.contains(dot) {
                continue;
            }
            let child_idx = counts.unique_child[idx];
            if touched[child_idx] || child_idx == idx {
                continue;
            }
            let child_dot = counts.dots[child_idx];
            if !ctx_s1.contains(child_dot) {
                continue;
            }
            let Some(t_node) = self.nodes.get(&dot) else {
                continue;
            };
            if t_node.parent == Some(child_dot) {
                continue;
            }
            if counts.side_siblings[p_slot * 2 + (t_node.side as usize)] != 1 {
                continue;
            }
            let (new_parent, new_side) = (t_node.parent, t_node.side);

            if let Some(child_node) = self.nodes.get_mut(&child_dot) {
                child_node.parent = new_parent;
                child_node.side = new_side;
                child_node.right_origin = None;
            }
            self.cleared_ro.insert_dot(child_dot);
            gc_cleared_ro.insert_dot(child_dot);
            reparented.push(child_dot);

            self.nodes.remove(&dot);
            self.pruned.insert_dot(dot);
            gc_pruned.insert_dot(dot);

            touched[idx] = true;
            touched[p_slot] = true;
            touched[child_idx] = true;
            progress = true;
        }
        progress
    }

    fn build_gc_delta(
        &self,
        gc_pruned: CausalContext,
        gc_cleared_ro: CausalContext,
        reparented: Vec<Dot>,
    ) -> Self {
        if gc_pruned.is_empty() && gc_cleared_ro.is_empty() {
            return Self::bottom();
        }
        let mut delta_nodes = OrderedMap::new();
        let mut delta_ctx = gc_pruned.clone();
        let mut delta_deleted = gc_pruned.clone();
        for dot in reparented {
            if let Some(node) = self.nodes.get(&dot) {
                delta_nodes.insert(dot, node.clone());
                delta_ctx.insert_dot(dot);
                if self.deleted.contains(dot) {
                    delta_deleted.insert_dot(dot);
                }
            }
        }
        let mut gc_delta = Self {
            nodes: delta_nodes,
            ctx: delta_ctx,
            deleted: delta_deleted,
            pruned: gc_pruned,
            cleared_ro: gc_cleared_ro,
            visible: Vec::new(),
        };
        if !gc_delta.nodes.is_empty() {
            gc_delta.rebuild_visible();
        }
        gc_delta
    }

    fn join_fast_unpruned(&mut self, other: &Self) {
        let del_changed = self.deleted.join_changed(&other.deleted);
        let _ = self.ctx.join_changed(&other.ctx);
        let mut struct_changed = false;
        let mut val_changed = false;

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
                struct_changed = true;
            }
        }

        if struct_changed {
            self.rebuild_visible();
        } else if val_changed {
            self.visible.retain(|dot| !self.deleted.contains(*dot));
        }
    }

    fn resolve_parent_across(
        &self,
        other: &Self,
        start_parent: Option<Dot>,
        start_side: Side,
        all_pruned: &CausalContext,
    ) -> (Option<Dot>, Side, bool) {
        let max_walk = self.nodes.len().saturating_add(other.nodes.len());
        let mut cur_p = start_parent;
        let mut cur_s = start_side;
        let mut moved = false;
        for _ in 0..=max_walk {
            let Some(anc) = cur_p else {
                break;
            };
            if !all_pruned.contains(anc) {
                break;
            }
            let next_edge = match (self.nodes.get(&anc), other.nodes.get(&anc)) {
                (Some(na), Some(nb)) => Some(choose_parent_edge(
                    (na.parent, na.side),
                    (nb.parent, nb.side),
                    all_pruned,
                )),
                (Some(na), None) => Some((na.parent, na.side)),
                (None, Some(nb)) => Some((nb.parent, nb.side)),
                (None, None) => None,
            };
            if let Some((next_p, next_s)) = next_edge {
                cur_p = next_p;
                cur_s = next_s;
                moved = true;
            } else {
                break;
            }
        }
        (cur_p, cur_s, moved)
    }

    fn merge_single_node(
        &self,
        other: &Self,
        dot: Dot,
        self_node: &FugueNode<T>,
        all_pruned: &CausalContext,
        all_deleted: &CausalContext,
        all_cleared_ro: &mut CausalContext,
    ) -> FugueNode<T> {
        let (p_a, s_a, moved_a) =
            self.resolve_parent_across(other, self_node.parent, self_node.side, all_pruned);
        if let Some(other_node) = other.nodes.get(&dot) {
            let (p_b, s_b, moved_b) =
                self.resolve_parent_across(other, other_node.parent, other_node.side, all_pruned);
            let (fp, fs) = choose_parent_edge((p_a, s_a), (p_b, s_b), all_pruned);
            if moved_a || moved_b {
                all_cleared_ro.insert_dot(dot);
            }
            let ro_cleared = fs == Side::Left
                || all_cleared_ro.contains(dot)
                || moved_a
                || moved_b
                || fp != self_node.parent
                || fp != other_node.parent;
            let right_origin = if ro_cleared {
                None
            } else if self_node.right_origin == other_node.right_origin {
                self_node.right_origin
            } else {
                self_node.right_origin.min(other_node.right_origin)
            };
            let value = if all_deleted.contains(dot) {
                None
            } else if other_node.value > self_node.value {
                other_node.value.clone()
            } else {
                self_node.value.clone()
            };
            FugueNode {
                parent: fp,
                side: fs,
                right_origin,
                value,
            }
        } else {
            if moved_a {
                all_cleared_ro.insert_dot(dot);
            }
            FugueNode {
                parent: p_a,
                side: s_a,
                right_origin: if s_a == Side::Left || all_cleared_ro.contains(dot) || moved_a {
                    None
                } else {
                    self_node.right_origin
                },
                value: if all_deleted.contains(dot) {
                    None
                } else {
                    self_node.value.clone()
                },
            }
        }
    }

    fn join_with_pruned(&mut self, other: &Self) {
        let all_pruned = self.pruned.union(&other.pruned);
        let all_deleted = self.deleted.union(&other.deleted).union(&all_pruned);
        let mut all_cleared_ro = self.cleared_ro.union(&other.cleared_ro);
        let all_ctx = self.ctx.union(&other.ctx).union(&all_pruned);

        let mut new_nodes: OrderedMap<Dot, FugueNode<T>> = OrderedMap::new();

        for (&dot, self_node) in &self.nodes {
            if all_pruned.contains(dot) {
                continue;
            }
            let merged = self.merge_single_node(
                other,
                dot,
                self_node,
                &all_pruned,
                &all_deleted,
                &mut all_cleared_ro,
            );
            new_nodes.insert(dot, merged);
        }

        for (&dot, other_node) in &other.nodes {
            if all_pruned.contains(dot) || new_nodes.contains_key(&dot) {
                continue;
            }
            let (fp, fs, moved) =
                self.resolve_parent_across(other, other_node.parent, other_node.side, &all_pruned);
            if moved {
                all_cleared_ro.insert_dot(dot);
            }
            new_nodes.insert(
                dot,
                FugueNode {
                    parent: fp,
                    side: fs,
                    right_origin: if fs == Side::Left || all_cleared_ro.contains(dot) || moved {
                        None
                    } else {
                        other_node.right_origin
                    },
                    value: if all_deleted.contains(dot) {
                        None
                    } else {
                        other_node.value.clone()
                    },
                },
            );
        }

        let changed = new_nodes != self.nodes
            || all_ctx != self.ctx
            || all_deleted != self.deleted
            || all_pruned != self.pruned
            || all_cleared_ro != self.cleared_ro;

        self.nodes = new_nodes;
        self.ctx = all_ctx;
        self.deleted = all_deleted;
        self.pruned = all_pruned;
        self.cleared_ro = all_cleared_ro;
        if changed {
            self.rebuild_visible();
        }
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
            return;
        }

        if other.pruned.is_subset_of(&self.pruned)
            && other.cleared_ro.is_subset_of(&self.cleared_ro)
            && other.nodes.iter().all(|(&d, n)| {
                !self.pruned.contains(d) && n.parent.is_none_or(|p| !self.pruned.contains(p))
            })
        {
            self.join_fast_unpruned(other);
            return;
        }

        self.join_with_pruned(other);
    }
}

fn choose_parent_edge(
    a: (Option<Dot>, Side),
    b: (Option<Dot>, Side),
    all_pruned: &CausalContext,
) -> (Option<Dot>, Side) {
    if a == b {
        return a;
    }
    let a_pruned = a.0.is_some_and(|p| all_pruned.contains(p));
    let b_pruned = b.0.is_some_and(|p| all_pruned.contains(p));
    match (a_pruned, b_pruned) {
        (false, true) => a,
        (true, false) => b,
        _ => a.max(b),
    }
}

impl<T: Ord + Clone> DeltaCrdt for Fugue<T> {
    type Digest = FugueDigest;

    fn digest(&self) -> Self::Digest {
        FugueDigest {
            ctx: self.ctx.clone(),
            deleted: self.deleted.clone(),
            pruned: self.pruned.clone(),
            cleared_ro: self.cleared_ro.clone(),
        }
    }

    fn delta_since(&self, peer: &Self::Digest) -> Self {
        let mut delta_nodes = OrderedMap::new();
        let mut delta_ctx = self.pruned.difference(&peer.pruned);
        for (&dot, node) in &self.nodes {
            if !peer.ctx.contains(dot) {
                delta_nodes.insert(dot, node.clone());
                delta_ctx.insert_dot(dot);
            }
        }
        let delta_pruned = self.pruned.difference(&peer.pruned);
        let delta_deleted = self.deleted.difference(&peer.deleted).union(&delta_pruned);
        let delta_cleared_ro = self.cleared_ro.difference(&peer.cleared_ro);

        let mut delta = Self {
            nodes: delta_nodes,
            ctx: delta_ctx,
            deleted: delta_deleted,
            pruned: delta_pruned,
            cleared_ro: delta_cleared_ro,
            visible: Vec::new(),
        };
        if !delta.nodes.is_empty() {
            delta.rebuild_visible();
        }
        delta
    }
}

impl<T: WireAtom> WireEncode for Fugue<T> {
    const WIRE_TAG: WireTag = WireTag::Fugue;

    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError> {
        self.ctx.encode_body(w)?;
        self.deleted.encode_body(w)?;
        self.pruned.encode_body(w)?;
        self.cleared_ro.encode_body(w)?;
        w.write_usize(self.nodes.len())?;
        for (&dot, node) in &self.nodes {
            w.write_dot(dot)?;
            match node.parent {
                None => w.write_u8(0)?,
                Some(p) => {
                    w.write_u8(1)?;
                    w.write_dot(p)?;
                }
            }
            w.write_u8(node.side as u8)?;
            match node.right_origin {
                None => w.write_u8(0)?,
                Some(ro) => {
                    w.write_u8(1)?;
                    w.write_dot(ro)?;
                }
            }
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

impl<T: WireAtom> WireDecode for Fugue<T> {
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let ctx = CausalContext::decode_body(r)?;
        let deleted = CausalContext::decode_body(r)?;
        let pruned = CausalContext::decode_body(r)?;
        let cleared_ro = CausalContext::decode_body(r)?;

        if !pruned.is_subset_of(&ctx) || !pruned.is_subset_of(&deleted) {
            return Err(WireError::InvalidData);
        }

        // Minimum per node: dot(2) + parent_flag(1) + side(1) + ro_flag(1) + val_flag(1) = 6 bytes.
        let node_count = r.read_len(6)?;
        let mut raw_nodes: Vec<(Dot, FugueNode<T>)> = Vec::with_capacity(node_count);
        let mut seen_nodes = CausalContext::new();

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
            seen_nodes.insert_dot(dot);

            let parent = match r.read_u8()? {
                0 => None,
                1 => {
                    let p = r.read_dot()?;
                    if p == dot {
                        return Err(WireError::InvalidData);
                    }
                    Some(p)
                }
                _ => return Err(WireError::InvalidData),
            };
            let side = Side::from_u8(r.read_u8()?)?;
            let right_origin = match r.read_u8()? {
                0 => None,
                1 => {
                    if side == Side::Left || cleared_ro.contains(dot) {
                        return Err(WireError::InvalidData);
                    }
                    let ro = r.read_dot()?;
                    if ro == dot {
                        return Err(WireError::InvalidData);
                    }
                    Some(ro)
                }
                _ => return Err(WireError::InvalidData),
            };
            let value = match r.read_u8()? {
                0 => {
                    if !deleted.contains(dot) {
                        return Err(WireError::InvalidData);
                    }
                    None
                }
                1 => {
                    if deleted.contains(dot) {
                        return Err(WireError::InvalidData);
                    }
                    Some(T::decode_atom(r)?)
                }
                _ => return Err(WireError::InvalidData),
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

        if seen_nodes.union(&pruned) != ctx {
            return Err(WireError::InvalidData);
        }

        let mut fugue = Self {
            nodes: OrderedMap::from_sorted_unique(raw_nodes),
            ctx,
            deleted,
            pruned,
            cleared_ro,
            visible: Vec::new(),
        };
        fugue.rebuild_visible();
        Ok(fugue)
    }
}
