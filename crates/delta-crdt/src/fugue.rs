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
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let (ctx, deleted) = CausalContext::decode_pair(r)?;
        let (pruned, cleared_ro) = CausalContext::decode_pair(r)?;
        if !pruned.is_subset_of(&ctx)
            || !pruned.is_subset_of(&deleted)
            || !cleared_ro.intersect(&pruned).is_empty()
        {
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
    depth: Vec<usize>,
    ready_order: Vec<usize>,
}

#[cfg(not(target_arch = "wasm32"))]
struct GcCounts {
    dots: Vec<Dot>,
    root_slot: usize,
    unique_child: Vec<usize>,
    side_siblings: Vec<usize>,
    ro_ref_count: Vec<usize>,
    parent_slot: Vec<usize>,
}

#[cfg(not(target_arch = "wasm32"))]
impl GcCounts {
    fn child_count(&self, slot: usize) -> usize {
        self.side_siblings[slot * 2] + self.side_siblings[slot * 2 + 1]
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
        }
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
    #[allow(clippy::too_many_lines)]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn rebuild_visible(&mut self) {
        self.visible.clear();
        let node_len = self.nodes.len();
        if node_len == 0 {
            return;
        }

        let sentinel_root = node_len;
        let sentinel_missing = node_len + 1;
        // Bit 0: 1 if Side::Right, 0 if Side::Left. Bit 1: 1 if live (`value.is_some()`).
        let mut flags = Vec::with_capacity(node_len);
        let mut parent_idx = vec![sentinel_missing; node_len];
        let mut ro_idx = vec![sentinel_missing; node_len];

        #[cfg(not(target_arch = "wasm32"))]
        let dots: Vec<Dot> = self.nodes.keys().copied().collect();

        for (idx, (_, node)) in self.nodes.iter().enumerate() {
            flags.push((node.side as usize) | (usize::from(node.value.is_some()) << 1));
            #[cfg(target_arch = "wasm32")]
            let (p, r) = {
                let slice = self.nodes.as_slice();
                let p = resolve_slice_dot(slice, node.parent, idx, sentinel_root, sentinel_missing);
                let r = if node.side == Side::Right {
                    resolve_slice_dot(
                        slice,
                        node.right_origin,
                        idx,
                        sentinel_root,
                        sentinel_missing,
                    )
                } else {
                    sentinel_root
                };
                (p, r)
            };
            #[cfg(not(target_arch = "wasm32"))]
            let (p, r) = {
                let p = resolve_dot_slot(&dots, node.parent, idx, sentinel_root, sentinel_missing);
                let r = if node.side == Side::Right {
                    resolve_dot_slot(
                        &dots,
                        node.right_origin,
                        idx,
                        sentinel_root,
                        sentinel_missing,
                    )
                } else {
                    sentinel_root
                };
                (p, r)
            };
            parent_idx[idx] = p;
            ro_idx[idx] = r;
        }

        let dag = compute_dag_readiness(parent_idx, ro_idx, sentinel_root);
        if dag.ready_order.is_empty() {
            return;
        }

        // Intrusive linked lists in one flat `Vec<usize>`:
        // `[child_head(2*(n+1)), child_next(n)]`.
        let head_len = 2 * (node_len + 1);
        let mut child_links = vec![usize::MAX; head_len + node_len];
        for &idx in &dag.ready_order {
            let slot = dag.parent_idx[idx] * 2 + (flags[idx] & 1);
            child_links[head_len + idx] = child_links[slot];
            child_links[slot] = idx;
        }

        let cmp_ctx = TreeCmpCtx {
            flags: &flags,
            parent_idx: &dag.parent_idx,
            ro_idx: &dag.ro_idx,
            depth: &dag.depth,
            sentinel_root,
            max_steps: dag.ready_order.len().saturating_add(1),
        };

        // Explicit stack of `(node_index << 1) | expanded_bit`.
        let mut stack = vec![sentinel_root << 1];
        let mut children_buf = Vec::new();

        while let Some(frame) = stack.pop() {
            let cur = frame >> 1;
            let expanded = (frame & 1) != 0;
            if !expanded {
                let mut side = 1usize;
                loop {
                    if side == 0 && cur != sentinel_root {
                        stack.push((cur << 1) | 1);
                    }
                    collect_children(
                        &child_links[..head_len],
                        &child_links[head_len..],
                        cur * 2 + side,
                        &mut children_buf,
                    );
                    if children_buf.len() > 1 {
                        crate::map::compact_sort_by(&mut children_buf, |&a, &b| {
                            if side != 0 {
                                cmp_ctx.cmp_right_siblings(a, b)
                            } else {
                                a.cmp(&b)
                            }
                        });
                    }
                    for &child in children_buf.iter().rev() {
                        stack.push(child << 1);
                    }
                    if side == 0 {
                        break;
                    }
                    side = 0;
                }
            } else if (flags[cur] & 2) != 0 {
                #[cfg(target_arch = "wasm32")]
                self.visible.push(self.nodes.as_slice()[cur].0);
                #[cfg(not(target_arch = "wasm32"))]
                self.visible.push(dots[cur]);
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn build_gc_counts(&self) -> GcCounts {
        let n = self.nodes.len();
        let dots: Vec<Dot> = self.nodes.keys().copied().collect();
        let root_slot = n;
        let orphan_slot = n + 1;

        let mut unique_child = vec![0usize; n + 1];
        let mut side_siblings = vec![0usize; 2 * (n + 1)];
        let mut ro_ref_count = vec![0usize; n];
        let mut parent_slot = vec![orphan_slot; n];

        for (idx, (_, node)) in self.nodes.iter().enumerate() {
            let p_slot = resolve_dot_slot(&dots, node.parent, idx, root_slot, orphan_slot);
            parent_slot[idx] = p_slot;
            if p_slot <= root_slot {
                unique_child[p_slot] = idx;
                side_siblings[p_slot * 2 + (node.side as usize)] += 1;
            }
            if node.side == Side::Right {
                let r_slot =
                    resolve_dot_slot(&dots, node.right_origin, idx, root_slot, orphan_slot);
                if r_slot < n {
                    ro_ref_count[r_slot] += 1;
                }
            }
        }

        GcCounts {
            dots,
            root_slot,
            unique_child,
            side_siblings,
            ro_ref_count,
            parent_slot,
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
fn resolve_slice_dot<T>(
    slice: &[(Dot, FugueNode<T>)],
    target: Option<Dot>,
    self_idx: usize,
    sentinel_root: usize,
    sentinel_missing: usize,
) -> usize {
    match target {
        None => sentinel_root,
        Some(d) => match slice.binary_search_by_key(&d, |&(k, _)| k) {
            Ok(found) if found != self_idx => found,
            _ => sentinel_missing,
        },
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_dot_slot(
    dots: &[Dot],
    target: Option<Dot>,
    self_idx: usize,
    sentinel_root: usize,
    sentinel_missing: usize,
) -> usize {
    match target {
        None => sentinel_root,
        Some(d) => match dots.binary_search(&d) {
            Ok(found) if found != self_idx => found,
            _ => sentinel_missing,
        },
    }
}

fn collect_children(head: &[usize], next: &[usize], slot: usize, out: &mut Vec<usize>) {
    out.clear();
    let mut cur = head[slot];
    while cur != usize::MAX {
        out.push(cur);
        cur = next[cur];
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
fn compute_dag_readiness(
    parent_idx: Vec<usize>,
    ro_idx: Vec<usize>,
    sentinel_root: usize,
) -> DagReadiness {
    let node_len = parent_idx.len();
    let mut depth = vec![0usize; node_len];
    let mut ready_order = Vec::with_capacity(node_len);

    for pass in 0..node_len {
        let mut progress = false;
        let forward = pass % 2 == 0;
        for step in 0..node_len {
            let idx = if forward { step } else { node_len - 1 - step };
            if depth[idx] != 0 {
                continue;
            }
            let p_slot = parent_idx[idx];
            let r_slot = ro_idx[idx];
            let p_ready = p_slot == sentinel_root || (p_slot < node_len && depth[p_slot] != 0);
            let r_ready = r_slot == sentinel_root || (r_slot < node_len && depth[r_slot] != 0);
            if p_ready && r_ready {
                depth[idx] = if p_slot == sentinel_root {
                    1
                } else {
                    depth[p_slot].saturating_add(1)
                };
                ready_order.push(idx);
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }

    DagReadiness {
        parent_idx,
        ro_idx,
        depth,
        ready_order,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn compute_dag_readiness(
    parent_idx: Vec<usize>,
    ro_idx: Vec<usize>,
    sentinel_root: usize,
) -> DagReadiness {
    let node_len = parent_idx.len();
    let sentinel_missing = node_len + 1;

    let mut in_deg = vec![0usize; node_len];
    let mut dep_head = vec![usize::MAX; node_len];
    let mut dep_to = Vec::with_capacity(node_len);
    let mut dep_next = Vec::with_capacity(node_len);

    for idx in 0..node_len {
        let p_slot = parent_idx[idx];
        let target_ro = ro_idx[idx];
        if p_slot == sentinel_missing || target_ro == sentinel_missing {
            in_deg[idx] = usize::MAX;
            continue;
        }
        let mut deg = 0usize;
        if p_slot != sentinel_root {
            let edge = dep_to.len();
            dep_to.push(idx);
            dep_next.push(dep_head[p_slot]);
            dep_head[p_slot] = edge;
            deg += 1;
        }
        if target_ro != sentinel_root && target_ro != p_slot {
            let edge = dep_to.len();
            dep_to.push(idx);
            dep_next.push(dep_head[target_ro]);
            dep_head[target_ro] = edge;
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

    let mut depth = vec![0usize; node_len];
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
        let mut edge = dep_head[cur];
        while edge != usize::MAX {
            let dep = dep_to[edge];
            if in_deg[dep] != usize::MAX && in_deg[dep] > 0 {
                in_deg[dep] -= 1;
                if in_deg[dep] == 0 {
                    ready_order.push(dep);
                }
            }
            edge = dep_next[edge];
        }
    }

    DagReadiness {
        parent_idx,
        ro_idx,
        depth,
        ready_order,
    }
}

struct TreeCmpCtx<'a> {
    flags: &'a [usize],
    parent_idx: &'a [usize],
    ro_idx: &'a [usize],
    depth: &'a [usize],
    sentinel_root: usize,
    max_steps: usize,
}

impl TreeCmpCtx<'_> {
    /// Compares two `Side::Right` siblings under the same parent in `FugueMax` order:
    /// descending by `tree_order(right_origin)` (`None` = `+∞` first), tie-breaking
    /// ascending by `Dot` (equivalent to ascending index since nodes are sorted by `Dot`).
    fn cmp_right_siblings(&self, a: usize, b: usize) -> Ordering {
        let ra = self.ro_idx[a];
        let rb = self.ro_idx[b];
        if ra == rb {
            return a.cmp(&b);
        }
        if ra == self.sentinel_root {
            return Ordering::Less;
        }
        if rb == self.sentinel_root {
            return Ordering::Greater;
        }
        self.cmp_tree(rb, ra).then_with(|| a.cmp(&b))
    }

    fn walk_up_to(&self, mut c: usize, mut steps: usize, target: usize) -> Result<usize, Ordering> {
        while steps > 0 {
            let p = self.parent_idx[c];
            if p == target {
                return Err(if (self.flags[c] & 1) == 0 {
                    Ordering::Less
                } else {
                    Ordering::Greater
                });
            }
            c = p;
            steps -= 1;
        }
        Ok(c)
    }

    /// Iterative tail-loop `FugueMax` tree-order comparator on two ready nodes.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn cmp_tree(&self, mut x: usize, mut y: usize) -> Ordering {
        for _ in 0..self.max_steps {
            if x == y {
                return Ordering::Equal;
            }
            let mut cx = x;
            let mut cy = y;
            let dx = self.depth[cx];
            let dy = self.depth[cy];
            match dx.cmp(&dy) {
                Ordering::Greater => match self.walk_up_to(cx, dx - dy, cy) {
                    Ok(next) => cx = next,
                    Err(ord) => return ord,
                },
                Ordering::Less => match self.walk_up_to(cy, dy - dx, cx) {
                    Ok(next) => cy = next,
                    Err(ord) => return ord.reverse(),
                },
                Ordering::Equal => {}
            }

            while self.parent_idx[cx] != self.parent_idx[cy] {
                cx = self.parent_idx[cx];
                cy = self.parent_idx[cy];
            }

            let sx = self.flags[cx] & 1;
            let sy = self.flags[cy] & 1;
            match (sx, sy) {
                (0, 1) => return Ordering::Less,
                (1, 0) => return Ordering::Greater,
                (0, 0) => return cx.cmp(&cy),
                _ => {
                    let rx = self.ro_idx[cx];
                    let ry = self.ro_idx[cy];
                    if rx == ry {
                        return cx.cmp(&cy);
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
        x.cmp(&y)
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
        #[cfg(target_arch = "wasm32")]
        self.rebuild_visible();
        #[cfg(not(target_arch = "wasm32"))]
        self.visible.insert(index, dot);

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
        })
    }

    /// Deletes the visible element at `index` (`index < self.len()`), stripping
    /// its payload immediately and returning the minimal deletion delta.
    pub fn delete(&mut self, index: usize) -> Result<Self, FugueError> {
        let len = self.visible.len();
        if index >= len {
            return Err(FugueError::IndexOutOfBounds { index, len });
        }
        #[cfg(target_arch = "wasm32")]
        let dot = self.visible[index];
        #[cfg(not(target_arch = "wasm32"))]
        let dot = self.visible.remove(index);
        if let Some(node) = self.nodes.get_mut(&dot) {
            node.value = None;
        }
        self.deleted.insert_dot(dot);
        #[cfg(target_arch = "wasm32")]
        self.rebuild_visible();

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
    #[cfg(target_arch = "wasm32")]
    #[allow(clippy::too_many_lines)]
    #[inline(never)]
    pub fn compact_tombstones(&mut self, tracker: &StabilityTracker) -> Self {
        let del_s2 = tracker.del_stable_2(&self.ctx).intersect(&self.deleted);
        let ctx_s2 = tracker.ctx_stable_2(&self.ctx);
        let ctx_s1 = tracker.ctx_stable_1();
        if del_s2.is_empty() && ctx_s2.is_empty() {
            return Self::bottom();
        }
        let mut gc_pruned = CausalContext::new();
        let mut gc_cleared_ro = CausalContext::new();
        let mut reparented = CausalContext::new();
        let max_rounds = self.nodes.len().saturating_add(1);
        for _ in 0..max_rounds {
            let n = self.nodes.len();
            if n == 0 {
                break;
            }
            let root_slot = n;
            let orphan_slot = n + 1;
            // Single flat scratch buffer:
            // [side_siblings(2*(n+1)), ro_refs(n), parent_slot(n), unique_child(n+1)]
            let sib_len = 2 * (n + 1);
            let ro_off = sib_len;
            let par_off = ro_off + n;
            let uq_off = par_off + n;
            let mut scratch = vec![0usize; uq_off + n + 1];
            {
                let slice = self.nodes.as_slice();
                for (idx, (_, node)) in slice.iter().enumerate() {
                    let p = resolve_slice_dot(slice, node.parent, idx, root_slot, orphan_slot);
                    scratch[par_off + idx] = p;
                    if p <= root_slot {
                        scratch[uq_off + p] = idx;
                        scratch[p * 2 + (node.side as usize)] += 1;
                    }
                    if node.side == Side::Right {
                        let r = resolve_slice_dot(
                            slice,
                            node.right_origin,
                            idx,
                            root_slot,
                            orphan_slot,
                        );
                        if r < n {
                            scratch[ro_off + r] += 1;
                        }
                    }
                }
            }
            let mut progress = false;
            for idx in 0..n {
                let p = scratch[par_off + idx];
                if p <= root_slot && scratch[p * 2 + 1] == 1 {
                    let (dot, node) = &mut self.nodes.as_mut_vec()[idx];
                    let dot = *dot;
                    if node.side == Side::Right
                        && node.right_origin.is_some()
                        && ctx_s2.contains(dot)
                    {
                        node.right_origin = None;
                        gc_cleared_ro.insert_dot(dot);
                        progress = true;
                    }
                }
            }
            if progress {
                continue;
            }
            for idx in (0..n).rev() {
                let dot = self.nodes.as_slice()[idx].0;
                if scratch[idx * 2] + scratch[idx * 2 + 1] == 0
                    && scratch[ro_off + idx] == 0
                    && del_s2.contains(dot)
                {
                    self.nodes.as_mut_vec().remove(idx);
                    gc_pruned.insert_dot(dot);
                    progress = true;
                }
            }
            if progress {
                continue;
            }
            for idx in 0..n {
                let p = scratch[par_off + idx];
                if p > root_slot
                    || scratch[idx * 2] + scratch[idx * 2 + 1] != 1
                    || scratch[ro_off + idx] != 0
                {
                    continue;
                }
                let (dot, t_parent, t_side) = {
                    let (d, t) = &self.nodes.as_slice()[idx];
                    (*d, t.parent, t.side)
                };
                if scratch[p * 2 + (t_side as usize)] != 1 || !del_s2.contains(dot) {
                    continue;
                }
                let c_idx = scratch[uq_off + idx];
                let c_dot = self.nodes.as_slice()[c_idx].0;
                if c_idx == idx || t_parent == Some(c_dot) || !ctx_s1.contains(c_dot) {
                    continue;
                }
                let c_node = &mut self.nodes.as_mut_vec()[c_idx].1;
                c_node.parent = t_parent;
                c_node.side = t_side;
                c_node.right_origin = None;
                gc_cleared_ro.insert_dot(c_dot);
                reparented.insert_dot(c_dot);
                self.nodes.as_mut_vec().remove(idx);
                gc_pruned.insert_dot(dot);
                progress = true;
                break;
            }
            if !progress {
                break;
            }
        }
        self.pruned = self.pruned.union(&gc_pruned);
        let gc_cleared_ro = gc_cleared_ro.difference(&gc_pruned);
        self.cleared_ro = self
            .cleared_ro
            .union(&gc_cleared_ro)
            .difference(&self.pruned);
        self.build_gc_delta(gc_pruned, gc_cleared_ro, &reparented)
    }

    /// Runs decentralized 2-round causal-stability tombstone compaction against
    /// `tracker`, returning the minimal GC delta (`pruned`, `cleared_ro`, and
    /// any re-parented surviving children).
    #[must_use]
    #[cfg(not(target_arch = "wasm32"))]
    pub fn compact_tombstones(&mut self, tracker: &StabilityTracker) -> Self {
        let del_s2 = tracker.del_stable_2(&self.ctx);
        let ctx_s2 = tracker.ctx_stable_2(&self.ctx);
        let ctx_s1 = tracker.ctx_stable_1();

        if del_s2.is_empty() && ctx_s2.is_empty() {
            return Self::bottom();
        }

        let mut gc_pruned = CausalContext::new();
        let mut gc_cleared_ro = CausalContext::new();
        let mut reparented = CausalContext::new();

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

        self.cleared_ro = self.cleared_ro.difference(&self.pruned);
        let gc_cleared_ro = gc_cleared_ro.difference(&gc_pruned);
        self.build_gc_delta(gc_pruned, gc_cleared_ro, &reparented)
    }

    #[cfg(not(target_arch = "wasm32"))]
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

    #[cfg(not(target_arch = "wasm32"))]
    fn gc_prune_leaves(
        &mut self,
        counts: &GcCounts,
        del_s2: &CausalContext,
        gc_pruned: &mut CausalContext,
    ) -> bool {
        let mut pruned_any = false;
        for (idx, &dot) in counts.dots.iter().enumerate() {
            if counts.child_count(idx) == 0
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

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    fn gc_collapse_chains(
        &mut self,
        counts: &GcCounts,
        del_s2: &CausalContext,
        ctx_s2: &CausalContext,
        ctx_s1: &CausalContext,
        gc_pruned: &mut CausalContext,
        gc_cleared_ro: &mut CausalContext,
        reparented: &mut CausalContext,
    ) -> bool {
        let mut touched = vec![0usize; counts.dots.len() + 1];
        let mut progress = false;
        for (idx, &dot) in counts.dots.iter().enumerate() {
            let p_slot = counts.parent_slot[idx];
            if p_slot > counts.root_slot || touched[idx] != 0 || touched[p_slot] != 0 {
                continue;
            }
            if counts.child_count(idx) != 1 || counts.ro_ref_count[idx] != 0 {
                continue;
            }
            if !self.deleted.contains(dot) || !del_s2.contains(dot) || !ctx_s2.contains(dot) {
                continue;
            }
            let child_idx = counts.unique_child[idx];
            if touched[child_idx] != 0 || child_idx == idx {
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
            reparented.insert_dot(child_dot);

            self.nodes.remove(&dot);
            self.pruned.insert_dot(dot);
            gc_pruned.insert_dot(dot);

            touched[idx] = 1;
            touched[p_slot] = 1;
            touched[child_idx] = 1;
            progress = true;
        }
        progress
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

    #[cfg(not(target_arch = "wasm32"))]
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

    #[allow(clippy::too_many_arguments)]
    fn merge_single_node(
        &self,
        other: &Self,
        dot: Dot,
        primary: &FugueNode<T>,
        secondary: Option<&FugueNode<T>>,
        all_pruned: &CausalContext,
        all_deleted: &CausalContext,
        all_cleared_ro: &mut CausalContext,
    ) -> FugueNode<T> {
        let (p_a, s_a, moved_a) =
            self.resolve_parent_across(other, primary.parent, primary.side, all_pruned);
        let (fp, fs, moved, raw_ro, raw_val) = if let Some(other_node) = secondary {
            let (p_b, s_b, moved_b) =
                self.resolve_parent_across(other, other_node.parent, other_node.side, all_pruned);
            let (fp, fs) = choose_parent_edge((p_a, s_a), (p_b, s_b), all_pruned);
            let ro = if primary.right_origin == other_node.right_origin {
                primary.right_origin
            } else {
                primary.right_origin.min(other_node.right_origin)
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
            all_cleared_ro.insert_dot(dot);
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

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn join_with_pruned(&mut self, other: &Self) {
        let all_pruned = self.pruned.union(&other.pruned);
        let all_deleted = self.deleted.union(&other.deleted).union(&all_pruned);
        let mut all_cleared_ro = self
            .cleared_ro
            .union(&other.cleared_ro)
            .difference(&all_pruned);
        let all_ctx = self.ctx.union(&other.ctx).union(&all_pruned);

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
                let merged = self.merge_single_node(
                    other,
                    dot,
                    primary,
                    secondary,
                    &all_pruned,
                    &all_deleted,
                    &mut all_cleared_ro,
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
                let merged = self.merge_single_node(
                    other,
                    dot,
                    self_node,
                    other.nodes.get(&dot),
                    &all_pruned,
                    &all_deleted,
                    &mut all_cleared_ro,
                );
                map.insert(dot, merged);
            }
            for (&dot, other_node) in &other.nodes {
                if all_pruned.contains(dot) || map.contains_key(&dot) {
                    continue;
                }
                let merged = self.merge_single_node(
                    other,
                    dot,
                    other_node,
                    None,
                    &all_pruned,
                    &all_deleted,
                    &mut all_cleared_ro,
                );
                map.insert(dot, merged);
            }
            map
        };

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

        #[cfg(not(target_arch = "wasm32"))]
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
        }
    }

    fn delta_since(&self, peer: &Self::Digest) -> Self {
        let mut raw_nodes = Vec::new();
        for (&dot, node) in &self.nodes {
            if !peer.ctx.contains(dot) {
                raw_nodes.push((dot, node.clone()));
            }
        }
        let delta_pruned = self.pruned.difference(&peer.pruned);
        let delta_ctx = self.ctx.difference(&peer.ctx).union(&delta_pruned);
        let delta_deleted = self
            .deleted
            .difference(&peer.deleted)
            .union(&self.deleted.intersect(&delta_ctx));
        let delta_cleared_ro = self.cleared_ro.difference(&peer.cleared_ro);

        Self::from_raw_parts(
            raw_nodes,
            delta_ctx,
            delta_deleted,
            delta_pruned,
            delta_cleared_ro,
        )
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
        let FugueDigest {
            ctx,
            deleted,
            pruned,
            cleared_ro,
        } = FugueDigest::decode_body(r)?;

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
