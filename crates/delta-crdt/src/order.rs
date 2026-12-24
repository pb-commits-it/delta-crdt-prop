//! Worst-case-bounded tree-order helpers for [`crate::Fugue`] rebuilds.
//!
//! - [`OrderList`]: an order-maintenance list (Bender et al. range
//!   relabeling) that answers "does item `a` come before item `b`" in `O(1)`
//!   and inserts in amortized `O(log n)`.
//! - [`SiblingTrees`]: one AA-tree per `(parent, side)` sibling group, keyed by
//!   a caller-supplied comparator, that inserts in `O(log k)` and reports the
//!   in-order predecessor of the new sibling.
//!
//! Together they let a rebuild place every node in `O(log n)` amortized time,
//! independent of tree depth, sibling fan-out, or `right_origin` layout.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

/// Sentinel "no item / no node" index.
pub(crate) const NIL: usize = usize::MAX;

/// Labels live in `[0, 2^LABEL_BITS)`.
const LABEL_BITS: u32 = 62;

/// Doubly linked order-maintenance list over pre-sized item ids.
///
/// Relabeling follows Bender et al., "Two simplified algorithms for
/// maintaining order in a list" (2002): when a gap is exhausted, find the
/// smallest aligned label range around the crowded item whose item count is
/// at most `1.5^i` for a range of `2^i` labels, and spread those items evenly.
/// That gives amortized `O(log n)` insertion for any insertion pattern
/// (appending at one end included), and `O(1)` order comparison.
pub(crate) struct OrderList {
    label: Vec<u64>,
    next: Vec<usize>,
    prev: Vec<usize>,
}

impl OrderList {
    /// Creates a list with room for `items` ids whose ids
    /// `base, base + 1, base + 2` form the initial root `[begin, self, end]` run.
    pub(crate) fn new(items: usize, base: usize) -> Self {
        let mut list = Self {
            label: vec![0; items],
            next: vec![NIL; items],
            prev: vec![NIL; items],
        };
        let top = (1u64 << LABEL_BITS) - 1;
        list.label[base + 1] = top / 2;
        list.label[base + 2] = top;
        list.next[base] = base + 1;
        list.next[base + 1] = base + 2;
        list.prev[base + 1] = base;
        list.prev[base + 2] = base + 1;
        list
    }

    /// Returns the label of item `id` (only meaningful once linked).
    pub(crate) fn label(&self, id: usize) -> u64 {
        self.label[id]
    }

    /// Returns the item linked after `id`, or [`NIL`].
    pub(crate) fn next(&self, id: usize) -> usize {
        self.next[id]
    }

    /// Links the three unlinked items `id, id + 1, id + 2` (a node's
    /// `[begin, self, end]` run) immediately after the linked item `after`
    /// (`after` must not be the root `end` item).
    pub(crate) fn insert_run_after(&mut self, after: usize, id: usize) {
        if self.label[self.next[after]] - self.label[after] < 4 {
            self.relabel_around(after);
        }
        let lo = self.label[after];
        let quarter = (self.label[self.next[after]] - lo) / 4;
        let succ = self.next[after];
        let mut prev = after;
        for k in 0..3 {
            self.label[id + k] = lo + quarter * (k as u64 + 1);
            self.next[prev] = id + k;
            self.prev[id + k] = prev;
            prev = id + k;
        }
        self.next[id + 2] = succ;
        self.prev[succ] = id + 2;
    }

    /// Spreads the items of the smallest sparse-enough aligned range around
    /// `x` evenly, leaving every gap in it `>= 4`.
    fn relabel_around(&mut self, x: usize) {
        let (mut first, mut last, mut count) = (x, x, 1u64);
        // `3^i` saturates for large `i`, which only makes huge ranges accept
        // sooner; the gap condition below still guarantees correctness.
        let (mut pow2, mut pow3) = (1u64, 1u64);
        for i in 1..=LABEL_BITS {
            pow2 *= 2;
            pow3 = pow3.saturating_mul(3);
            let lo = self.label[x] & !((1u64 << i) - 1);
            let hi = lo | ((1u64 << i) - 1);
            while self.prev[first] != NIL && self.label[self.prev[first]] >= lo {
                first = self.prev[first];
                count += 1;
            }
            while self.next[last] != NIL && self.label[self.next[last]] <= hi {
                last = self.next[last];
                count += 1;
            }
            // Sparse enough: count <= 1.5^i, and room for gaps of 4.
            if count.saturating_mul(pow2) <= pow3 && pow2 >= 4 * (count + 1) {
                let step = pow2 / (count + 1);
                let mut z = first;
                let mut k = 1u64;
                loop {
                    self.label[z] = lo + step * k;
                    if z == last {
                        break;
                    }
                    z = self.next[z];
                    k += 1;
                }
                return;
            }
        }
    }
}

/// Per-group AA-trees sharing one node pool (node `i` lives in exactly one group).
pub(crate) struct SiblingTrees {
    root: Vec<usize>,
    left: Vec<usize>,
    right: Vec<usize>,
    level: Vec<u8>,
}

impl SiblingTrees {
    /// Creates `groups` empty trees over a pool of `nodes` node ids.
    pub(crate) fn new(groups: usize, nodes: usize) -> Self {
        Self {
            root: vec![NIL; groups],
            left: vec![NIL; nodes],
            right: vec![NIL; nodes],
            level: vec![0; nodes],
        }
    }

    /// Inserts `x` into `group` ordered by `cmp` and returns the in-order
    /// predecessor of `x` within the group (or [`NIL`] if `x` is first).
    pub(crate) fn insert(
        &mut self,
        group: usize,
        x: usize,
        cmp: &dyn Fn(usize, usize) -> Ordering,
    ) -> usize {
        let mut pred = NIL;
        let root = self.root[group];
        self.root[group] = self.insert_at(root, x, cmp, &mut pred);
        pred
    }

    fn insert_at(
        &mut self,
        t: usize,
        x: usize,
        cmp: &dyn Fn(usize, usize) -> Ordering,
        pred: &mut usize,
    ) -> usize {
        if t == NIL {
            self.level[x] = 1;
            return x;
        }
        if cmp(x, t) == Ordering::Less {
            let l = self.left[t];
            self.left[t] = self.insert_at(l, x, cmp, pred);
        } else {
            *pred = t;
            let r = self.right[t];
            self.right[t] = self.insert_at(r, x, cmp, pred);
        }
        // Skew: rotate right when the left child shares our level.
        let mut t = t;
        let l = self.left[t];
        if l != NIL && self.level[l] == self.level[t] {
            self.left[t] = self.right[l];
            self.right[l] = t;
            t = l;
        }
        // Split: rotate left and promote when two right links share our level.
        let r = self.right[t];
        if r != NIL && self.right[r] != NIL && self.level[self.right[r]] == self.level[t] {
            self.right[t] = self.left[r];
            self.left[r] = t;
            self.level[r] = self.level[r].saturating_add(1);
            t = r;
        }
        t
    }
}
