//! Target-adaptive canonical ordered map.
//!
//! Uses `BTreeMap` on native targets for O(log N) operations and a sorted `Vec`
//! on `wasm32` targets to avoid `BTreeMap` monomorphization bloat in compact
//! WebAssembly builds while preserving identical ascending key order.

use alloc::vec::Vec;
use core::borrow::Borrow;

#[cfg(not(target_arch = "wasm32"))]
use alloc::collections::BTreeMap;

/// A canonical ascending-key map backed by `BTreeMap` on native targets and
/// sorted `Vec<(K, V)>` on `wasm32`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct OrderedMap<K, V> {
    #[cfg(not(target_arch = "wasm32"))]
    inner: BTreeMap<K, V>,
    #[cfg(target_arch = "wasm32")]
    inner: Vec<(K, V)>,
}

impl<K: Ord, V> Default for OrderedMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Ord, V> OrderedMap<K, V> {
    /// Creates an empty map.
    pub fn new() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            inner: BTreeMap::new(),
            #[cfg(target_arch = "wasm32")]
            inner: Vec::new(),
        }
    }

    /// Creates an empty map pre-sized for `capacity` entries on `wasm32`.
    pub fn with_capacity(capacity: usize) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = capacity;
            Self::new()
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self {
                inner: Vec::with_capacity(capacity),
            }
        }
    }

    /// Builds a map from a strictly ascending, unique `(K, V)` vector.
    ///
    /// Callers must guarantee keys are strictly increasing.
    pub fn from_sorted_unique(entries: Vec<(K, V)>) -> Self {
        debug_assert!(entries.windows(2).all(|w| w[0].0 < w[1].0));
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self {
                inner: entries.into_iter().collect(),
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self { inner: entries }
        }
    }

    /// Returns the number of entries in the map.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` if the map contains no entries.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Removes all entries from the map.
    pub fn clear(&mut self) {
        self.inner.clear();
    }

    /// Returns the underlying sorted `(K, V)` slice on `wasm32`.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn as_slice(&self) -> &[(K, V)] {
        &self.inner
    }

    #[cfg(target_arch = "wasm32")]
    fn find_index<Q>(&self, key: &Q) -> Result<usize, usize>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.inner.binary_search_by(|(k, _)| k.borrow().cmp(key))
    }

    /// Returns `true` if the map contains `key`.
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.inner.contains_key(key)
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.find_index(key).is_ok()
        }
    }

    /// Returns a shared reference to the value for `key`, if present.
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.inner.get(key)
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.find_index(key).ok().map(|idx| &self.inner[idx].1)
        }
    }

    /// Returns a mutable reference to the value for `key`, if present.
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.inner.get_mut(key)
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.find_index(key).ok().map(|idx| &mut self.inner[idx].1)
        }
    }

    /// Inserts `(key, value)`, returning the previous value if `key` existed.
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.inner.insert(key, value)
        }
        #[cfg(target_arch = "wasm32")]
        {
            match self.find_index(&key) {
                Ok(idx) => Some(core::mem::replace(&mut self.inner[idx].1, value)),
                Err(idx) => {
                    self.inner.insert(idx, (key, value));
                    None
                }
            }
        }
    }

    /// Releases unused capacity (a no-op for the native `BTreeMap`).
    pub fn shrink_to_fit(&mut self) {
        #[cfg(target_arch = "wasm32")]
        self.inner.shrink_to_fit();
    }

    /// Inserts a strictly ascending run of new keys. When the whole run falls
    /// between two neighbouring existing keys (as a fresh run of one
    /// replica's dots does), the `wasm32` sorted `Vec` takes it in a single
    /// splice instead of one memmove per key.
    pub fn insert_run(&mut self, run: Vec<(K, V)>) {
        #[cfg(target_arch = "wasm32")]
        if let (Some(first), Some(last)) = (run.first(), run.last()) {
            let at = self.inner.partition_point(|(k, _)| k < &first.0);
            if self.inner.get(at).is_none_or(|(k, _)| k > &last.0) {
                // Append, then rotate into place: no temporary tail copy.
                let len = run.len();
                self.inner.extend(run);
                self.inner[at..].rotate_right(len);
                return;
            }
        }
        for (k, v) in run {
            let _ = self.insert(k, v);
        }
    }

    /// Removes `key` from the map, returning its value if it was present.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.inner.remove(key)
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.find_index(key)
                .ok()
                .map(|idx| self.inner.remove(idx).1)
        }
    }

    /// Retains only entries satisfying `predicate`.
    pub fn retain<F>(&mut self, mut predicate: F)
    where
        F: FnMut(&K, &mut V) -> bool,
    {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.inner.retain(|k, v| predicate(k, v));
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.retain_mut(|(k, v)| predicate(k, v));
        }
    }

    /// Iterates over entries in strictly ascending key order.
    pub fn iter(&self) -> Iter<'_, K, V> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Iter {
                inner: self.inner.iter(),
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            Iter {
                inner: self.inner.iter(),
            }
        }
    }

    /// Mutably iterates over entries in strictly ascending key order.
    pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            IterMut {
                inner: self.inner.iter_mut(),
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            IterMut {
                inner: self.inner.iter_mut(),
            }
        }
    }

    /// Iterates over keys in strictly ascending order.
    pub fn keys(&self) -> impl ExactSizeIterator<Item = &K> + DoubleEndedIterator {
        self.iter().map(|(k, _)| k)
    }

    /// Iterates over values in ascending key order.
    pub fn values(&self) -> impl ExactSizeIterator<Item = &V> + DoubleEndedIterator {
        self.iter().map(|(_, v)| v)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<V> OrderedMap<Vec<u8>, V> {
    /// Appends clones of all keys in `[lo, hi)` satisfying `predicate` into
    /// `out` in `O(log n + m)` time without scanning the rest of the map.
    pub(crate) fn collect_range_keys(
        &self,
        lo: &[u8],
        hi: &[u8],
        mut predicate: impl FnMut(&[u8]) -> bool,
        out: &mut Vec<Vec<u8>>,
    ) {
        use core::ops::Bound::{Excluded, Included};
        for (k, _) in self.inner.range::<[u8], _>((Included(lo), Excluded(hi))) {
            if predicate(k.as_slice()) {
                out.push(k.clone());
            }
        }
    }
}

impl<'a, K: Ord, V> IntoIterator for &'a OrderedMap<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = Iter<'a, K, V>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, K: Ord, V> IntoIterator for &'a mut OrderedMap<K, V> {
    type Item = (&'a K, &'a mut V);
    type IntoIter = IterMut<'a, K, V>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

/// Shared iterator over [`OrderedMap`] entries.
pub struct Iter<'a, K, V> {
    #[cfg(not(target_arch = "wasm32"))]
    inner: alloc::collections::btree_map::Iter<'a, K, V>,
    #[cfg(target_arch = "wasm32")]
    inner: core::slice::Iter<'a, (K, V)>,
}

impl<'a, K, V> Iterator for Iter<'a, K, V> {
    type Item = (&'a K, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.inner.next()
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.next().map(|(k, v)| (k, v))
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K, V> DoubleEndedIterator for Iter<'_, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.inner.next_back()
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.next_back().map(|(k, v)| (k, v))
        }
    }
}

impl<K, V> ExactSizeIterator for Iter<'_, K, V> {
    fn len(&self) -> usize {
        self.inner.len()
    }
}

/// Mutable iterator over [`OrderedMap`] entries.
pub struct IterMut<'a, K, V> {
    #[cfg(not(target_arch = "wasm32"))]
    inner: alloc::collections::btree_map::IterMut<'a, K, V>,
    #[cfg(target_arch = "wasm32")]
    inner: core::slice::IterMut<'a, (K, V)>,
}

impl<'a, K, V> Iterator for IterMut<'a, K, V> {
    type Item = (&'a K, &'a mut V);

    fn next(&mut self) -> Option<Self::Item> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.inner.next()
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.next().map(|(k, v)| (&*k, v))
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K, V> DoubleEndedIterator for IterMut<'_, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.inner.next_back()
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.inner.next_back().map(|(k, v)| (&*k, v))
        }
    }
}

impl<K, V> ExactSizeIterator for IterMut<'_, K, V> {
    fn len(&self) -> usize {
        self.inner.len()
    }
}

/// Compact O(N log N) worst-case iterative heapsort used on `wasm32` to avoid
/// pulling in ~14 KB of `core::slice::sort::unstable` monomorphizations.
#[cfg(target_arch = "wasm32")]
pub(crate) fn compact_sort_by<T, F>(slice: &mut [T], mut cmp: F)
where
    F: FnMut(&T, &T) -> core::cmp::Ordering,
{
    let n = slice.len();
    if n < 2 {
        return;
    }
    let mut start = n / 2;
    let mut end = n;
    while end > 1 {
        if start > 0 {
            start -= 1;
        } else {
            end -= 1;
            slice.swap(end, 0);
        }
        let mut root = start;
        loop {
            let child = root * 2 + 1;
            if child >= end {
                break;
            }
            let mut swap_idx = root;
            if cmp(&slice[swap_idx], &slice[child]) == core::cmp::Ordering::Less {
                swap_idx = child;
            }
            if child + 1 < end
                && cmp(&slice[swap_idx], &slice[child + 1]) == core::cmp::Ordering::Less
            {
                swap_idx = child + 1;
            }
            if swap_idx == root {
                break;
            }
            slice.swap(root, swap_idx);
            root = swap_idx;
        }
    }
}

/// Native target delegates directly to `slice::sort_unstable_by`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn compact_sort_by<T, F>(slice: &mut [T], cmp: F)
where
    F: FnMut(&T, &T) -> core::cmp::Ordering,
{
    slice.sort_unstable_by(cmp);
}
