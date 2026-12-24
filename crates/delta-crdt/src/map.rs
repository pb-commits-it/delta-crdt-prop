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
            self.inner
                .binary_search_by(|(k, _)| k.borrow().cmp(key))
                .is_ok()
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
            self.inner
                .binary_search_by(|(k, _)| k.borrow().cmp(key))
                .ok()
                .map(|idx| &self.inner[idx].1)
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
            self.inner
                .binary_search_by(|(k, _)| k.borrow().cmp(key))
                .ok()
                .map(|idx| &mut self.inner[idx].1)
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
            match self.inner.binary_search_by(|(k, _)| k.cmp(&key)) {
                Ok(idx) => Some(core::mem::replace(&mut self.inner[idx].1, value)),
                Err(idx) => {
                    self.inner.insert(idx, (key, value));
                    None
                }
            }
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
            self.inner
                .binary_search_by(|(k, _)| k.borrow().cmp(key))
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
