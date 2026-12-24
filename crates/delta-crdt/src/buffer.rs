//! Bounded anti-entropy delta-group batching buffer.

use alloc::collections::VecDeque;

use crate::JoinSemilattice;

/// Default maximum number of buffered delta entries before oldest entries are
/// coalesced into a delta-group.
pub const DEFAULT_MAX_BUFFER_ENTRIES: usize = 64;

/// Bounded buffer that collects outgoing deltas, coalesces oldest entries when
/// full to bound memory during prolonged partitions, and prunes acknowledged
/// prefixes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaBuffer<T> {
    entries: VecDeque<(u64, T)>,
    next_seq: u64,
    max_entries: usize,
    coalesced_merges: u64,
}

impl<T: JoinSemilattice> Default for DeltaBuffer<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: JoinSemilattice> DeltaBuffer<T> {
    /// Creates a new buffer with [`DEFAULT_MAX_BUFFER_ENTRIES`] capacity.
    pub fn new() -> Self {
        Self::with_max_entries(DEFAULT_MAX_BUFFER_ENTRIES)
    }

    /// Creates a new buffer capped at `max_entries` (clamped to at least `1`).
    pub fn with_max_entries(max_entries: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            entries: VecDeque::with_capacity(cap),
            next_seq: 1,
            max_entries: cap,
            coalesced_merges: 0,
        }
    }

    /// Returns the configured entry cap.
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// Returns the number of currently buffered delta entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no deltas are currently buffered.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns how many times oldest entries were coalesced to enforce the cap.
    pub fn coalesced_merges(&self) -> u64 {
        self.coalesced_merges
    }

    /// Appends `delta` and returns its monotonically increasing sequence number.
    ///
    /// If the buffer is already at `max_entries`, the oldest two entries are
    /// joined into a single delta-group before appending so memory stays
    /// strictly bounded without dropping unacknowledged mutations.
    pub fn push(&mut self, delta: T) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);

        if self.entries.len() >= self.max_entries {
            if self.max_entries == 1 {
                if let Some((front_seq, front_delta)) = self.entries.front_mut() {
                    front_delta.join(&delta);
                    *front_seq = seq;
                    self.coalesced_merges = self.coalesced_merges.saturating_add(1);
                    return seq;
                }
            } else if let Some((_, oldest)) = self.entries.pop_front() {
                if let Some((_, second)) = self.entries.front_mut() {
                    second.join(&oldest);
                    self.coalesced_merges = self.coalesced_merges.saturating_add(1);
                }
            }
        }

        self.entries.push_back((seq, delta));
        seq
    }

    /// Removes all buffered entries covered by sequence numbers `<= ack_seq`.
    pub fn ack(&mut self, ack_seq: u64) {
        while let Some(&(seq, _)) = self.entries.front() {
            if seq <= ack_seq {
                self.entries.pop_front();
            } else {
                break;
            }
        }
    }

    /// Joins all currently buffered deltas into a single delta-group.
    pub fn pending_group(&self) -> Option<T> {
        let mut iter = self.entries.iter();
        let (_, first) = iter.next()?;
        let mut acc = first.clone();
        for (_, d) in iter {
            acc.join(d);
        }
        Some(acc)
    }

    /// Joins all buffered deltas with sequence `> since_seq`, returning the
    /// highest covered sequence number along with the combined delta-group.
    pub fn pending_since(&self, since_seq: u64) -> Option<(u64, T)> {
        let mut acc: Option<T> = None;
        let mut max_seq = since_seq;
        for (seq, d) in &self.entries {
            if *seq > since_seq {
                max_seq = *seq;
                match &mut acc {
                    Some(existing) => existing.join(d),
                    None => acc = Some(d.clone()),
                }
            }
        }
        acc.map(|group| (max_seq, group))
    }

    /// Removes and returns all buffered deltas joined into a single delta-group.
    pub fn drain_group(&mut self) -> Option<T> {
        let group = self.pending_group();
        self.entries.clear();
        group
    }
}
