//! Decentralized 2-round causal-stability tracking for safe tombstone compaction.
//!
//! Each peer periodically gossips a [`StabilityReport`] carrying its observed
//! structural context `ctx` and deletion set `deleted`. A [`StabilityTracker`]
//! tracks the monotonic union of every cluster member's reports and computes
//! exact 1-round and 2-round stability contexts against a replica's local `ctx`.
//!
//! # Trust model
//!
//! Tombstone GC is only as safe as the reports it is fed:
//! - Membership is closed. Every replica that may write must be a tracker
//!   member, and the application must drop operations from non-members before
//!   joining them. As a backstop, stability is withheld entirely while the
//!   local context contains dots from a replica outside the membership.
//! - Each report must arrive over a channel that authenticates its sender.
//!   [`StabilityTracker::observe_from`] only accepts a report whose `replica`
//!   field equals that authenticated sender, so one peer cannot fill in (or
//!   advance) another peer's row.
//! - A member that lies about its *own* row can still trigger premature GC.
//!   That cannot be detected locally; anti-entropy then repairs the resulting
//!   orphans because [`crate::Fugue`] re-sends re-parented nodes to peers
//!   whose digest has not yet seen the re-parenting.

use alloc::vec::Vec;

use crate::JoinSemilattice;
use crate::context::CausalContext;
use crate::dot::ReplicaId;
use crate::wire::{WireDecode, WireEncode, WireError, WireReader, WireTag, WireWriter};

/// Gossip message summarizing one replica's observed insertions and deletions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StabilityReport {
    /// Replica that generated this report.
    pub replica: ReplicaId,
    /// All structural insertions observed by `replica`.
    pub ctx: CausalContext,
    /// All deletions observed by `replica` (need not be a subset of `ctx`).
    pub deleted: CausalContext,
}

impl WireEncode for StabilityReport {
    const WIRE_TAG: WireTag = WireTag::StabilityReport;

    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError> {
        w.write_u64(self.replica)?;
        self.ctx.encode_body(w)?;
        self.deleted.encode_body(w)
    }
}

impl WireDecode for StabilityReport {
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let replica = r.read_u64()?;
        let (ctx, deleted) = CausalContext::decode_pair(r)?;
        Ok(Self {
            replica,
            ctx,
            deleted,
        })
    }
}

/// Monotonic cluster stability matrix for a known set of replicas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StabilityTracker {
    /// Sorted unique `(replica, observed_ctx, observed_deleted)` rows.
    rows: Vec<(ReplicaId, CausalContext, CausalContext)>,
}

impl StabilityTracker {
    /// Creates a new tracker for the fixed membership set `peers`.
    ///
    /// Duplicate replica IDs are deduplicated and stored in ascending order.
    pub fn new(peers: impl IntoIterator<Item = ReplicaId>) -> Self {
        let mut rows: Vec<(ReplicaId, CausalContext, CausalContext)> = Vec::new();
        for peer in peers {
            if let Err(idx) = rows.binary_search_by_key(&peer, |&(r, _, _)| r) {
                rows.insert(idx, (peer, CausalContext::new(), CausalContext::new()));
            }
        }
        Self { rows }
    }

    /// Creates a tracker from an already-sorted, deduplicated slice of peer IDs.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub(crate) fn from_sorted_peers(peers: &[ReplicaId]) -> Self {
        let mut rows = Vec::new();
        for &peer in peers {
            rows.push((peer, CausalContext::new(), CausalContext::new()));
        }
        Self { rows }
    }

    /// Returns the number of tracked peers in the cluster.
    pub fn peer_count(&self) -> usize {
        self.rows.len()
    }

    /// Incorporates `report`, received from the authenticated peer `sender`,
    /// monotonically.
    ///
    /// The report is rejected (returns `false`, nothing changes) unless
    /// `report.replica == sender` and `sender` is a tracked member, so a peer
    /// can only ever speak for itself. Returns `true` if any stored context grew.
    pub fn observe_from(&mut self, sender: ReplicaId, report: &StabilityReport) -> bool {
        if report.replica != sender {
            return false;
        }
        self.observe_local(sender, &report.ctx, &report.deleted)
    }

    /// Convenience helper to record the local replica's own `(ctx, deleted)`.
    pub fn observe_local(
        &mut self,
        replica: ReplicaId,
        local_ctx: &CausalContext,
        local_deleted: &CausalContext,
    ) -> bool {
        let Ok(idx) = self.rows.binary_search_by_key(&replica, |&(r, _, _)| r) else {
            return false;
        };
        let (_, ctx, deleted) = &mut self.rows[idx];
        let c_changed = ctx.join_changed(local_ctx);
        let d_changed = deleted.join_changed(local_deleted);
        c_changed || d_changed
    }

    /// Merges another tracker's peer observations into `self` for matching peers.
    ///
    /// Only merge trackers whose rows were themselves filled through
    /// [`Self::observe_from`] with authenticated senders (see the trust model).
    pub fn merge(&mut self, other: &Self) {
        let (mut idx_a, mut idx_b) = (0, 0);
        while idx_a < self.rows.len() && idx_b < other.rows.len() {
            let ra = self.rows[idx_a].0;
            let rb = other.rows[idx_b].0;
            match ra.cmp(&rb) {
                core::cmp::Ordering::Less => idx_a += 1,
                core::cmp::Ordering::Greater => idx_b += 1,
                core::cmp::Ordering::Equal => {
                    self.rows[idx_a].1.join(&other.rows[idx_b].1);
                    self.rows[idx_a].2.join(&other.rows[idx_b].2);
                    idx_a += 1;
                    idx_b += 1;
                }
            }
        }
    }

    /// Returns `true` iff `local_ctx` has absorbed every dot generated by every
    /// peer `q` up to `q`'s latest observed report (`local_ctx[q] ⊇ report_q.ctx[q]`).
    ///
    /// Also returns `false` when `local_ctx` holds a dot from any replica that
    /// is not a tracked member: such a writer's future operations could still
    /// reference tombstones, so nothing is stable.
    pub fn all_reports_absorbed(&self, local_ctx: &CausalContext) -> bool {
        if self.rows.is_empty() {
            return false;
        }
        let members_only = local_ctx.ranges().iter().all(|&(r, _, _)| {
            self.rows
                .binary_search_by_key(&r, |&(peer, _, _)| peer)
                .is_ok()
        });
        members_only
            && self
                .rows
                .iter()
                .all(|(peer, peer_ctx, _)| local_ctx.contains_replica_subset(*peer, peer_ctx))
    }

    fn fold_rows(&self, include_deleted: bool) -> CausalContext {
        let mut iter = self.rows.iter();
        let Some((_, first_ctx, first_del)) = iter.next() else {
            return CausalContext::new();
        };
        let mut acc = if include_deleted {
            first_ctx.intersect(first_del)
        } else {
            first_ctx.clone()
        };
        for (_, ctx, del) in iter {
            if acc.is_empty() {
                break;
            }
            acc = acc.intersect(ctx);
            if include_deleted {
                acc = acc.intersect(del);
            }
        }
        acc
    }

    /// Returns `ctx_stable_1`: dots whose structural insertion has been observed
    /// by every peer in the cluster (`⋂_q report_q.ctx`).
    #[must_use]
    pub fn ctx_stable_1(&self) -> CausalContext {
        self.fold_rows(false)
    }

    /// Returns `ctx_stable_2`: dots that are `ctx_stable_1` AND for which
    /// `local_ctx` has absorbed every peer's own generated dots up to its report.
    #[must_use]
    pub fn ctx_stable_2(&self, local_ctx: &CausalContext) -> CausalContext {
        if !self.all_reports_absorbed(local_ctx) {
            return CausalContext::new();
        }
        self.fold_rows(false).intersect(local_ctx)
    }

    /// Returns `del_stable_2`: dots whose insertion AND deletion have been
    /// observed by every peer (`⋂_q (report_q.ctx ∩ report_q.deleted)`) AND for
    /// which `local_ctx` has absorbed every peer's own generated dots up to its
    /// report (guaranteeing no unreceived in-flight or future op can reference
    /// those tombstones).
    #[must_use]
    pub fn del_stable_2(&self, local_ctx: &CausalContext) -> CausalContext {
        if !self.all_reports_absorbed(local_ctx) {
            return CausalContext::new();
        }
        self.fold_rows(true).intersect(local_ctx)
    }
}
