//! Deterministic multi-peer network-chaos simulator proving 100% bit-identical
//! convergence and bounded tombstone metadata across all 4 CRDTs.

use std::collections::BTreeMap;

use delta_crdt::{
    AwOrSet, CausalDigest, DeltaBuffer, DeltaCrdt, Fugue, FugueDigest, JoinSemilattice, LwwMap,
    MvRegister, ReplicaId, StabilityReport, StabilityTracker, WireDecode, WireEncode,
};

use crate::rng::SimRng;
use crate::sha256::sha256_hex;

/// Configuration for a deterministic multi-peer network-chaos simulation run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChaosConfig {
    /// Number of peers in the cluster (minimum 2; proof default is 8).
    pub peers: usize,
    /// Total concurrent CRDT operations across all 4 CRDTs (split evenly).
    pub total_ops: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Per-link packet drop probability in percent (`0..=99`).
    pub drop_pct: u8,
    /// Per-packet duplication probability in percent (`0..=100`).
    pub dup_pct: u8,
    /// Maximum out-of-order delivery delay in simulation ticks.
    pub max_delay_ticks: u64,
    /// Number of operations between network partition topology rotations.
    pub partition_period: usize,
    /// Number of operations between decentralized anti-entropy & GC sync rounds.
    pub sync_period: usize,
}

impl Default for ChaosConfig {
    fn default() -> Self {
        Self {
            peers: 8,
            total_ops: 500_000,
            seed: 0x2026_1223_0030,
            drop_pct: 20,
            dup_pct: 15,
            max_delay_ticks: 24,
            partition_period: 2_500,
            sync_period: 1_500,
        }
    }
}

/// Convergence and metadata summary for a single CRDT family in the chaos run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrdtChaosSummary {
    /// Operations executed on this CRDT family.
    pub ops: usize,
    /// Converged live element/key/character count across all peers.
    pub final_live_len: usize,
    /// Peak tombstone count observed on any peer during the chaos phase.
    pub peak_tombstones: usize,
    /// Surviving tombstone count on all peers after heal + decentralized GC.
    pub final_tombstones: usize,
    /// Maximum `CausalContext` interval count across all peers after heal.
    pub max_context_intervals: usize,
    /// Canonical `DCRD` v1 wire size in bytes of the converged state.
    pub final_wire_bytes: usize,
    /// Lowercase hex SHA-256 of the canonical converged wire bytes.
    pub sha256: String,
    /// `true` iff all peers converged to bit-identical state and wire bytes.
    pub converged: bool,
}

/// Complete deterministic report from [`run_chaos_proof`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChaosReport {
    /// Configuration executed.
    pub config: ChaosConfig,
    /// `true` iff all 4 CRDT families achieved 100% bit-identical convergence.
    pub all_converged: bool,
    /// `AW-ORSet` summary.
    pub aworset: CrdtChaosSummary,
    /// `MV-Register` summary.
    pub mvreg: CrdtChaosSummary,
    /// `LWW-Map` summary.
    pub lwwmap: CrdtChaosSummary,
    /// `Fugue` sequence summary (before drain-to-empty phase).
    pub fugue: CrdtChaosSummary,
    /// Surviving `Fugue` tombstones across all peers after final drain-to-empty + GC.
    pub fugue_drain_tombstones: usize,
    /// Surviving `Fugue` nodes across all peers after final drain-to-empty + GC.
    pub fugue_drain_nodes: usize,
    /// Total delta wire packets enqueued into the chaos network.
    pub packets_sent: u64,
    /// Total delta wire packets decoded and applied by receivers.
    pub packets_delivered: u64,
    /// Total packets dropped due to partitions or probabilistic loss.
    pub packets_dropped: u64,
    /// Total duplicate packet deliveries injected.
    pub packets_duplicated: u64,
    /// Total packets delivered with non-zero out-of-order delay.
    pub packets_reordered: u64,
    /// Total wire bytes transmitted across all packets (chaos + anti-entropy + GC).
    pub total_wire_bytes_sent: u64,
    /// Number of partition topology epochs executed.
    pub partition_epochs: u64,
    /// Number of decentralized `delta_since` anti-entropy rounds executed.
    pub sync_rounds: u64,
    /// Number of `Fugue` `compact_tombstones` GC invocations executed.
    pub gc_compactions: u64,
}

#[derive(Clone, Copy)]
enum PacketKind {
    AwOrSet,
    MvReg,
    LwwMap,
    Fugue,
}

struct WirePacket {
    dst: usize,
    kind: PacketKind,
    bytes: Vec<u8>,
}

#[derive(Clone, Copy)]
enum PartitionMode {
    Connected,
    TwoWaySplit,
    ThreeWaySplit,
    AsymmetricRing,
}

struct ChaosNetwork {
    peers: usize,
    drop_pct: u8,
    dup_pct: u8,
    max_delay: u64,
    mode: PartitionMode,
    queue: BTreeMap<u64, Vec<WirePacket>>,
    packets_sent: u64,
    packets_delivered: u64,
    packets_dropped: u64,
    packets_duplicated: u64,
    packets_reordered: u64,
    total_wire_bytes: u64,
    partition_epochs: u64,
}

impl ChaosNetwork {
    fn new(cfg: &ChaosConfig) -> Self {
        Self {
            peers: cfg.peers,
            drop_pct: cfg.drop_pct,
            dup_pct: cfg.dup_pct,
            max_delay: cfg.max_delay_ticks,
            mode: PartitionMode::Connected,
            queue: BTreeMap::new(),
            packets_sent: 0,
            packets_delivered: 0,
            packets_dropped: 0,
            packets_duplicated: 0,
            packets_reordered: 0,
            total_wire_bytes: 0,
            partition_epochs: 0,
        }
    }

    fn rotate_partition(&mut self, epoch: u64) {
        self.partition_epochs += 1;
        self.mode = match epoch % 4 {
            0 => PartitionMode::TwoWaySplit,
            1 => PartitionMode::Connected,
            2 => PartitionMode::ThreeWaySplit,
            _ => PartitionMode::AsymmetricRing,
        };
    }

    fn heal(&mut self) {
        self.mode = PartitionMode::Connected;
    }

    fn can_reach(&self, src: usize, dst: usize) -> bool {
        if src == dst {
            return true;
        }
        match self.mode {
            PartitionMode::Connected => true,
            PartitionMode::TwoWaySplit => (src < self.peers / 2) == (dst < self.peers / 2),
            PartitionMode::ThreeWaySplit => (src % 3) == (dst % 3),
            PartitionMode::AsymmetricRing => {
                let d = (dst + self.peers - src) % self.peers;
                d == 1 || d == 2
            }
        }
    }

    fn send_packet(
        &mut self,
        tick: u64,
        src: usize,
        dst: usize,
        kind: PacketKind,
        bytes: Vec<u8>,
        rng: &mut SimRng,
    ) {
        self.packets_sent += 1;
        self.total_wire_bytes += bytes.len() as u64;
        if !self.can_reach(src, dst) || rng.chance_pct(self.drop_pct) {
            self.packets_dropped += 1;
            return;
        }
        let delay = rng.range_u64(self.max_delay.saturating_add(1));
        if delay > 0 {
            self.packets_reordered += 1;
        }
        if rng.chance_pct(self.dup_pct) {
            self.packets_duplicated += 1;
            let dup_delay = rng.range_u64(self.max_delay.saturating_add(1));
            self.queue
                .entry(tick.saturating_add(dup_delay))
                .or_default()
                .push(WirePacket {
                    dst,
                    kind,
                    bytes: bytes.clone(),
                });
        }
        self.queue
            .entry(tick.saturating_add(delay))
            .or_default()
            .push(WirePacket { dst, kind, bytes });
    }

    fn broadcast(
        &mut self,
        tick: u64,
        src: usize,
        kind: PacketKind,
        bytes: &[u8],
        fanout: usize,
        rng: &mut SimRng,
    ) {
        let targets = fanout.min(self.peers.saturating_sub(1));
        let start = rng.range_usize(self.peers);
        let mut sent = 0usize;
        for step in 0..self.peers {
            if sent >= targets {
                break;
            }
            let dst = (start + step) % self.peers;
            if dst != src {
                self.send_packet(tick, src, dst, kind, bytes.to_vec(), rng);
                sent += 1;
            }
        }
    }
}

struct PeerCluster {
    aw: Vec<AwOrSet<u64>>,
    aw_buf: Vec<DeltaBuffer<AwOrSet<u64>>>,
    mv: Vec<MvRegister<u64>>,
    mv_buf: Vec<DeltaBuffer<MvRegister<u64>>>,
    lww: Vec<LwwMap<u64, u64>>,
    lww_buf: Vec<DeltaBuffer<LwwMap<u64, u64>>>,
    fugue: Vec<Fugue<char>>,
    fugue_buf: Vec<DeltaBuffer<Fugue<char>>>,
    trackers: Vec<StabilityTracker>,
    fugue_peak_tombstones: usize,
    sync_rounds: u64,
    gc_compactions: u64,
}

impl PeerCluster {
    fn new(peers: usize) -> Self {
        let peer_ids: Vec<ReplicaId> = (1..=peers as u64).collect();
        Self {
            aw: (0..peers).map(|_| AwOrSet::new()).collect(),
            aw_buf: (0..peers)
                .map(|_| DeltaBuffer::with_max_entries(8))
                .collect(),
            mv: (0..peers).map(|_| MvRegister::new()).collect(),
            mv_buf: (0..peers)
                .map(|_| DeltaBuffer::with_max_entries(8))
                .collect(),
            lww: (0..peers).map(|_| LwwMap::new()).collect(),
            lww_buf: (0..peers)
                .map(|_| DeltaBuffer::with_max_entries(8))
                .collect(),
            fugue: (0..peers).map(|_| Fugue::new()).collect(),
            fugue_buf: (0..peers)
                .map(|_| DeltaBuffer::with_max_entries(8))
                .collect(),
            trackers: (0..peers)
                .map(|_| StabilityTracker::new(peer_ids.iter().copied()))
                .collect(),
            fugue_peak_tombstones: 0,
            sync_rounds: 0,
            gc_compactions: 0,
        }
    }

    fn deliver_ready(&mut self, net: &mut ChaosNetwork, up_to_tick: u64) {
        let ready_ticks: Vec<u64> = net.queue.range(..=up_to_tick).map(|(&t, _)| t).collect();
        for tick in ready_ticks {
            if let Some(packets) = net.queue.remove(&tick) {
                for pkt in packets {
                    self.apply_packet(&pkt);
                    net.packets_delivered += 1;
                }
            }
        }
    }

    fn drain_all_in_flight(&mut self, net: &mut ChaosNetwork) {
        while let Some((_, packets)) = net.queue.pop_first() {
            for pkt in packets {
                self.apply_packet(&pkt);
                net.packets_delivered += 1;
            }
        }
    }

    fn apply_packet(&mut self, pkt: &WirePacket) {
        match pkt.kind {
            PacketKind::AwOrSet => {
                let delta =
                    AwOrSet::<u64>::decode_from_slice(&pkt.bytes).expect("valid AwOrSet wire");
                self.aw[pkt.dst].join(&delta);
            }
            PacketKind::MvReg => {
                let delta =
                    MvRegister::<u64>::decode_from_slice(&pkt.bytes).expect("valid MvReg wire");
                self.mv[pkt.dst].join(&delta);
            }
            PacketKind::LwwMap => {
                let delta =
                    LwwMap::<u64, u64>::decode_from_slice(&pkt.bytes).expect("valid LwwMap wire");
                self.lww[pkt.dst].join(&delta);
            }
            PacketKind::Fugue => {
                let delta = Fugue::<char>::decode_from_slice(&pkt.bytes).expect("valid Fugue wire");
                self.fugue[pkt.dst].join(&delta);
            }
        }
    }

    fn step_aworset(&mut self, peer: usize, tick: u64, net: &mut ChaosNetwork, rng: &mut SimRng) {
        let rep = (peer as u64) + 1;
        let key = rng.range_u64(64);
        let delta = match rng.range_u64(100) {
            0..=55 => self.aw[peer].insert(rep, key).expect("aw insert"),
            56..=97 => self.aw[peer].remove(&key),
            _ => self.aw[peer].clear(),
        };
        if !delta.is_bottom() {
            if rng.chance_pct(30) {
                let bytes = delta.encode_to_vec().expect("encode aw");
                net.broadcast(tick, peer, PacketKind::AwOrSet, &bytes, 3, rng);
            } else {
                self.aw_buf[peer].push(delta);
                if self.aw_buf[peer].len() >= 4 {
                    if let Some(group) = self.aw_buf[peer].drain_group() {
                        let bytes = group.encode_to_vec().expect("encode aw group");
                        net.broadcast(tick, peer, PacketKind::AwOrSet, &bytes, 3, rng);
                    }
                }
            }
        }
    }

    fn step_mvreg(&mut self, peer: usize, tick: u64, net: &mut ChaosNetwork, rng: &mut SimRng) {
        let rep = (peer as u64) + 1;
        let delta = if rng.chance_pct(15) {
            self.mv[peer].clear()
        } else {
            self.mv[peer]
                .write(rep, rng.range_u64(1_000_000))
                .expect("mv write")
        };
        if !delta.is_bottom() {
            if rng.chance_pct(30) {
                let bytes = delta.encode_to_vec().expect("encode mv");
                net.broadcast(tick, peer, PacketKind::MvReg, &bytes, 3, rng);
            } else {
                self.mv_buf[peer].push(delta);
                if self.mv_buf[peer].len() >= 4 {
                    if let Some(group) = self.mv_buf[peer].drain_group() {
                        let bytes = group.encode_to_vec().expect("encode mv group");
                        net.broadcast(tick, peer, PacketKind::MvReg, &bytes, 3, rng);
                    }
                }
            }
        }
    }

    fn step_lwwmap(&mut self, peer: usize, tick: u64, net: &mut ChaosNetwork, rng: &mut SimRng) {
        let rep = (peer as u64) + 1;
        let key = rng.range_u64(64);
        let delta = match rng.range_u64(100) {
            0..=58 => {
                // Intentionally inject skewed & equal timestamps to exercise LWW tie-breaking.
                let ts = tick / 4 + rng.range_u64(5);
                self.lww[peer]
                    .put(rep, key, rng.range_u64(100_000), ts)
                    .expect("lww put")
            }
            59..=97 => self.lww[peer].remove(&key),
            _ => self.lww[peer].clear(),
        };
        if !delta.is_bottom() {
            if rng.chance_pct(30) {
                let bytes = delta.encode_to_vec().expect("encode lww");
                net.broadcast(tick, peer, PacketKind::LwwMap, &bytes, 3, rng);
            } else {
                self.lww_buf[peer].push(delta);
                if self.lww_buf[peer].len() >= 4 {
                    if let Some(group) = self.lww_buf[peer].drain_group() {
                        let bytes = group.encode_to_vec().expect("encode lww group");
                        net.broadcast(tick, peer, PacketKind::LwwMap, &bytes, 3, rng);
                    }
                }
            }
        }
    }

    fn step_fugue_ops(
        &mut self,
        peer: usize,
        remaining: usize,
        tick: u64,
        net: &mut ChaosNetwork,
        rng: &mut SimRng,
    ) -> usize {
        let rep = (peer as u64) + 1;
        let len = self.fugue[peer].len();
        let want_insert = len < 60 || (len < 160 && rng.chance_pct(52));

        let executed = if want_insert {
            let burst = (1 + rng.range_usize(4)).min(remaining);
            let backward = rng.chance_pct(35);
            let mut pos = if len == 0 {
                0
            } else if rng.chance_pct(30) {
                len
            } else {
                rng.range_usize(len + 1)
            };
            for _ in 0..burst {
                let ch = rng.ascii_lower();
                let d = self.fugue[peer].insert(rep, pos, ch).expect("fugue insert");
                if !backward {
                    pos += 1;
                }
                if rng.chance_pct(25) {
                    let bytes = d.encode_to_vec().expect("encode fugue");
                    net.broadcast(tick, peer, PacketKind::Fugue, &bytes, 2, rng);
                } else {
                    self.fugue_buf[peer].push(d);
                }
            }
            burst
        } else {
            let burst = (1 + rng.range_usize(3)).min(remaining).min(len);
            for _ in 0..burst {
                let cur_len = self.fugue[peer].len();
                let pos = if rng.chance_pct(45) {
                    0 // FIFO head delete exercises degree-1 chain collapsing
                } else {
                    rng.range_usize(cur_len)
                };
                let d = self.fugue[peer].delete(pos).expect("fugue delete");
                if rng.chance_pct(30) {
                    let bytes = d.encode_to_vec().expect("encode fugue del");
                    net.broadcast(tick, peer, PacketKind::Fugue, &bytes, 2, rng);
                } else {
                    self.fugue_buf[peer].push(d);
                }
            }
            burst
        };

        if self.fugue_buf[peer].len() >= 4 {
            if let Some(group) = self.fugue_buf[peer].drain_group() {
                let bytes = group.encode_to_vec().expect("encode fugue group");
                net.broadcast(tick, peer, PacketKind::Fugue, &bytes, 2, rng);
            }
        }
        let cur_tomb = self.fugue[peer].tombstone_count();
        if cur_tomb > self.fugue_peak_tombstones {
            self.fugue_peak_tombstones = cur_tomb;
        }
        executed
    }

    fn flush_buffers(&mut self, tick: u64, net: &mut ChaosNetwork, rng: &mut SimRng) {
        let peers = self.aw.len();
        for p in 0..peers {
            if let Some(g) = self.aw_buf[p].drain_group() {
                let b = g.encode_to_vec().expect("encode aw");
                net.broadcast(tick, p, PacketKind::AwOrSet, &b, 3, rng);
            }
            if let Some(g) = self.mv_buf[p].drain_group() {
                let b = g.encode_to_vec().expect("encode mv");
                net.broadcast(tick, p, PacketKind::MvReg, &b, 3, rng);
            }
            if let Some(g) = self.lww_buf[p].drain_group() {
                let b = g.encode_to_vec().expect("encode lww");
                net.broadcast(tick, p, PacketKind::LwwMap, &b, 3, rng);
            }
            if let Some(g) = self.fugue_buf[p].drain_group() {
                let b = g.encode_to_vec().expect("encode fugue");
                net.broadcast(tick, p, PacketKind::Fugue, &b, 2, rng);
            }
        }
    }

    fn decentralized_sync_connected(&mut self, net: &mut ChaosNetwork, full_mesh: bool) {
        self.sync_rounds += 1;
        let peers = self.aw.len();
        for src in 0..peers {
            for dst in 0..peers {
                if src == dst || (!full_mesh && !net.can_reach(src, dst)) {
                    continue;
                }
                if !full_mesh && (dst + peers - src) % peers > 2 {
                    continue;
                }
                // 1. AW-ORSet pairwise digest -> delta_since over real wire bytes
                let dig_bytes = self.aw[dst].digest().encode_to_vec().expect("aw dig");
                net.total_wire_bytes += dig_bytes.len() as u64;
                let dig = CausalDigest::decode_from_slice(&dig_bytes).expect("aw dig dec");
                let delta = self.aw[src].delta_since(&dig);
                if !delta.is_bottom() {
                    let wire = delta.encode_to_vec().expect("aw delta");
                    net.total_wire_bytes += wire.len() as u64;
                    let dec = AwOrSet::<u64>::decode_from_slice(&wire).expect("aw dec");
                    self.aw[dst].join(&dec);
                }

                // 2. MV-Register
                let dig_bytes = self.mv[dst].digest().encode_to_vec().expect("mv dig");
                net.total_wire_bytes += dig_bytes.len() as u64;
                let dig = CausalDigest::decode_from_slice(&dig_bytes).expect("mv dig dec");
                let delta = self.mv[src].delta_since(&dig);
                if !delta.is_bottom() {
                    let wire = delta.encode_to_vec().expect("mv delta");
                    net.total_wire_bytes += wire.len() as u64;
                    let dec = MvRegister::<u64>::decode_from_slice(&wire).expect("mv dec");
                    self.mv[dst].join(&dec);
                }

                // 3. LWW-Map
                let dig_bytes = self.lww[dst].digest().encode_to_vec().expect("lww dig");
                net.total_wire_bytes += dig_bytes.len() as u64;
                let dig = CausalDigest::decode_from_slice(&dig_bytes).expect("lww dig dec");
                let delta = self.lww[src].delta_since(&dig);
                if !delta.is_bottom() {
                    let wire = delta.encode_to_vec().expect("lww delta");
                    net.total_wire_bytes += wire.len() as u64;
                    let dec = LwwMap::<u64, u64>::decode_from_slice(&wire).expect("lww dec");
                    self.lww[dst].join(&dec);
                }

                // 4. Fugue
                let dig_bytes = self.fugue[dst].digest().encode_to_vec().expect("f dig");
                net.total_wire_bytes += dig_bytes.len() as u64;
                let dig = FugueDigest::decode_from_slice(&dig_bytes).expect("f dig dec");
                let delta = self.fugue[src].delta_since(&dig);
                if !delta.is_bottom() {
                    let wire = delta.encode_to_vec().expect("f delta");
                    net.total_wire_bytes += wire.len() as u64;
                    let dec = Fugue::<char>::decode_from_slice(&wire).expect("f dec");
                    self.fugue[dst].join(&dec);
                }
            }
        }
    }

    fn gossip_stability_and_gc(&mut self, net: &mut ChaosNetwork, full_mesh: bool) {
        let peers = self.fugue.len();
        let report_wires: Vec<Vec<u8>> = (0..peers)
            .map(|idx| {
                self.fugue[idx]
                    .stability_report((idx as u64) + 1)
                    .encode_to_vec()
                    .expect("encode stability report")
            })
            .collect();

        for (src, wire) in report_wires.iter().enumerate() {
            for (dst, tracker) in self.trackers.iter_mut().enumerate().take(peers) {
                if !full_mesh && !net.can_reach(src, dst) {
                    continue;
                }
                net.total_wire_bytes += wire.len() as u64;
                let report =
                    StabilityReport::decode_from_slice(wire).expect("decode stability report");
                // `src` is the authenticated sender on the simulated link.
                tracker.observe_from(src as u64 + 1, &report);
            }
        }

        for idx in 0..peers {
            let gc_delta = self.fugue[idx].compact_tombstones(&self.trackers[idx]);
            self.gc_compactions += 1;
            if !gc_delta.is_bottom() {
                let wire = gc_delta.encode_to_vec().expect("encode gc delta");
                for (dst, fugue) in self.fugue.iter_mut().enumerate().take(peers) {
                    if dst != idx && (full_mesh || net.can_reach(idx, dst)) {
                        net.total_wire_bytes += wire.len() as u64;
                        let dec = Fugue::<char>::decode_from_slice(&wire).expect("decode gc delta");
                        fugue.join(&dec);
                    }
                }
            }
        }
    }
}

fn summarize<T: WireEncode + PartialEq>(
    peers: &[T],
    ops: usize,
    live_fn: impl Fn(&T) -> usize,
    tomb_fn: impl Fn(&T) -> usize,
    iv_fn: impl Fn(&T) -> usize,
    peak_tombstones: usize,
) -> CrdtChaosSummary {
    let ref_wire = peers[0].encode_to_vec().expect("encode converged state");
    let mut converged = true;
    let mut max_iv = 0usize;
    for peer in peers {
        let iv = iv_fn(peer);
        if iv > max_iv {
            max_iv = iv;
        }
        let w = peer.encode_to_vec().expect("encode peer state");
        if w != ref_wire || peer != &peers[0] {
            converged = false;
        }
    }
    CrdtChaosSummary {
        ops,
        final_live_len: live_fn(&peers[0]),
        peak_tombstones: peak_tombstones.max(tomb_fn(&peers[0])),
        final_tombstones: tomb_fn(&peers[0]),
        max_context_intervals: max_iv,
        final_wire_bytes: ref_wire.len(),
        sha256: sha256_hex(&ref_wire),
        converged,
    }
}

fn finalize_chaos_report(
    cfg: &ChaosConfig,
    peers: usize,
    done: [usize; 4],
    cluster: &mut PeerCluster,
    net: &mut ChaosNetwork,
    tick: u64,
    rng: &mut SimRng,
) -> ChaosReport {
    net.heal();
    cluster.flush_buffers(tick + 1, net, rng);
    cluster.drain_all_in_flight(net);
    cluster.decentralized_sync_connected(net, true);
    cluster.gossip_stability_and_gc(net, true);
    cluster.decentralized_sync_connected(net, true);
    cluster.gossip_stability_and_gc(net, true);

    let aw_sum = summarize(
        &cluster.aw,
        done[0],
        AwOrSet::len,
        AwOrSet::tombstone_count,
        |s| s.context().interval_count(),
        0,
    );
    let mv_sum = summarize(
        &cluster.mv,
        done[1],
        MvRegister::len,
        MvRegister::tombstone_count,
        |r| r.context().interval_count(),
        0,
    );
    let lww_sum = summarize(
        &cluster.lww,
        done[2],
        LwwMap::len,
        LwwMap::tombstone_count,
        |m| m.context().interval_count(),
        0,
    );
    let fugue_sum = summarize(
        &cluster.fugue,
        done[3],
        Fugue::len,
        Fugue::tombstone_count,
        |f| f.context().interval_count(),
        cluster.fugue_peak_tombstones,
    );

    // Final drain-to-empty phase on Fugue proving 100% tombstone reclamation (`0` nodes).
    while !cluster.fugue[0].is_empty() {
        let d = cluster.fugue[0].delete(0).expect("drain delete");
        let wire = d.encode_to_vec().expect("encode drain");
        for peer_fugue in cluster.fugue.iter_mut().take(peers).skip(1) {
            let dec = Fugue::<char>::decode_from_slice(&wire).expect("decode drain");
            peer_fugue.join(&dec);
        }
    }
    cluster.gossip_stability_and_gc(net, true);
    cluster.gossip_stability_and_gc(net, true);

    let fugue_drain_tombstones = cluster
        .fugue
        .iter()
        .map(Fugue::tombstone_count)
        .max()
        .unwrap_or(0);
    let fugue_drain_nodes = cluster
        .fugue
        .iter()
        .map(Fugue::node_count)
        .max()
        .unwrap_or(0);

    let all_converged =
        aw_sum.converged && mv_sum.converged && lww_sum.converged && fugue_sum.converged;

    ChaosReport {
        config: ChaosConfig {
            peers,
            ..cfg.clone()
        },
        all_converged,
        aworset: aw_sum,
        mvreg: mv_sum,
        lwwmap: lww_sum,
        fugue: fugue_sum,
        fugue_drain_tombstones,
        fugue_drain_nodes,
        packets_sent: net.packets_sent,
        packets_delivered: net.packets_delivered,
        packets_dropped: net.packets_dropped,
        packets_duplicated: net.packets_duplicated,
        packets_reordered: net.packets_reordered,
        total_wire_bytes_sent: net.total_wire_bytes,
        partition_epochs: net.partition_epochs,
        sync_rounds: cluster.sync_rounds,
        gc_compactions: cluster.gc_compactions,
    }
}

/// Runs the deterministic multi-peer network-chaos proof across all 4 CRDTs.
pub fn run_chaos_proof(cfg: &ChaosConfig) -> ChaosReport {
    let peers = cfg.peers.max(2);
    let mut rng = SimRng::new(cfg.seed);
    let mut net = ChaosNetwork::new(&ChaosConfig {
        peers,
        ..cfg.clone()
    });
    let mut cluster = PeerCluster::new(peers);

    let per_crdt = cfg.total_ops / 4;
    let rem_ops = cfg.total_ops % 4;
    let target_aw = per_crdt + usize::from(rem_ops > 0);
    let target_mv = per_crdt + usize::from(rem_ops > 1);
    let target_lww = per_crdt + usize::from(rem_ops > 2);
    let target_fugue = per_crdt;

    let (mut done_aw, mut done_mv, mut done_lww, mut done_fugue) = (0usize, 0usize, 0usize, 0usize);
    let mut total_done = 0usize;
    let mut tick = 0u64;
    let mut epoch = 0u64;
    let mut next_partition = cfg.partition_period.max(1);
    let mut next_sync = cfg.sync_period.max(1);

    while total_done < cfg.total_ops {
        tick += 1;
        cluster.deliver_ready(&mut net, tick);

        // Choose among CRDT families that still have remaining budget.
        let mut choices = [0u8; 4];
        let mut n_choices = 0usize;
        if done_aw < target_aw {
            choices[n_choices] = 0;
            n_choices += 1;
        }
        if done_mv < target_mv {
            choices[n_choices] = 1;
            n_choices += 1;
        }
        if done_lww < target_lww {
            choices[n_choices] = 2;
            n_choices += 1;
        }
        if done_fugue < target_fugue {
            choices[n_choices] = 3;
            n_choices += 1;
        }
        let kind = choices[rng.range_usize(n_choices)];
        let peer = rng.range_usize(peers);

        let step_ops = match kind {
            0 => {
                cluster.step_aworset(peer, tick, &mut net, &mut rng);
                done_aw += 1;
                1
            }
            1 => {
                cluster.step_mvreg(peer, tick, &mut net, &mut rng);
                done_mv += 1;
                1
            }
            2 => {
                cluster.step_lwwmap(peer, tick, &mut net, &mut rng);
                done_lww += 1;
                1
            }
            _ => {
                let n = cluster.step_fugue_ops(
                    peer,
                    target_fugue - done_fugue,
                    tick,
                    &mut net,
                    &mut rng,
                );
                done_fugue += n;
                n
            }
        };
        total_done += step_ops;

        if total_done >= next_partition {
            epoch += 1;
            net.rotate_partition(epoch);
            next_partition += cfg.partition_period.max(1);
        }
        if total_done >= next_sync {
            cluster.flush_buffers(tick, &mut net, &mut rng);
            cluster.decentralized_sync_connected(&mut net, false);
            cluster.gossip_stability_and_gc(&mut net, false);
            next_sync += cfg.sync_period.max(1);
        }
    }

    finalize_chaos_report(
        cfg,
        peers,
        [done_aw, done_mv, done_lww, done_fugue],
        &mut cluster,
        &mut net,
        tick,
        &mut rng,
    )
}
