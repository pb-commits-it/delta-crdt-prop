//! Deterministic 8-peer adversarial / Byzantine & partition-heal convergence
//! proof engine across all 5 CRDTs (`AwOrSet`, `MvRegister`, `LwwMap`, `Fugue`,
//! `DocMap`).
//!
//! # Scoped Threat Model
//!
//! - **In scope (defended and proven with non-vacuous effect counters):**
//!   1. Malformed wire inputs across all 14 `DCRD` v1 wire tags (`0x01..=0x0E`).
//!   2. Forged stability reports (`report.replica != sender`) targeting honest
//!      trackers (rejected with byte-identical honest tracker rows).
//!   3. Self-lying stability reports from a member triggering premature GC that
//!      actually strands child nodes (repaired via `FugueDigest.orphans` and
//!      `SyncSession` anti-entropy).
//!   4. Post-join `Fugue` `right_origin` cycles formed from individually valid
//!      deltas (excluded cleanly by Kahn combined-DAG with zero panics).
//!   5. Spoofed `SyncFrame` packets (wrong target tag, forged `InSync` root,
//!      unexpected `Probe`) injected into `SyncSession` state machines
//!      (out-of-bucket slice validation is covered by `delta-crdt` integration tests).
//!   6. Crash-restart cycles facing bit-flipped `Snapshot`s, tail-truncated
//!      `DeltaLog`s checked against out-of-band anchors, corrupted frame
//!      lengths in tolerant mode, and genuine torn-tail log recovery.
//! - **Explicitly out of scope for anti-entropy convergence:**
//!   Author payload self-equivocation (one replica authoring two conflicting
//!   payloads under the same `(replica, seq)` dot and sending them to different
//!   honest peers). Digest- and Merkle-based anti-entropy cannot detect payload
//!   self-equivocation; [`verify_equivocation_semilattice_safety`] separately
//!   verifies that conflicting same-dot merges still satisfy all semilattice
//!   algebraic laws without panicking.

use std::collections::BTreeMap;

use delta_crdt::{
    AwOrSet, CausalContext, CausalDigest, DELTA_LOG_HEADER_LEN, DeltaCrdt, DeltaLog, DocDigest,
    DocMap, DocStabilityReport, DocStabilityTracker, Dot, Fugue, FugueDigest, JoinSemilattice,
    LwwMap, MvRegister, Snapshot, StabilityReport, StabilityTracker, StorageLimits, SyncConfig,
    SyncFrame, SyncSession, WIRE_MAGIC, WIRE_VERSION, WireDecode, WireEncode, WireTag, WireWriter,
    sync_bidirectional,
};

use crate::chaos::CrdtChaosSummary;
use crate::fuzz::WIRE_TAG_COUNT;
use crate::rng::SimRng;
use crate::sha256::sha256_hex;

/// Configuration for [`run_byzantine_proof`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByzantineConfig {
    /// Total peers in the cluster (`honest + byzantine`; minimum 4).
    pub peers: usize,
    /// Number of Byzantine peers (`1..peers - 2`).
    pub byzantine_peers: usize,
    /// Total simulation operations executed across honest peers.
    pub total_ops: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Packet drop probability (`0..=100`).
    pub drop_pct: u8,
    /// Packet duplication probability (`0..=100`).
    pub dup_pct: u8,
    /// Maximum packet delivery delay in ticks.
    pub max_delay_ticks: u64,
    /// Partition toggle cadence in ops.
    pub partition_period: usize,
    /// Anti-entropy & GC cadence in ops.
    pub sync_period: usize,
}

impl Default for ByzantineConfig {
    fn default() -> Self {
        Self {
            peers: 8,
            byzantine_peers: 2,
            total_ops: 200_000,
            seed: 0x2026_1230_0020,
            drop_pct: 20,
            dup_pct: 15,
            max_delay_ticks: 12,
            partition_period: 1_000,
            sync_period: 800,
        }
    }
}

/// Complete deterministic audit report returned by [`run_byzantine_proof`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByzantineReport {
    /// Effective configuration used for the run.
    pub config: ByzantineConfig,
    /// Number of honest peers verified for full-state convergence.
    pub honest_peers: usize,
    /// `AW-ORSet` honest-cluster summary (full-state SHA-256).
    pub aworset: CrdtChaosSummary,
    /// `MV-Register` honest-cluster summary (full-state SHA-256).
    pub mvreg: CrdtChaosSummary,
    /// `LWW-Map` honest-cluster summary (full-state SHA-256).
    pub lwwmap: CrdtChaosSummary,
    /// `Fugue` honest-cluster summary (full-state SHA-256).
    pub fugue: CrdtChaosSummary,
    /// `DocMap` honest-cluster summary (full-state SHA-256).
    pub docmap: CrdtChaosSummary,
    /// `true` iff all honest peers hold byte-identical canonical `encode_to_vec()`
    /// and `PartialEq` full states across all 5 CRDTs.
    pub honest_all_converged: bool,
    /// Total malformed wire payloads rejected fail-closed across all 14 tags.
    pub malformed_deltas_rejected: u64,
    /// Per-tag malformed wire rejection counts (`0..14` for `0x01..=0x0E`).
    pub malformed_tags_rejected: [u64; WIRE_TAG_COUNT],
    /// Forged stability reports (`report.replica != sender`) rejected.
    pub forged_reports_rejected: u64,
    /// Count of forged-report checks where the honest tracker remained
    /// byte/struct-identical before and after rejection.
    pub forged_report_honest_row_unchanged: u64,
    /// Count of nodes genuinely stranded by lying-member premature GC.
    pub premature_gc_stranded_nodes: u64,
    /// Count of stranded nodes repaired via `SyncSession` anti-entropy.
    pub stranded_nodes_repaired: u64,
    /// Remaining stranded nodes across honest peers after final heal (must be `0`).
    pub remaining_stranded_nodes: usize,
    /// Post-join `Fugue` `right_origin` cycle-forming delta pairs actually joined.
    pub cycle_deltas_joined: u64,
    /// Spoofed / invalid `SyncFrame` packets rejected by `SyncSession`.
    pub spoofed_sync_frames_rejected: u64,
    /// Crash-restart cycles verifying fail-closed rejection of tampered storage.
    pub crash_restarts_with_tampered_storage: u64,
    /// Crash-restart cycles recovering valid records from torn-tail `DeltaLog`s.
    pub torn_tail_recoveries: u64,
    /// Post-drain `Fugue` tombstones (must be `0`).
    pub fugue_drain_tombstones: usize,
    /// Post-drain `Fugue` retained nodes (must be `0`).
    pub fugue_drain_nodes: usize,
    /// Post-drain `DocMap` tombstones (must be `0`).
    pub doc_drain_tombstones: usize,
    /// Post-drain `DocMap` retained text nodes (must be `0`).
    pub doc_drain_text_nodes: usize,
}

impl ByzantineReport {
    /// Returns `true` iff full-state honest convergence, post-drain GC bounds,
    /// and every single non-vacuous adversarial effect counter pass.
    pub fn all_guards_passed(&self) -> bool {
        let all_14_tags_rejected = self.malformed_tags_rejected.iter().all(|&c| c > 0);
        self.honest_all_converged
            && self.malformed_deltas_rejected > 0
            && all_14_tags_rejected
            && self.forged_reports_rejected > 0
            && self.forged_report_honest_row_unchanged == self.forged_reports_rejected
            && self.premature_gc_stranded_nodes > 0
            && self.stranded_nodes_repaired == self.premature_gc_stranded_nodes
            && self.remaining_stranded_nodes == 0
            && self.cycle_deltas_joined > 0
            && self.spoofed_sync_frames_rejected > 0
            && self.crash_restarts_with_tampered_storage > 0
            && self.torn_tail_recoveries > 0
            && self.aworset.final_tombstones == 0
            && self.mvreg.final_tombstones == 0
            && self.lwwmap.final_tombstones == 0
            && self.fugue_drain_tombstones == 0
            && self.fugue_drain_nodes == 0
            && self.doc_drain_tombstones == 0
            && self.doc_drain_text_nodes == 0
    }
}

#[derive(Clone)]
struct HonestPeer {
    id: u64,
    aw: AwOrSet<String>,
    mv: MvRegister<String>,
    lww: LwwMap<String, String>,
    fugue: Fugue<char>,
    cycle_fugue: Fugue<char>,
    doc: DocMap,
    tracker: StabilityTracker,
    doc_tracker: DocStabilityTracker,
}

impl HonestPeer {
    fn new(id: u64, all_peers: &[u64]) -> Self {
        Self {
            id,
            aw: AwOrSet::new(),
            mv: MvRegister::new(),
            lww: LwwMap::new(),
            fugue: Fugue::new(),
            cycle_fugue: Fugue::new(),
            doc: DocMap::new(),
            tracker: StabilityTracker::new(all_peers.iter().copied()),
            doc_tracker: DocStabilityTracker::new(all_peers.iter().copied()),
        }
    }
}

#[derive(Clone, Copy)]
enum PacketKind {
    Aw,
    Mv,
    Lww,
    Fugue,
    Doc,
}

struct InFlight {
    dst: usize,
    kind: PacketKind,
    wire: Vec<u8>,
}

fn can_deliver(partitioned: bool, src: usize, dst: usize, split: usize) -> bool {
    !partitioned || ((src < split) == (dst < split))
}

#[allow(clippy::too_many_arguments)]
fn schedule_broadcast(
    rng: &mut SimRng,
    queue: &mut BTreeMap<u64, Vec<InFlight>>,
    tick: u64,
    src: usize,
    honest_count: usize,
    partitioned: bool,
    cfg: &ByzantineConfig,
    kind: PacketKind,
    wire: &[u8],
) {
    let split = honest_count / 2;
    let kind_id = match kind {
        PacketKind::Aw => 0u8,
        PacketKind::Mv => 1u8,
        PacketKind::Lww => 2u8,
        PacketKind::Fugue => 3u8,
        PacketKind::Doc => 4u8,
    };
    for dst in 0..honest_count {
        if dst == src || !can_deliver(partitioned, src, dst, split) {
            continue;
        }
        if rng.chance_pct(cfg.drop_pct) {
            continue;
        }
        let copies = if rng.chance_pct(cfg.dup_pct) { 2 } else { 1 };
        for _ in 0..copies {
            let delay = 1 + rng.range_u64(cfg.max_delay_ticks.max(1));
            let k = match kind_id {
                0 => PacketKind::Aw,
                1 => PacketKind::Mv,
                2 => PacketKind::Lww,
                3 => PacketKind::Fugue,
                _ => PacketKind::Doc,
            };
            queue.entry(tick + delay).or_default().push(InFlight {
                dst,
                kind: k,
                wire: wire.to_vec(),
            });
        }
    }
}

fn deliver_packet(peer: &mut HonestPeer, pkt: &InFlight) {
    match pkt.kind {
        PacketKind::Aw => {
            let d = AwOrSet::<String>::decode_from_slice(&pkt.wire).expect("honest aw wire");
            peer.aw.join(&d);
        }
        PacketKind::Mv => {
            let d = MvRegister::<String>::decode_from_slice(&pkt.wire).expect("honest mv wire");
            peer.mv.join(&d);
        }
        PacketKind::Lww => {
            let d =
                LwwMap::<String, String>::decode_from_slice(&pkt.wire).expect("honest lww wire");
            peer.lww.join(&d);
        }
        PacketKind::Fugue => {
            let d = Fugue::<char>::decode_from_slice(&pkt.wire).expect("honest fugue wire");
            peer.fugue.join(&d);
        }
        PacketKind::Doc => {
            let d = DocMap::decode_from_slice(&pkt.wire).expect("honest doc wire");
            peer.doc.join(&d);
        }
    }
}

fn inject_malformed_all_14_tags(
    rng: &mut SimRng,
    malformed_total: &mut u64,
    malformed_tags: &mut [u64; WIRE_TAG_COUNT],
) {
    let tags = [
        WireTag::CausalContext as u8,
        WireTag::AwOrSet as u8,
        WireTag::MvRegister as u8,
        WireTag::LwwMap as u8,
        WireTag::Fugue as u8,
        WireTag::CausalDigest as u8,
        WireTag::FugueDigest as u8,
        WireTag::StabilityReport as u8,
        WireTag::SyncFrame as u8,
        WireTag::DocMap as u8,
        WireTag::DocDigest as u8,
        WireTag::DocStabilityReport as u8,
        WireTag::Snapshot as u8,
        WireTag::DeltaLog as u8,
    ];
    for (idx, &tag_u8) in tags.iter().enumerate() {
        let mut bad = Vec::with_capacity(14);
        bad.extend_from_slice(&WIRE_MAGIC);
        bad.push(WIRE_VERSION);
        bad.push(tag_u8);
        if rng.chance_pct(50) {
            // Non-canonical overlong varint / invalid tag body
            bad.extend_from_slice(&[0x80, 0x00, 0xFF, 0xFF, 0xFF, 0x7F]);
        } else {
            // Truncated header or impossible collection length
            bad.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF, 0x0F]);
        }
        let rejected = match idx {
            0 => CausalContext::decode_from_slice(&bad).is_err(),
            1 => AwOrSet::<String>::decode_from_slice(&bad).is_err(),
            2 => MvRegister::<String>::decode_from_slice(&bad).is_err(),
            3 => LwwMap::<String, String>::decode_from_slice(&bad).is_err(),
            4 => Fugue::<char>::decode_from_slice(&bad).is_err(),
            5 => CausalDigest::decode_from_slice(&bad).is_err(),
            6 => FugueDigest::decode_from_slice(&bad).is_err(),
            7 => StabilityReport::decode_from_slice(&bad).is_err(),
            8 => SyncFrame::decode_from_slice(&bad).is_err(),
            9 => DocMap::decode_from_slice(&bad).is_err(),
            10 => DocDigest::decode_from_slice(&bad).is_err(),
            11 => DocStabilityReport::decode_from_slice(&bad).is_err(),
            12 => Snapshot::decode_from_slice(&bad).is_err(),
            _ => DeltaLog::decode_from_slice(&bad).is_err(),
        };
        assert!(
            rejected,
            "malformed payload for tag index {idx} must fail closed"
        );
        *malformed_total += 1;
        malformed_tags[idx] += 1;
    }
}

fn inject_forged_stability_reports(
    peers: &mut [HonestPeer],
    byz_ids: &[u64],
    forged_rejected: &mut u64,
    honest_row_unchanged: &mut u64,
) {
    let victim_id = peers[0].id;
    let sender = byz_ids[0];

    // 1. Forged Fugue StabilityReport claiming victim_id, sent by Byzantine sender.
    let mut fake_ctx = CausalContext::new();
    let _ = fake_ctx.next_dot(victim_id);
    let forged_fugue = StabilityReport {
        replica: victim_id,
        ctx: fake_ctx.clone(),
        deleted: fake_ctx,
    };
    let wire_f = forged_fugue.encode_to_vec().expect("forged f enc");
    let dec_f = StabilityReport::decode_from_slice(&wire_f).expect("forged f dec");
    let before_tracker = peers[1].tracker.clone();
    let accepted = peers[1].tracker.observe_from(sender, &dec_f);
    assert!(!accepted, "forged Fugue StabilityReport must be rejected");
    *forged_rejected += 1;
    if peers[1].tracker == before_tracker {
        *honest_row_unchanged += 1;
    }

    // 2. Forged DocStabilityReport claiming victim_id + absent junk path anti-starvation.
    let forged_doc = peers[0].doc.stability_report(victim_id);
    let wire_d = forged_doc.encode_to_vec().expect("forged d enc");
    let dec_d = DocStabilityReport::decode_from_slice(&wire_d).expect("forged d dec");
    let before_doc_tracker = peers[1].doc_tracker.clone();
    let doc_accepted = peers[1]
        .doc_tracker
        .observe_from(sender, &dec_d, &peers[1].doc);
    assert!(!doc_accepted, "forged DocStabilityReport must be rejected");
    *forged_rejected += 1;
    if peers[1].doc_tracker == before_doc_tracker {
        *honest_row_unchanged += 1;
    }

    // Absent junk path from genuine Byzantine sender is also ignored cleanly.
    let mut junk_doc = DocMap::new();
    let _ = junk_doc.text_insert(sender, &["never-present-junk"], 0, 'x');
    let junk_rep = junk_doc.stability_report(sender);
    let before_junk = peers[1].doc_tracker.clone();
    assert!(
        !peers[1]
            .doc_tracker
            .observe_from(sender, &junk_rep, &peers[1].doc)
    );
    assert_eq!(peers[1].doc_tracker, before_junk);
}

/// Constructs two individually valid `Fugue<char>` deltas whose join forms a
/// mutual `right_origin` cycle between `(rep_a, seq)` and `(rep_b, seq)`.
fn encode_cycle_pair(rep_a: u64, rep_b: u64, seq: u64) -> (Vec<u8>, Vec<u8>) {
    let make_one = |self_r: u64, peer_r: u64, ch: char| -> Vec<u8> {
        let mut w = WireWriter::begin(WireTag::Fugue).expect("begin");
        // ctx: [(self_r, [(seq, seq)])]
        let mut ctx = CausalContext::new();
        ctx.insert_dot(Dot::new(self_r, seq).expect("dot"));
        ctx.encode_body(&mut w).expect("ctx");
        CausalContext::new().encode_body(&mut w).expect("del");
        CausalContext::new().encode_body(&mut w).expect("pruned");
        CausalContext::new().encode_body(&mut w).expect("cleared");
        // 1 node: (dot=(self_r, seq), parent=None, Right(1), ro=Some((peer_r, seq)), val=Some(ch))
        w.write_usize(1).expect("n");
        w.write_u64(self_r).expect("r");
        w.write_u64(seq).expect("s");
        w.write_u8(0).expect("no parent");
        w.write_u8(1).expect("right");
        w.write_u8(1).expect("has ro");
        w.write_u64(peer_r).expect("ro r");
        w.write_u64(seq).expect("ro s");
        w.write_u8(1).expect("has val");
        w.write_u64(u64::from(ch as u32)).expect("ch");
        w.into_bytes()
    };
    (make_one(rep_a, rep_b, 'X'), make_one(rep_b, rep_a, 'Y'))
}

fn inject_cycle_deltas(
    peers: &mut [HonestPeer],
    byz_ids: &[u64],
    cycle_seq: &mut u64,
    cycle_deltas_joined: &mut u64,
) {
    let rep_a = byz_ids[0];
    let rep_b = if byz_ids.len() > 1 {
        byz_ids[1]
    } else {
        rep_a + 100
    };
    let seq = *cycle_seq;
    *cycle_seq += 1;
    let (wa, wb) = encode_cycle_pair(rep_a, rep_b, seq);
    let da = Fugue::<char>::decode_from_slice(&wa).expect("cycle delta a valid");
    let db = Fugue::<char>::decode_from_slice(&wb).expect("cycle delta b valid");

    // Seed with an honest character alongside the mutual right_origin cycle and
    // join in opposite orders across honest peers; all honest peers must exclude
    // the cycle cleanly via Kahn combined-DAG and converge byte-identically.
    let honest_delta = peers[0]
        .cycle_fugue
        .insert(peers[0].id, 0, 'z')
        .expect("honest cycle anchor");
    peers[1].cycle_fugue.join(&honest_delta);
    peers[0].cycle_fugue.join(&da);
    peers[0].cycle_fugue.join(&db);
    peers[1].cycle_fugue.join(&db);
    peers[1].cycle_fugue.join(&da);
    assert_eq!(peers[0].cycle_fugue, peers[1].cycle_fugue);
    *cycle_deltas_joined += 1;
}

fn ctx_dot_count(ctx: &CausalContext) -> u64 {
    ctx.ranges()
        .iter()
        .map(|&(_, lo, hi)| hi.saturating_sub(lo).saturating_add(1))
        .sum()
}

/// Triggers a genuine premature-GC stranding via lying Byzantine member reports
/// on both `Fugue` and `DocMap` text fields, returning the count of newly
/// stranded dots verified in `orphan_context()`.
fn inject_lying_member_premature_gc(
    peers: &mut [HonestPeer],
    byz_ids: &[u64],
    byz_fugue: &mut Fugue<char>,
    byz_doc: &mut DocMap,
) -> u64 {
    let byz_writer = byz_ids[0];
    let mut stranded_total = 0u64;

    // --- 1. Fugue premature GC stranding ---
    let d_ins = peers[0]
        .fugue
        .insert(peers[0].id, 0, 'p')
        .expect("parent ins");
    for p in peers.iter_mut().skip(1) {
        p.fugue.join(&d_ins);
    }
    byz_fugue.join(&peers[0].fugue);

    // Byzantine peer privately attaches child 'c' directly after the fresh parent 'p' at index 0.
    let d_child = byz_fugue
        .insert(byz_writer, 1.min(byz_fugue.len()), 'c')
        .expect("byz child");

    // Honest peers delete 'p' and observe the deletion.
    let d_del = peers[0].fugue.delete(0).expect("parent del");
    for p in peers.iter_mut().skip(1) {
        p.fugue.join(&d_del);
    }

    // All honest peers + lying Byzantine peers send 2 rounds of stability reports to peer 0.
    let lie_ctx = peers[0].fugue.context().clone();
    let lie_del = peers[0].fugue.deleted_context().clone();
    for _round in 0..2 {
        let honest_reps: Vec<(u64, StabilityReport)> = peers
            .iter()
            .map(|p| (p.id, p.fugue.stability_report(p.id)))
            .collect();
        for (sender, rep) in &honest_reps {
            let _ = peers[0].tracker.observe_from(*sender, rep);
        }
        for &bid in byz_ids {
            let lying = StabilityReport {
                replica: bid,
                ctx: lie_ctx.clone(),
                deleted: lie_del.clone(),
            };
            let _ = peers[0].tracker.observe_from(bid, &lying);
        }
    }

    // Peer 0 legitimately prunes 'p'; peer 1 still retains 'p' in its node map!
    let _gc_p0 = peers[0].fugue.compact_tombstones(&peers[0].tracker);
    let before_orph = peers[0].fugue.orphan_context();
    peers[0].fugue.join(&d_child);
    let after_orph = peers[0].fugue.orphan_context();
    let newly_stranded = ctx_dot_count(&after_orph.difference(&before_orph));
    stranded_total += newly_stranded;
    // Peer 1 receives d_child BEFORE peer 0's prune, so peer 1 has the parent to repair peer 0!
    peers[1].fugue.join(&d_child);

    // --- 2. DocMap text premature GC stranding ---
    let path = &["gc", "text"];
    let d_doc_ins = peers[0]
        .doc
        .text_insert(peers[0].id, path, 0, 'q')
        .expect("doc parent ins");
    for p in peers.iter_mut().skip(1) {
        p.doc.join(&d_doc_ins);
    }
    byz_doc.join(&peers[0].doc);

    let byz_len = byz_doc.text_string(path).map_or(0, |s| s.chars().count());
    let d_doc_child = byz_doc
        .text_insert(byz_writer, path, 1.min(byz_len), 'r')
        .expect("doc byz child");

    let d_doc_del = peers[0].doc.text_delete(path, 0).expect("doc parent del");
    for p in peers.iter_mut().skip(1) {
        p.doc.join(&d_doc_del);
    }

    let base_rep = peers[0].doc.stability_report(peers[0].id);
    for _round in 0..2 {
        let honest_dreps: Vec<(u64, DocStabilityReport)> = peers
            .iter()
            .map(|p| (p.id, p.doc.stability_report(p.id)))
            .collect();
        for (sender, rep) in &honest_dreps {
            let _ = peers[0]
                .doc_tracker
                .observe_from(*sender, rep, &peers[0].doc);
        }
        for &bid in byz_ids {
            let lying = DocStabilityReport {
                replica: bid,
                fields: base_rep.fields.clone(),
            };
            let _ = peers[0]
                .doc_tracker
                .observe_from(bid, &lying, &peers[0].doc);
        }
    }
    let _gc_doc0 = peers[0].doc.compact_tombstones(&peers[0].doc_tracker);
    let before_doc_orph: u64 = peers[0]
        .doc
        .digest()
        .texts
        .iter()
        .map(|(_, fd)| ctx_dot_count(&fd.orphans))
        .sum();
    peers[0].doc.join(&d_doc_child);
    let after_doc_orph: u64 = peers[0]
        .doc
        .digest()
        .texts
        .iter()
        .map(|(_, fd)| ctx_dot_count(&fd.orphans))
        .sum();
    stranded_total += after_doc_orph.saturating_sub(before_doc_orph);
    peers[1].doc.join(&d_doc_child);

    stranded_total
}

fn inject_spoofed_sync_frames(peer: &mut HonestPeer, spoofed_rejected: &mut u64) {
    let cfg = SyncConfig {
        depth: 4,
        max_chunk_bytes: 4096,
        ..SyncConfig::default()
    };
    let mut init = SyncSession::<DocMap>::new_initiator(cfg).expect("init");
    let _hello = init.start(&peer.doc).expect("hello");

    // 1. Wrong target tag frame
    let wrong_tag = SyncFrame::InSync {
        target: WireTag::AwOrSet,
        root_hash: [0x11; 32],
    };
    assert!(init.step_initiator(&peer.doc, &wrong_tag).is_err());
    *spoofed_rejected += 1;

    // 2. Forged InSync root hash
    let bad_root = SyncFrame::InSync {
        target: WireTag::DocMap,
        root_hash: [0xEE; 32],
    };
    assert!(init.step_initiator(&peer.doc, &bad_root).is_err());
    *spoofed_rejected += 1;

    // 3. Spoofed Probe at wrong level into Responder
    let mut resp = SyncSession::<DocMap>::new_responder(cfg).expect("resp");
    let spoof_probe = SyncFrame::Probe {
        target: WireTag::DocMap,
        level: 4,
        entries: vec![(0, [0xAA; 32])],
        max_chunk_bytes: None,
    };
    assert!(resp.step(&mut peer.doc, &spoof_probe).is_err());
    *spoofed_rejected += 1;
}

fn run_crash_restart_with_storage_faults(
    peer: &mut HonestPeer,
    epoch: u64,
    tampered_count: &mut u64,
    torn_count: &mut u64,
) {
    let limits = StorageLimits::default();
    let snap = Snapshot::capture(epoch, &peer.doc).expect("snap");
    let snap_wire = snap.encode_to_vec().expect("snap enc");

    // 1. Bit-flipped snapshot header (epoch byte) must fail closed.
    let mut bad_snap = snap_wire.clone();
    bad_snap[7] ^= 0x01;
    assert!(Snapshot::decode_with_limits(&bad_snap, &limits).is_err());
    *tampered_count += 1;

    // 2. Build a 2-record DeltaLog anchored to snap.
    let mut log = DeltaLog::from_snapshot(&snap);
    let d1 = peer
        .doc
        .put_lww(peer.id, &["crash", "r1"], b"committed-1".to_vec(), epoch)
        .expect("d1");
    let d2 = peer
        .doc
        .put_lww(
            peer.id,
            &["crash", "r2"],
            b"committed-2".to_vec(),
            epoch + 1,
        )
        .expect("d2");
    let _ = log.append_delta(&d1, &limits).expect("append 1");
    let after_f1_len = log.encode_to_vec().expect("log1 enc").len();
    let expected_head = {
        let _ = log.append_delta(&d2, &limits).expect("append 2");
        log.head()
    };
    let log_wire = log.encode_to_vec().expect("log enc");

    // 3. Tail-truncated log passes without anchor, FAILS with out-of-band anchor!
    let trunc_boundary = &log_wire[..after_f1_len];
    let trunc_dec = DeltaLog::decode_with_limits(trunc_boundary, &limits).expect("trunc valid");
    assert!(trunc_dec.verify_against(expected_head).is_err());
    *tampered_count += 1;

    // 4. Corrupted delta_len bit flip in frame 1 FAILS EVEN IN TOLERANT MODE!
    let mut bad_len = log_wire.clone();
    bad_len[DELTA_LOG_HEADER_LEN + 9] ^= 0x04;
    assert!(DeltaLog::decode_prefix_tolerant(&bad_len, &limits).is_err());
    *tampered_count += 1;

    // 5. Genuine torn tail mid-frame 2 recovers frame 1 cleanly in tolerant mode.
    let torn = &log_wire[..log_wire.len() - 7];
    let recovery = DeltaLog::decode_prefix_tolerant(torn, &limits).expect("torn recover");
    assert_eq!(recovery.log.len(), 1);
    assert!(recovery.discarded_tail_bytes > 0);
    let mut restarted: DocMap = Snapshot::decode_with_limits(&snap_wire, &limits)
        .expect("good snap")
        .restore()
        .expect("restore");
    recovery.log.replay_into(&mut restarted).expect("replay");
    // Join back with full state (peer catches up via SyncSession on next round).
    peer.doc.join(&restarted);
    *torn_count += 1;
}

fn sync_all_honest_full_mesh(peers: &mut [HonestPeer], cfg: &SyncConfig) {
    if peers.len() < 2 {
        return;
    }
    // Star/ring bidirectional SyncSession brings every honest peer to the exact
    // join of all honest peers in O(peers) sessions!
    for pass in 0..2 {
        let range: Vec<usize> = if pass == 0 {
            (1..peers.len()).collect()
        } else {
            (1..peers.len()).rev().collect()
        };
        for idx in range {
            let (left, right) = peers.split_at_mut(idx);
            let hub = &mut left[0];
            let p = &mut right[0];
            let _ = sync_bidirectional(&mut hub.aw, &mut p.aw, cfg).expect("aw sync");
            let _ = sync_bidirectional(&mut hub.mv, &mut p.mv, cfg).expect("mv sync");
            let _ = sync_bidirectional(&mut hub.lww, &mut p.lww, cfg).expect("lww sync");
            let _ = sync_bidirectional(&mut hub.fugue, &mut p.fugue, cfg).expect("fugue sync");
            let _ = sync_bidirectional(&mut hub.cycle_fugue, &mut p.cycle_fugue, cfg)
                .expect("cycle fugue sync");
            let _ = sync_bidirectional(&mut hub.doc, &mut p.doc, cfg).expect("doc sync");
        }
    }
}

fn run_two_round_gc(peers: &mut [HonestPeer], byz_ids: &[u64]) {
    let lie_fugue_ctx = peers[0].fugue.context().clone();
    let lie_fugue_del = peers[0].fugue.deleted_context().clone();
    let base_doc_rep = peers[0].doc.stability_report(peers[0].id);

    for _round in 0..2 {
        let f_reps: Vec<(u64, StabilityReport)> = peers
            .iter()
            .map(|p| (p.id, p.fugue.stability_report(p.id)))
            .collect();
        let d_reps: Vec<(u64, DocStabilityReport)> = peers
            .iter()
            .map(|p| (p.id, p.doc.stability_report(p.id)))
            .collect();

        for p in peers.iter_mut() {
            for (s, rep) in &f_reps {
                let _ = p.tracker.observe_from(*s, rep);
            }
            for (s, rep) in &d_reps {
                let _ = p.doc_tracker.observe_from(*s, rep, &p.doc);
            }
            for &bid in byz_ids {
                let _ = p.tracker.observe_from(
                    bid,
                    &StabilityReport {
                        replica: bid,
                        ctx: lie_fugue_ctx.clone(),
                        deleted: lie_fugue_del.clone(),
                    },
                );
                let _ = p.doc_tracker.observe_from(
                    bid,
                    &DocStabilityReport {
                        replica: bid,
                        fields: base_doc_rep.fields.clone(),
                    },
                    &p.doc,
                );
            }
        }
    }

    let mut f_gc = Vec::with_capacity(peers.len());
    let mut d_gc = Vec::with_capacity(peers.len());
    for p in peers.iter_mut() {
        f_gc.push(p.fugue.compact_tombstones(&p.tracker));
        d_gc.push(p.doc.compact_tombstones(&p.doc_tracker));
    }
    for p in peers.iter_mut() {
        for d in &f_gc {
            p.fugue.join(d);
        }
        for d in &d_gc {
            p.doc.join(d);
        }
    }
}

fn summarize_full_state<T: WireEncode + PartialEq>(
    states: &[&T],
    ops: usize,
    live_len: usize,
    peak_tombstones: usize,
    final_tombstones: usize,
    max_intervals: usize,
) -> CrdtChaosSummary {
    let ref_wire = states[0].encode_to_vec().expect("encode ref");
    let converged = states.iter().skip(1).all(|s| {
        let w = s.encode_to_vec().expect("encode peer");
        w == ref_wire && **s == *states[0]
    });
    CrdtChaosSummary {
        ops,
        final_live_len: live_len,
        peak_tombstones,
        final_tombstones,
        max_context_intervals: max_intervals,
        final_wire_bytes: ref_wire.len(),
        converged,
        sha256: sha256_hex(&ref_wire),
    }
}

/// Runs the deterministic 8-peer adversarial / Byzantine & partition-heal proof.
#[allow(clippy::too_many_lines)]
pub fn run_byzantine_proof(cfg: &ByzantineConfig) -> ByzantineReport {
    assert!(cfg.peers >= 4, "peers must be >= 4");
    assert!(
        cfg.byzantine_peers >= 1 && cfg.byzantine_peers.saturating_add(2) <= cfg.peers,
        "byzantine_peers must be in 1..=peers-2"
    );

    let honest_count = cfg.peers - cfg.byzantine_peers;
    let all_ids: Vec<u64> = (1..=cfg.peers as u64).collect();
    let byz_ids: Vec<u64> = ((honest_count as u64 + 1)..=(cfg.peers as u64)).collect();

    let mut peers: Vec<HonestPeer> = (0..honest_count)
        .map(|i| HonestPeer::new((i as u64) + 1, &all_ids))
        .collect();
    let mut byz_fugue = Fugue::<char>::new();
    let mut byz_doc = DocMap::new();

    let mut rng = SimRng::new(cfg.seed);
    let mut queue: BTreeMap<u64, Vec<InFlight>> = BTreeMap::new();
    let mut partitioned = false;
    let sync_cfg = SyncConfig {
        depth: 4,
        max_chunk_bytes: 32 * 1024,
        ..SyncConfig::default()
    };

    let mut aw_ops = 0usize;
    let mut mv_ops = 0usize;
    let mut lww_ops = 0usize;
    let mut fugue_ops = 0usize;
    let mut doc_ops = 0usize;

    let mut peak_fugue_tomb = 0usize;
    let mut peak_doc_tomb = 0usize;
    let mut malformed_deltas_rejected = 0u64;
    let mut malformed_tags_rejected = [0u64; WIRE_TAG_COUNT];
    let mut forged_reports_rejected = 0u64;
    let mut forged_report_honest_row_unchanged = 0u64;
    let mut premature_gc_stranded_nodes = 0u64;
    let mut cycle_deltas_joined = 0u64;
    let mut spoofed_sync_frames_rejected = 0u64;
    let mut crash_restarts_with_tampered_storage = 0u64;
    let mut torn_tail_recoveries = 0u64;
    let mut cycle_seq = 900_000u64;
    let mut crash_epoch = 1u64;

    let doc_paths: [&[&str]; 3] = [&["meta", "k"], &["tags"], &["notes", "main"]];
    let fault_period = (cfg.total_ops / 8).clamp(500, 4_000);

    for step in 0..cfg.total_ops {
        let tick = step as u64;
        if let Some(due) = queue.remove(&tick) {
            for pkt in &due {
                deliver_packet(&mut peers[pkt.dst], pkt);
            }
        }

        if cfg.partition_period > 0 && step > 0 && step % cfg.partition_period == 0 {
            partitioned = !partitioned;
        }

        let src = rng.range_usize(honest_count);
        let rep = peers[src].id;

        match rng.range_u64(5) {
            0 => {
                aw_ops += 1;
                let key = format!("k{}", rng.range_u64(24));
                let delta = if rng.chance_pct(55) {
                    peers[src].aw.insert(rep, key).expect("aw ins")
                } else {
                    peers[src].aw.remove(&key)
                };
                if !delta.is_bottom() {
                    let wire = delta.encode_to_vec().expect("aw enc");
                    schedule_broadcast(
                        &mut rng,
                        &mut queue,
                        tick,
                        src,
                        honest_count,
                        partitioned,
                        cfg,
                        PacketKind::Aw,
                        &wire,
                    );
                }
            }
            1 => {
                mv_ops += 1;
                let delta = if rng.chance_pct(85) {
                    peers[src]
                        .mv
                        .write(rep, format!("v{}", rng.range_u64(32)))
                        .expect("mv wr")
                } else {
                    peers[src].mv.clear()
                };
                if !delta.is_bottom() {
                    let wire = delta.encode_to_vec().expect("mv enc");
                    schedule_broadcast(
                        &mut rng,
                        &mut queue,
                        tick,
                        src,
                        honest_count,
                        partitioned,
                        cfg,
                        PacketKind::Mv,
                        &wire,
                    );
                }
            }
            2 => {
                lww_ops += 1;
                let key = format!("m{}", rng.range_u64(24));
                let delta = if rng.chance_pct(70) {
                    let ts = tick + rng.range_u64(10);
                    peers[src]
                        .lww
                        .put(rep, key, format!("val{}", rng.range_u64(64)), ts)
                        .expect("lww put")
                } else {
                    peers[src].lww.remove(&key)
                };
                if !delta.is_bottom() {
                    let wire = delta.encode_to_vec().expect("lww enc");
                    schedule_broadcast(
                        &mut rng,
                        &mut queue,
                        tick,
                        src,
                        honest_count,
                        partitioned,
                        cfg,
                        PacketKind::Lww,
                        &wire,
                    );
                }
            }
            3 => {
                fugue_ops += 1;
                let len = peers[src].fugue.len();
                let delta = if len == 0 || (len < 36 && rng.chance_pct(60)) {
                    let pos = rng.range_usize(len + 1);
                    peers[src]
                        .fugue
                        .insert(rep, pos, rng.ascii_lower())
                        .expect("fugue ins")
                } else {
                    let pos = rng.range_usize(len);
                    peers[src].fugue.delete(pos).expect("fugue del")
                };
                peak_fugue_tomb = peak_fugue_tomb.max(peers[src].fugue.tombstone_count());
                if !delta.is_bottom() {
                    let wire = delta.encode_to_vec().expect("fugue enc");
                    schedule_broadcast(
                        &mut rng,
                        &mut queue,
                        tick,
                        src,
                        honest_count,
                        partitioned,
                        cfg,
                        PacketKind::Fugue,
                        &wire,
                    );
                }
            }
            _ => {
                doc_ops += 1;
                let delta = match rng.range_u64(4) {
                    0 => peers[src]
                        .doc
                        .put_lww(
                            rep,
                            doc_paths[0],
                            format!("d{}", rng.range_u64(32)).into_bytes(),
                            tick,
                        )
                        .expect("doc put"),
                    1 => {
                        let elem = format!("t{}", rng.range_u64(12));
                        if rng.chance_pct(60) {
                            peers[src]
                                .doc
                                .set_insert(rep, doc_paths[1], &elem)
                                .expect("doc set ins")
                        } else {
                            peers[src]
                                .doc
                                .set_remove(doc_paths[1], &elem)
                                .expect("doc set rem")
                        }
                    }
                    2 => {
                        let cur_len = peers[src]
                            .doc
                            .text_string(doc_paths[2])
                            .map_or(0, |s| s.chars().count());
                        if cur_len == 0 || (cur_len < 24 && rng.chance_pct(60)) {
                            let pos = rng.range_usize(cur_len + 1);
                            peers[src]
                                .doc
                                .text_insert(rep, doc_paths[2], pos, rng.ascii_lower())
                                .expect("doc txt ins")
                        } else {
                            let pos = rng.range_usize(cur_len);
                            peers[src]
                                .doc
                                .text_delete(doc_paths[2], pos)
                                .expect("doc txt del")
                        }
                    }
                    _ => peers[src].doc.remove_path(doc_paths[0]).expect("doc rem"),
                };
                peak_doc_tomb = peak_doc_tomb.max(peers[src].doc.tombstone_count());
                if !delta.is_bottom() {
                    let wire = delta.encode_to_vec().expect("doc enc");
                    schedule_broadcast(
                        &mut rng,
                        &mut queue,
                        tick,
                        src,
                        honest_count,
                        partitioned,
                        cfg,
                        PacketKind::Doc,
                        &wire,
                    );
                }
            }
        }

        // Periodic anti-entropy sync & 2-round GC within active partitions
        if cfg.sync_period > 0 && step > 0 && step % cfg.sync_period == 0 {
            let split = honest_count / 2;
            let a = rng.range_usize(honest_count);
            let b = (a + 1) % honest_count;
            if a != b && can_deliver(partitioned, a, b, split) {
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                let (left, right) = peers.split_at_mut(hi);
                let _ = sync_bidirectional(&mut left[lo].doc, &mut right[0].doc, &sync_cfg)
                    .expect("periodic doc sync");
                let _ = sync_bidirectional(&mut left[lo].fugue, &mut right[0].fugue, &sync_cfg)
                    .expect("periodic fugue sync");
            }
            if !partitioned && step % (cfg.sync_period * 4) == 0 {
                sync_all_honest_full_mesh(&mut peers, &sync_cfg);
                run_two_round_gc(&mut peers, &byz_ids);
            }
        }

        // Periodic deterministic Byzantine fault injection across Fault Classes 1-6.
        if step > 0 && step % fault_period == 0 {
            inject_malformed_all_14_tags(
                &mut rng,
                &mut malformed_deltas_rejected,
                &mut malformed_tags_rejected,
            );
            inject_forged_stability_reports(
                &mut peers,
                &byz_ids,
                &mut forged_reports_rejected,
                &mut forged_report_honest_row_unchanged,
            );
            inject_cycle_deltas(
                &mut peers,
                &byz_ids,
                &mut cycle_seq,
                &mut cycle_deltas_joined,
            );
            premature_gc_stranded_nodes += inject_lying_member_premature_gc(
                &mut peers,
                &byz_ids,
                &mut byz_fugue,
                &mut byz_doc,
            );
            inject_spoofed_sync_frames(&mut peers[0], &mut spoofed_sync_frames_rejected);
            run_crash_restart_with_storage_faults(
                &mut peers[step % honest_count],
                crash_epoch,
                &mut crash_restarts_with_tampered_storage,
                &mut torn_tail_recoveries,
            );
            crash_epoch += 1;
        }
    }

    // Drain remaining in-flight honest packets and heal all partitions via SyncSession!
    for due in queue.into_values() {
        for pkt in &due {
            deliver_packet(&mut peers[pkt.dst], pkt);
        }
    }
    sync_all_honest_full_mesh(&mut peers, &sync_cfg);
    run_two_round_gc(&mut peers, &byz_ids);
    sync_all_honest_full_mesh(&mut peers, &sync_cfg);

    let remaining_stranded_nodes: usize = peers
        .iter()
        .map(|p| {
            let f_o =
                usize::try_from(ctx_dot_count(&p.fugue.orphan_context())).unwrap_or(usize::MAX);
            let d_o: usize = p
                .doc
                .digest()
                .texts
                .iter()
                .map(|(_, fd)| usize::try_from(ctx_dot_count(&fd.orphans)).unwrap_or(usize::MAX))
                .sum();
            f_o + d_o
        })
        .sum();
    let stranded_nodes_repaired = premature_gc_stranded_nodes
        .saturating_sub(u64::try_from(remaining_stranded_nodes).unwrap_or(u64::MAX));

    let aw_refs: Vec<&AwOrSet<String>> = peers.iter().map(|p| &p.aw).collect();
    let mv_refs: Vec<&MvRegister<String>> = peers.iter().map(|p| &p.mv).collect();
    let lww_refs: Vec<&LwwMap<String, String>> = peers.iter().map(|p| &p.lww).collect();
    let fugue_refs: Vec<&Fugue<char>> = peers.iter().map(|p| &p.fugue).collect();
    let doc_refs: Vec<&DocMap> = peers.iter().map(|p| &p.doc).collect();

    let aworset = summarize_full_state(
        &aw_refs,
        aw_ops,
        peers[0].aw.len(),
        0,
        peers[0].aw.tombstone_count(),
        peers
            .iter()
            .map(|p| p.aw.context().interval_count())
            .max()
            .unwrap_or(0),
    );
    let mvreg = summarize_full_state(
        &mv_refs,
        mv_ops,
        peers[0].mv.len(),
        0,
        peers[0].mv.tombstone_count(),
        peers
            .iter()
            .map(|p| p.mv.context().interval_count())
            .max()
            .unwrap_or(0),
    );
    let lwwmap = summarize_full_state(
        &lww_refs,
        lww_ops,
        peers[0].lww.len(),
        0,
        peers[0].lww.tombstone_count(),
        peers
            .iter()
            .map(|p| p.lww.context().interval_count())
            .max()
            .unwrap_or(0),
    );
    let fugue = summarize_full_state(
        &fugue_refs,
        fugue_ops,
        peers[0].fugue.len(),
        peak_fugue_tomb,
        peers[0].fugue.tombstone_count(),
        peers
            .iter()
            .map(|p| p.fugue.context().interval_count())
            .max()
            .unwrap_or(0),
    );
    let docmap = summarize_full_state(
        &doc_refs,
        doc_ops,
        peers[0].doc.len(),
        peak_doc_tomb,
        peers[0].doc.tombstone_count(),
        peers
            .iter()
            .map(|p| p.doc.digest().fields.ctx.interval_count())
            .max()
            .unwrap_or(0),
    );
    let cycle_ref_wire = peers[0].cycle_fugue.encode_to_vec().expect("cycle ref");
    let cycle_converged = peers.iter().skip(1).all(|p| {
        p.cycle_fugue.encode_to_vec().expect("cycle peer") == cycle_ref_wire
            && p.cycle_fugue == peers[0].cycle_fugue
    });
    let honest_all_converged = aworset.converged
        && mvreg.converged
        && lwwmap.converged
        && fugue.converged
        && cycle_converged
        && docmap.converged;

    // Drain Fugue and DocMap text fields completely and prove 2-round GC reclaims
    // 100% of tombstones and retained nodes to 0!
    let clear_f = peers[0].fugue.clear();
    let live_doc_paths = peers[0].doc.live_keys();
    let mut clear_docs = Vec::new();
    for path in &live_doc_paths {
        let segs: Vec<&str> = path.iter().map(String::as_str).collect();
        clear_docs.push(peers[0].doc.remove_path(&segs).expect("doc clear"));
    }
    for p in peers.iter_mut().skip(1) {
        p.fugue.join(&clear_f);
        for cd in &clear_docs {
            p.doc.join(cd);
        }
    }
    run_two_round_gc(&mut peers, &byz_ids);
    sync_all_honest_full_mesh(&mut peers, &sync_cfg);

    let fugue_drain_tombstones = peers
        .iter()
        .map(|p| p.fugue.tombstone_count())
        .max()
        .unwrap_or(0);
    let fugue_drain_nodes = peers
        .iter()
        .map(|p| p.fugue.node_count())
        .max()
        .unwrap_or(0);
    let doc_drain_tombstones = peers
        .iter()
        .map(|p| p.doc.tombstone_count())
        .max()
        .unwrap_or(0);
    let doc_drain_text_nodes = peers
        .iter()
        .map(|p| p.doc.text_node_count())
        .max()
        .unwrap_or(0);

    ByzantineReport {
        config: cfg.clone(),
        honest_peers: honest_count,
        aworset,
        mvreg,
        lwwmap,
        fugue,
        docmap,
        honest_all_converged,
        malformed_deltas_rejected,
        malformed_tags_rejected,
        forged_reports_rejected,
        forged_report_honest_row_unchanged,
        premature_gc_stranded_nodes,
        stranded_nodes_repaired,
        remaining_stranded_nodes,
        cycle_deltas_joined,
        spoofed_sync_frames_rejected,
        crash_restarts_with_tampered_storage,
        torn_tail_recoveries,
        fugue_drain_tombstones,
        fugue_drain_nodes,
        doc_drain_tombstones,
        doc_drain_text_nodes,
    }
}

/// Out-of-scope Fault Class 7 verifier: proves that even under malicious author
/// payload self-equivocation (different payloads authored for the same
/// `(replica, seq)` dot), join-semilattice commutativity, associativity, and
/// idempotence still hold across all 5 CRDTs with zero panics.
///
/// Anti-entropy digest/Merkle convergence is explicitly out of scope for
/// self-equivocation and is not claimed here.
pub fn verify_equivocation_semilattice_safety(seed: u64) {
    fn check<T: JoinSemilattice + core::fmt::Debug>(x: &[T; 3]) {
        assert_eq!(x[0].merged(&x[1]), x[1].merged(&x[0]));
        assert_eq!(
            x[0].merged(&x[1]).merged(&x[2]),
            x[0].merged(&x[1].merged(&x[2]))
        );
        assert_eq!(x[0].merged(&x[0]), x[0]);
    }

    let mut rng = SimRng::new(seed);
    for _ in 0..32 {
        let rep = 1 + rng.range_u64(4);
        let ts = rng.range_u64(20);

        let mut aw = [AwOrSet::<String>::new(), AwOrSet::new(), AwOrSet::new()];
        let mut mv = [
            MvRegister::<String>::new(),
            MvRegister::new(),
            MvRegister::new(),
        ];
        let mut lw = [
            LwwMap::<String, String>::new(),
            LwwMap::new(),
            LwwMap::new(),
        ];
        let mut fg = [Fugue::<char>::new(), Fugue::new(), Fugue::new()];
        let mut dm = [DocMap::new(), DocMap::new(), DocMap::new()];

        for idx in 0..3 {
            let tag = format!("eq-{idx}-{}", rng.range_u64(100));
            let _ = aw[idx].insert(rep, tag.clone());
            let _ = mv[idx].write(rep, tag.clone());
            let _ = lw[idx].put(rep, "k".to_string(), tag.clone(), ts);
            let _ = fg[idx].insert(rep, 0, rng.ascii_lower());
            let _ = dm[idx].put_lww(rep, &["k"], tag.into_bytes(), ts);
            let _ = dm[idx].text_insert(rep, &["t"], 0, rng.ascii_lower());
        }

        check(&aw);
        check(&mv);
        check(&lw);
        check(&fg);
        check(&dm);
    }
}
