//! Nested composable CRDT document container (`DocMap`, `WireTag::DocMap = 0x0A`).
//!
//! Composes four nested field kinds under arbitrary UTF-8 paths up to depth
//! [`MAX_DOC_DEPTH`]:
//! - **LWW scalars** (`put_lww` / `get_lww`) — zero tombstones;
//! - **Add-Wins Observed-Remove Sets** (`set_insert` / `set_remove` / `set_elements`) — zero tombstones;
//! - **`Fugue<char>` collaborative text fields** (`text_insert` / `text_insert_slice` / `text_delete` / `text_string`) — 2-round causal tombstone compaction via [`DocStabilityTracker`];
//! - **Recursive sub-maps** formed by nested paths, supporting observed-remove subtree deletion (`remove_path`).
//!
//! # Dot Namespaces & Algebraic Structure
//!
//! `DocMap` is a product join-semilattice `(fields, texts)`:
//! - `fields: LwwMap<Vec<u8>, Vec<u8>>` shares a single root [`CausalContext`]
//!   across all LWW scalars and Set elements at every path (global live-dot
//!   uniqueness is enforced within `fields`).
//! - `texts` holds one independent `Fugue<char>` dot namespace per text path,
//!   so the same `(replica, seq)` dot may legitimately appear in `fields` and
//!   in distinct `texts` entries.
//!
//! # Sequential Overwrite vs. Concurrent Conflict
//!
//! Local mutations at `path` causally retire locally observed entries of other
//! kinds at `path`, any descendant subtree under `path`, and any non-map entry
//! directly at a strict ancestor prefix of `path`. Concurrent cross-kind writes
//! merge componentwise and are observable via [`DocMap::active_kinds`] and
//! [`DocMap::has_type_conflict`], guaranteeing unconditional semilattice
//! associativity.
//!
//! # Delta Size Bounds
//!
//! Hard caps ([`MAX_DOC_PATH_BYTES`], [`MAX_DOC_SET_ELEM_BYTES`],
//! [`MAX_DOC_KEY_BYTES`], [`MAX_DOC_VALUE_BYTES`]) ensure that every single-entry
//! insert delta fits comfortably under 1 MiB. Overwriting or removing a large
//! observed subtree can produce a retirement delta larger than 1 MiB; such
//! deltas synchronize through bounded chunked anti-entropy
//! ([`DocMap::delta_since_bounded`] / [`crate::SyncSession`]).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;

use crate::context::{CausalContext, ContextError};
use crate::dot::ReplicaId;
use crate::fugue::{Fugue, FugueDigest, FugueError};
use crate::hash::Sha256;
use crate::lwwmap::LwwMap;
use crate::stability::StabilityTracker;
use crate::sync::{
    ContextMerkle, MAX_MERKLE_DEPTH, SYNC_DOT_ITEM_OVERHEAD, SYNC_FUGUE_NODE_WEIGHT, SyncError,
    SyncableCrdt, bucket_of,
};
use crate::wire::{WireDecode, WireEncode, WireError, WireReader, WireTag, WireWriter};
use crate::{CausalDigest, DeltaCrdt, JoinSemilattice};

/// Maximum permitted path depth (number of segments).
pub const MAX_DOC_DEPTH: usize = 16;
/// Maximum number of text fields tracked in a [`DocStabilityReport`] or [`DocStabilityTracker`].
pub const MAX_DOC_TEXT_FIELDS: usize = 4096;
/// Maximum escaped path byte length including the `[0x00, 0x00]` terminator.
pub const MAX_DOC_PATH_BYTES: usize = 4096;
/// Maximum UTF-8 byte length of a single Set element (64 KiB).
pub const MAX_DOC_SET_ELEM_BYTES: usize = 65_536;
/// Maximum encoded `fields` key byte length (`escaped_path || kind || elem`).
pub const MAX_DOC_KEY_BYTES: usize = MAX_DOC_PATH_BYTES + 1 + MAX_DOC_SET_ELEM_BYTES;
/// Maximum LWW value payload byte length (768 KiB).
pub const MAX_DOC_VALUE_BYTES: usize = 768 * 1024;

type TextEntries = Vec<(Vec<u8>, Fugue<char>)>;
type TextBucketRanges = (usize, [Vec<(ReplicaId, u64, u64)>; 5]);

const FIELD_KIND_LWW: u8 = 0x01;
const FIELD_KIND_SET: u8 = 0x02;
const DOC_LEAF_DOMAIN: &[u8; 16] = b"DCRD-M1-DOC-LEAF";

/// Kind of live value stored at a document path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DocKind {
    /// Last-Writer-Wins byte scalar.
    Lww,
    /// Add-Wins Observed-Remove string set.
    Set,
    /// Collaborative `Fugue<char>` text sequence (visible length > 0).
    Text,
    /// Nested sub-map containing at least one live descendant path.
    Map,
}

/// Fail-closed errors returned by [`DocMap`] local operations.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocError {
    /// Supplied path had zero segments.
    EmptyPath,
    /// Supplied path exceeded [`MAX_DOC_DEPTH`] segments.
    MaxDepthExceeded,
    /// Escaped path or Set element exceeded [`MAX_DOC_PATH_BYTES`] / [`MAX_DOC_SET_ELEM_BYTES`].
    KeyTooLarge,
    /// LWW value exceeded [`MAX_DOC_VALUE_BYTES`].
    ValueTooLarge,
    /// Underlying causal context sequence number overflowed `u64::MAX`.
    Context(ContextError),
    /// Underlying `Fugue` text operation failed.
    Fugue(FugueError),
}

impl From<ContextError> for DocError {
    fn from(err: ContextError) -> Self {
        Self::Context(err)
    }
}

impl From<FugueError> for DocError {
    fn from(err: FugueError) -> Self {
        Self::Fugue(err)
    }
}

impl fmt::Display for DocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPath => f.write_str("document path must not be empty"),
            Self::MaxDepthExceeded => f.write_str("document path exceeds maximum depth"),
            Self::KeyTooLarge => f.write_str("document path or set element exceeds size limit"),
            Self::ValueTooLarge => f.write_str("document LWW value exceeds size limit"),
            Self::Context(e) => e.fmt(f),
            Self::Fugue(e) => e.fmt(f),
        }
    }
}

impl core::error::Error for DocError {}

/// Encodes `path` into its canonical order-preserving escaped form ending in
/// `[0x00, 0x00]`.
fn encode_path(path: &[&str]) -> Result<Vec<u8>, DocError> {
    if path.is_empty() {
        return Err(DocError::EmptyPath);
    }
    if path.len() > MAX_DOC_DEPTH {
        return Err(DocError::MaxDepthExceeded);
    }
    let mut out = Vec::new();
    for (idx, seg) in path.iter().enumerate() {
        if idx > 0 {
            out.push(0x00);
            out.push(0x01);
        }
        for &b in seg.as_bytes() {
            if b == 0x00 {
                out.push(0x00);
                out.push(0xFF);
            } else {
                out.push(b);
            }
            if out.len() + 2 > MAX_DOC_PATH_BYTES {
                return Err(DocError::KeyTooLarge);
            }
        }
    }
    out.push(0x00);
    out.push(0x00);
    if out.len() > MAX_DOC_PATH_BYTES {
        return Err(DocError::KeyTooLarge);
    }
    Ok(out)
}

fn encode_lww_key(escaped_path: &[u8]) -> Result<Vec<u8>, DocError> {
    let mut key = Vec::with_capacity(escaped_path.len() + 1);
    key.extend_from_slice(escaped_path);
    key.push(FIELD_KIND_LWW);
    if key.len() > MAX_DOC_KEY_BYTES {
        return Err(DocError::KeyTooLarge);
    }
    Ok(key)
}

fn encode_set_key(escaped_path: &[u8], elem: &str) -> Result<Vec<u8>, DocError> {
    if elem.len() > MAX_DOC_SET_ELEM_BYTES {
        return Err(DocError::KeyTooLarge);
    }
    let mut key = Vec::with_capacity(escaped_path.len() + 1 + elem.len());
    key.extend_from_slice(escaped_path);
    key.push(FIELD_KIND_SET);
    key.extend_from_slice(elem.as_bytes());
    if key.len() > MAX_DOC_KEY_BYTES {
        return Err(DocError::KeyTooLarge);
    }
    Ok(key)
}

/// Decodes a canonical escaped path (ending in `[0x00, 0x00]`) into its UTF-8 segments.
fn decode_path_segments(escaped: &[u8]) -> Result<Vec<String>, WireError> {
    if escaped.len() < 2 || escaped.len() > MAX_DOC_PATH_BYTES {
        return Err(WireError::InvalidData);
    }
    let mut segments: Vec<String> = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    let mut idx = 0usize;
    while idx < escaped.len() {
        let b = escaped[idx];
        idx += 1;
        if b != 0x00 {
            cur.push(b);
            continue;
        }
        if idx >= escaped.len() {
            return Err(WireError::InvalidData);
        }
        let next = escaped[idx];
        idx += 1;
        match next {
            0xFF => cur.push(0x00),
            0x01 => {
                let s = String::from_utf8(core::mem::take(&mut cur))
                    .map_err(|_| WireError::InvalidUtf8)?;
                segments.push(s);
                if segments.len() >= MAX_DOC_DEPTH {
                    return Err(WireError::InvalidData);
                }
            }
            0x00 => {
                if idx != escaped.len() {
                    return Err(WireError::InvalidData);
                }
                let s = String::from_utf8(cur).map_err(|_| WireError::InvalidUtf8)?;
                segments.push(s);
                if segments.is_empty() || segments.len() > MAX_DOC_DEPTH {
                    return Err(WireError::InvalidData);
                }
                return Ok(segments);
            }
            _ => return Err(WireError::InvalidData),
        }
    }
    Err(WireError::InvalidData)
}

/// Validates and splits a `fields` key into `(escaped_path, kind, set_elem_bytes)`.
fn decode_field_key(key: &[u8]) -> Result<(&[u8], u8, &[u8]), WireError> {
    if key.len() < 3 || key.len() > MAX_DOC_KEY_BYTES {
        return Err(WireError::InvalidData);
    }
    let mut idx = 0usize;
    let mut seg_count = 0usize;
    let mut cur_seg: Vec<u8> = Vec::new();
    let term_end = loop {
        if idx >= key.len() {
            return Err(WireError::InvalidData);
        }
        let b = key[idx];
        idx += 1;
        if b != 0x00 {
            cur_seg.push(b);
            continue;
        }
        if idx >= key.len() {
            return Err(WireError::InvalidData);
        }
        let next = key[idx];
        idx += 1;
        match next {
            0xFF => cur_seg.push(0x00),
            0x01 => {
                if core::str::from_utf8(&cur_seg).is_err() {
                    return Err(WireError::InvalidUtf8);
                }
                cur_seg.clear();
                seg_count += 1;
                if seg_count >= MAX_DOC_DEPTH {
                    return Err(WireError::InvalidData);
                }
            }
            0x00 => {
                if core::str::from_utf8(&cur_seg).is_err() {
                    return Err(WireError::InvalidUtf8);
                }
                seg_count += 1;
                if seg_count > MAX_DOC_DEPTH {
                    return Err(WireError::InvalidData);
                }
                break idx;
            }
            _ => return Err(WireError::InvalidData),
        }
    };
    if term_end > MAX_DOC_PATH_BYTES || term_end >= key.len() {
        return Err(WireError::InvalidData);
    }
    let escaped_path = &key[..term_end];
    let kind = key[term_end];
    let rest = &key[term_end + 1..];
    match kind {
        FIELD_KIND_LWW => {
            if !rest.is_empty() {
                return Err(WireError::InvalidData);
            }
            Ok((escaped_path, FIELD_KIND_LWW, rest))
        }
        FIELD_KIND_SET => {
            if rest.len() > MAX_DOC_SET_ELEM_BYTES {
                return Err(WireError::InvalidData);
            }
            if core::str::from_utf8(rest).is_err() {
                return Err(WireError::InvalidUtf8);
            }
            Ok((escaped_path, FIELD_KIND_SET, rest))
        }
        _ => Err(WireError::InvalidData),
    }
}

/// Returns `true` iff `candidate_escaped` equals `target_escaped` or is a
/// strict descendant of `target_escaped`.
fn is_same_or_descendant(candidate_escaped: &[u8], target_escaped: &[u8]) -> bool {
    let prefix = &target_escaped[..target_escaped.len() - 2];
    candidate_escaped.len() >= prefix.len() + 2
        && candidate_escaped.starts_with(prefix)
        && candidate_escaped[prefix.len()] == 0x00
        && (candidate_escaped[prefix.len() + 1] == 0x00
            || candidate_escaped[prefix.len() + 1] == 0x01)
}

/// Returns `true` iff `candidate_escaped` is a strict descendant of `target_escaped`.
fn is_strict_descendant(candidate_escaped: &[u8], target_escaped: &[u8]) -> bool {
    let prefix = &target_escaped[..target_escaped.len() - 2];
    candidate_escaped.len() >= prefix.len() + 2
        && candidate_escaped.starts_with(prefix)
        && candidate_escaped[prefix.len()] == 0x00
        && candidate_escaped[prefix.len() + 1] == 0x01
}

/// Extracts the `[..term_end]` escaped path slice from an already-validated `fields` key.
fn field_key_path(key: &[u8]) -> &[u8] {
    let mut idx = 0usize;
    while idx + 1 < key.len() {
        if key[idx] == 0x00 {
            if key[idx + 1] == 0x00 {
                return &key[..idx + 2];
            }
            idx += 2;
        } else {
            idx += 1;
        }
    }
    key
}

fn field_key_kind(key: &[u8]) -> u8 {
    let p = field_key_path(key);
    key.get(p.len()).copied().unwrap_or(0)
}

fn encode_wire_path(w: &mut WireWriter, escaped: &[u8]) -> Result<(), WireError> {
    let segs = decode_path_segments(escaped)?;
    w.write_usize(segs.len())?;
    for s in &segs {
        w.write_str(s)?;
    }
    Ok(())
}

fn decode_wire_path(r: &mut WireReader<'_>) -> Result<Vec<u8>, WireError> {
    let path_len = r.read_len(1)?;
    if path_len == 0 || path_len > MAX_DOC_DEPTH {
        return Err(WireError::InvalidData);
    }
    let mut segs: Vec<&str> = Vec::with_capacity(path_len);
    for _ in 0..path_len {
        let s = r.read_str()?;
        if s.len() > MAX_DOC_PATH_BYTES {
            return Err(WireError::InvalidData);
        }
        segs.push(s);
    }
    encode_path(&segs).map_err(|_| WireError::InvalidData)
}

fn ancestor_escaped_paths(path: &[&str]) -> Result<Vec<Vec<u8>>, DocError> {
    let mut out = Vec::with_capacity(path.len().saturating_sub(1));
    for len in 1..path.len() {
        out.push(encode_path(&path[..len])?);
    }
    Ok(out)
}

/// Compact synchronization digest for [`DocMap`] (`WireTag::DocDigest = 0x0B`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DocDigest {
    /// Unified causal digest for all LWW scalars and Set elements.
    pub fields: CausalDigest,
    /// Per-text-path `FugueDigest` entries in strictly ascending canonical escaped-path order.
    pub texts: Vec<(Vec<u8>, FugueDigest)>,
}

impl DocDigest {
    fn text_digest(&self, escaped_path: &[u8]) -> Option<&FugueDigest> {
        self.texts
            .binary_search_by(|(p, _)| p.as_slice().cmp(escaped_path))
            .ok()
            .map(|idx| &self.texts[idx].1)
    }
}

impl WireEncode for DocDigest {
    const WIRE_TAG: WireTag = WireTag::DocDigest;

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError> {
        self.fields.encode_body(w)?;
        w.write_usize(self.texts.len())?;
        for (escaped_path, fd) in &self.texts {
            encode_wire_path(w, escaped_path)?;
            fd.encode_body_framed(w)?;
        }
        Ok(())
    }
}

impl WireDecode for DocDigest {
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let fields = CausalDigest::decode_body(r)?;
        // Minimum per text digest entry: path_len(1) + seg_len(1) + 4 empty ctx(4) + has_orphans(1) = 7 B.
        let text_count = r.read_len(7)?;
        let mut texts: Vec<(Vec<u8>, FugueDigest)> = Vec::with_capacity(text_count);
        for _ in 0..text_count {
            let escaped = decode_wire_path(r)?;
            if let Some((prev, _)) = texts.last() {
                if escaped <= *prev {
                    return Err(WireError::InvalidData);
                }
            }
            let fd = FugueDigest::decode_body_framed(r)?;
            if fd.is_empty() {
                return Err(WireError::InvalidData);
            }
            texts.push((escaped, fd));
        }
        Ok(Self { fields, texts })
    }
}

/// Authenticated per-replica causal-stability gossip report across [`DocMap`]
/// text fields (`WireTag::DocStabilityReport = 0x0C`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DocStabilityReport {
    /// Replica that generated this report.
    pub replica: ReplicaId,
    /// Per-text `(escaped_path, ctx, deleted)` entries in strictly ascending
    /// canonical escaped-path order (at most [`MAX_DOC_TEXT_FIELDS`]).
    pub fields: Vec<(Vec<u8>, CausalContext, CausalContext)>,
}

impl WireEncode for DocStabilityReport {
    const WIRE_TAG: WireTag = WireTag::DocStabilityReport;

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError> {
        if self.fields.len() > MAX_DOC_TEXT_FIELDS {
            return Err(WireError::CollectionTooLarge);
        }
        w.write_u64(self.replica)?;
        w.write_usize(self.fields.len())?;
        for (escaped_path, ctx, deleted) in &self.fields {
            encode_wire_path(w, escaped_path)?;
            ctx.encode_body(w)?;
            deleted.encode_body(w)?;
        }
        Ok(())
    }
}

impl WireDecode for DocStabilityReport {
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let replica = r.read_u64()?;
        // Minimum per field: path_len(1) + seg_len(1) + ctx(1) + deleted(1) = 4 B.
        let field_count = r.read_len(4)?;
        if field_count > MAX_DOC_TEXT_FIELDS {
            return Err(WireError::CollectionTooLarge);
        }
        let mut fields: Vec<(Vec<u8>, CausalContext, CausalContext)> =
            Vec::with_capacity(field_count);
        for _ in 0..field_count {
            let escaped = decode_wire_path(r)?;
            if let Some((prev, _, _)) = fields.last() {
                if escaped <= *prev {
                    return Err(WireError::InvalidData);
                }
            }
            let (ctx, deleted) = CausalContext::decode_pair(r)?;
            fields.push((escaped, ctx, deleted));
        }
        Ok(Self { replica, fields })
    }
}

/// Decentralized 2-round causal-stability tracker across [`DocMap`] text fields.
///
/// Enforces authenticated sender binding (`report.replica == sender`), closed
/// membership, and anti-starvation filtering: paths absent from the local
/// [`DocMap`] are ignored so a faulty member cannot exhaust the
/// [`MAX_DOC_TEXT_FIELDS`] tracking cap with junk paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocStabilityTracker {
    peers: Vec<ReplicaId>,
    trackers: Vec<(Vec<u8>, StabilityTracker)>,
}

impl DocStabilityTracker {
    /// Creates a new document stability tracker for closed membership `peers`.
    pub fn new(peers: impl IntoIterator<Item = ReplicaId>) -> Self {
        let mut sorted_peers: Vec<ReplicaId> = peers.into_iter().collect();
        crate::map::compact_sort_by(&mut sorted_peers, Ord::cmp);
        sorted_peers.dedup();
        Self {
            peers: sorted_peers,
            trackers: Vec::new(),
        }
    }

    /// Returns the number of tracked cluster members.
    pub fn peer_count(&self) -> usize {
        self.peers.len()
    }

    /// Returns the number of local text paths currently tracked.
    pub fn tracked_path_count(&self) -> usize {
        self.trackers.len()
    }

    /// Incorporates `report` from authenticated peer `sender` monotonically,
    /// ignoring any path not present in `local_doc`.
    ///
    /// Returns `true` iff any tracked stability context grew.
    pub fn observe_from(
        &mut self,
        sender: ReplicaId,
        report: &DocStabilityReport,
        local_doc: &DocMap,
    ) -> bool {
        if report.replica != sender || self.peers.binary_search(&sender).is_err() {
            return false;
        }
        let mut changed = false;
        for (escaped_path, ctx, deleted) in &report.fields {
            if !local_doc.has_text_entry(escaped_path) {
                continue;
            }
            match self
                .trackers
                .binary_search_by(|(p, _)| p.as_slice().cmp(escaped_path.as_slice()))
            {
                Ok(idx) => {
                    if self.trackers[idx].1.observe_local(sender, ctx, deleted) {
                        changed = true;
                    }
                }
                Err(idx) => {
                    if self.trackers.len() >= MAX_DOC_TEXT_FIELDS {
                        continue;
                    }
                    let mut st = StabilityTracker::new(self.peers.iter().copied());
                    let c = st.observe_local(sender, ctx, deleted);
                    self.trackers.insert(idx, (escaped_path.clone(), st));
                    if c {
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    fn tracker_for(&self, escaped_path: &[u8]) -> Option<&StabilityTracker> {
        self.trackers
            .binary_search_by(|(p, _)| p.as_slice().cmp(escaped_path))
            .ok()
            .map(|idx| &self.trackers[idx].1)
    }
}

/// Nested composable CRDT document container (`LWW` scalars + `AW-ORSet` +
/// `Fugue<char>` texts + recursive maps).
#[derive(Clone, Debug)]
pub struct DocMap {
    fields: LwwMap<Vec<u8>, Vec<u8>>,
    texts: Vec<(Vec<u8>, Fugue<char>)>,
    state_version: u64,
}

impl Default for DocMap {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for DocMap {
    fn eq(&self, other: &Self) -> bool {
        self.fields == other.fields && self.texts == other.texts
    }
}

impl Eq for DocMap {}

impl DocMap {
    /// Creates an empty `DocMap` (bottom element).
    pub fn new() -> Self {
        Self {
            fields: LwwMap::new(),
            texts: Vec::new(),
            state_version: 0,
        }
    }

    /// Returns the monotonic state version counter, bumped on every mutation,
    /// compaction, or join.
    pub const fn state_version(&self) -> u64 {
        self.state_version
    }

    pub(crate) fn has_text_entry(&self, escaped_path: &[u8]) -> bool {
        self.texts
            .binary_search_by(|(p, _)| p.as_slice().cmp(escaped_path))
            .is_ok()
    }

    /// Returns the number of live leaf paths (LWW scalars, non-empty Sets, and
    /// live Texts with `len() > 0`).
    pub fn len(&self) -> usize {
        self.live_keys().len()
    }

    /// Returns `true` iff no live LWW scalar, Set element, or visible Text
    /// character exists in the document.
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty() && self.texts.iter().all(|(_, f)| f.is_empty())
    }

    /// Returns total surviving tombstones across all text fields (`0` for
    /// scalars and sets).
    pub fn tombstone_count(&self) -> usize {
        self.texts.iter().map(|(_, f)| f.tombstone_count()).sum()
    }

    /// Returns total structural nodes retained across all text fields.
    pub fn text_node_count(&self) -> usize {
        self.texts.iter().map(|(_, f)| f.node_count()).sum()
    }

    /// Returns the number of non-bottom `Fugue` text entries (including pruned shells).
    pub fn text_field_count(&self) -> usize {
        self.texts.len()
    }

    /// Returns a reference to the underlying `Fugue<char>` entry at `path`, if
    /// present (including deleted/pruned shells).
    pub fn text_entry(&self, path: &[&str]) -> Option<&Fugue<char>> {
        let escaped = encode_path(path).ok()?;
        self.texts
            .binary_search_by(|(p, _)| p.as_slice().cmp(escaped.as_slice()))
            .ok()
            .map(|idx| &self.texts[idx].1)
    }

    /// Returns all currently active [`DocKind`]s at `path` (sorted).
    ///
    /// A text entry is considered active only when its visible length is `> 0`.
    pub fn active_kinds(&self, path: &[&str]) -> Vec<DocKind> {
        let Ok(escaped) = encode_path(path) else {
            return Vec::new();
        };
        let mut has_lww = false;
        let mut has_set = false;
        let mut has_map = false;
        for key in self.fields.keys() {
            let kp = field_key_path(key);
            if kp == escaped.as_slice() {
                match field_key_kind(key) {
                    FIELD_KIND_LWW => has_lww = true,
                    FIELD_KIND_SET => has_set = true,
                    _ => {}
                }
            } else if is_strict_descendant(kp, &escaped) {
                has_map = true;
            }
        }
        let mut has_text = false;
        for (tp, fugue) in &self.texts {
            if fugue.is_empty() {
                continue;
            }
            if tp.as_slice() == escaped.as_slice() {
                has_text = true;
            } else if is_strict_descendant(tp, &escaped) {
                has_map = true;
            }
        }
        let mut kinds = Vec::new();
        if has_lww {
            kinds.push(DocKind::Lww);
        }
        if has_set {
            kinds.push(DocKind::Set);
        }
        if has_text {
            kinds.push(DocKind::Text);
        }
        if has_map {
            kinds.push(DocKind::Map);
        }
        kinds
    }

    /// Returns `true` iff `path` has at least one live value or live descendant.
    pub fn contains_path(&self, path: &[&str]) -> bool {
        !self.active_kinds(path).is_empty()
    }

    /// Returns `true` iff concurrent writes produced multiple active kinds at `path`.
    pub fn has_type_conflict(&self, path: &[&str]) -> bool {
        self.active_kinds(path).len() > 1
    }

    /// Returns all live leaf paths in canonical ascending escaped-path order.
    ///
    /// Deleted or pruned text shells with `len() == 0` are excluded.
    pub fn live_keys(&self) -> Vec<Vec<String>> {
        let mut escaped_keys: Vec<&[u8]> = Vec::new();
        for key in self.fields.keys() {
            let kp = field_key_path(key);
            if escaped_keys.last().copied() != Some(kp) {
                escaped_keys.push(kp);
            }
        }
        for (tp, fugue) in &self.texts {
            if !fugue.is_empty() {
                escaped_keys.push(tp.as_slice());
            }
        }
        crate::map::compact_sort_by(&mut escaped_keys, Ord::cmp);
        escaped_keys.dedup();
        escaped_keys
            .into_iter()
            .filter_map(|p| decode_path_segments(p).ok())
            .collect()
    }

    /// Reads the winning LWW scalar payload at `path`, if present.
    pub fn get_lww(&self, path: &[&str]) -> Option<&[u8]> {
        let escaped = encode_path(path).ok()?;
        let key = encode_lww_key(&escaped).ok()?;
        self.fields.get(&key).map(Vec::as_slice)
    }

    /// Returns all live Set elements at `path` in strictly ascending UTF-8 order.
    pub fn set_elements(&self, path: &[&str]) -> Vec<String> {
        let Ok(escaped) = encode_path(path) else {
            return Vec::new();
        };
        let mut prefix = Vec::with_capacity(escaped.len() + 1);
        prefix.extend_from_slice(&escaped);
        prefix.push(FIELD_KIND_SET);
        let mut out = Vec::new();
        for key in self.fields.keys() {
            if let Some(rest) = key.strip_prefix(prefix.as_slice()) {
                if let Ok(s) = core::str::from_utf8(rest) {
                    out.push(String::from(s));
                }
            }
        }
        out
    }

    /// Returns `true` iff `elem` is currently in the Set at `path`.
    pub fn set_contains(&self, path: &[&str], elem: &str) -> bool {
        let Ok(escaped) = encode_path(path) else {
            return false;
        };
        let Ok(key) = encode_set_key(&escaped, elem) else {
            return false;
        };
        self.fields.contains_key(&key)
    }

    /// Returns the live visible UTF-8 string of the text field at `path`, or
    /// `None` if absent or empty (`len() == 0`).
    pub fn text_string(&self, path: &[&str]) -> Option<String> {
        let fugue = self.text_entry(path)?;
        if fugue.is_empty() {
            None
        } else {
            Some(fugue.to_text())
        }
    }

    /// Retires locally observed conflicting entries when writing `keep_kind` at
    /// `escaped_path`:
    /// - any strict descendant under `escaped_path`,
    /// - any conflicting kind directly at `escaped_path`,
    /// - any non-map entry (`Lww`, `Set`, `Text`) directly at a strict ancestor
    ///   in `ancestors`.
    fn retire_conflicts(
        &mut self,
        escaped_path: &[u8],
        ancestors: &[Vec<u8>],
        keep_kind: DocKind,
    ) -> (LwwMap<Vec<u8>, Vec<u8>>, TextEntries) {
        let fields_retire = self.fields.remove_where(|key| {
            let kp = field_key_path(key);
            if is_strict_descendant(kp, escaped_path) {
                return true;
            }
            if kp == escaped_path {
                let kind = field_key_kind(key);
                return match keep_kind {
                    DocKind::Lww => kind != FIELD_KIND_LWW,
                    DocKind::Set => kind != FIELD_KIND_SET,
                    DocKind::Text | DocKind::Map => true,
                };
            }
            ancestors.iter().any(|anc| anc.as_slice() == kp)
        });

        let mut text_deltas: Vec<(Vec<u8>, Fugue<char>)> = Vec::new();
        for (tp, fugue) in &mut self.texts {
            let same = tp.as_slice() == escaped_path;
            let desc = is_strict_descendant(tp, escaped_path);
            let anc = ancestors.iter().any(|a| a.as_slice() == tp.as_slice());
            let should_clear = desc || anc || (same && keep_kind != DocKind::Text);
            if should_clear {
                let d = fugue.clear();
                if !d.is_bottom() {
                    text_deltas.push((tp.clone(), d));
                }
            }
        }
        (fields_retire, text_deltas)
    }

    /// Sets an LWW scalar at `path`, causally retiring any locally observed
    /// conflicting kinds at `path`, descendants, or non-map ancestor entries.
    pub fn put_lww(
        &mut self,
        replica: ReplicaId,
        path: &[&str],
        value: Vec<u8>,
        timestamp: u64,
    ) -> Result<Self, DocError> {
        if value.len() > MAX_DOC_VALUE_BYTES {
            return Err(DocError::ValueTooLarge);
        }
        let escaped = encode_path(path)?;
        let key = encode_lww_key(&escaped)?;
        let ancestors = ancestor_escaped_paths(path)?;
        // Check sequence overflow before retiring anything so local mutation stays atomic.
        if self.fields.context().max_seq(replica) == u64::MAX {
            return Err(DocError::Context(ContextError::SequenceOverflow(replica)));
        }
        let (mut fields_delta, text_deltas) =
            self.retire_conflicts(&escaped, &ancestors, DocKind::Lww);
        let put_delta = self.fields.put(replica, key, value, timestamp)?;
        fields_delta.join(&put_delta);
        self.state_version = self.state_version.wrapping_add(1);
        Ok(Self {
            fields: fields_delta,
            texts: text_deltas,
            state_version: 0,
        })
    }

    /// Inserts `elem` into the Add-Wins Set at `path`, causally retiring
    /// locally observed non-Set kinds at `path`, descendants, or non-map ancestors.
    pub fn set_insert(
        &mut self,
        replica: ReplicaId,
        path: &[&str],
        elem: &str,
    ) -> Result<Self, DocError> {
        let escaped = encode_path(path)?;
        let key = encode_set_key(&escaped, elem)?;
        let ancestors = ancestor_escaped_paths(path)?;
        if self.fields.context().max_seq(replica) == u64::MAX {
            return Err(DocError::Context(ContextError::SequenceOverflow(replica)));
        }
        let (mut fields_delta, text_deltas) =
            self.retire_conflicts(&escaped, &ancestors, DocKind::Set);
        let put_delta = self.fields.put(replica, key, Vec::new(), 0)?;
        fields_delta.join(&put_delta);
        self.state_version = self.state_version.wrapping_add(1);
        Ok(Self {
            fields: fields_delta,
            texts: text_deltas,
            state_version: 0,
        })
    }

    /// Removes `elem` from the Set at `path`, returning the minimal delta.
    pub fn set_remove(&mut self, path: &[&str], elem: &str) -> Result<Self, DocError> {
        let escaped = encode_path(path)?;
        let key = encode_set_key(&escaped, elem)?;
        let fields_delta = self.fields.remove(&key);
        if !fields_delta.is_bottom() {
            self.state_version = self.state_version.wrapping_add(1);
        }
        Ok(Self {
            fields: fields_delta,
            texts: Vec::new(),
            state_version: 0,
        })
    }

    /// Inserts a single character `ch` at visible `index` in the text field at
    /// `path`, causally retiring non-Text kinds at `path`, descendants, or
    /// non-map ancestors.
    pub fn text_insert(
        &mut self,
        replica: ReplicaId,
        path: &[&str],
        index: usize,
        ch: char,
    ) -> Result<Self, DocError> {
        self.text_insert_slice(replica, path, index, &[ch])
    }

    /// Inserts a contiguous slice `chars` at visible `index` in the text field
    /// at `path`, atomically checking bounds and sequence overflow before mutating.
    pub fn text_insert_slice(
        &mut self,
        replica: ReplicaId,
        path: &[&str],
        index: usize,
        chars: &[char],
    ) -> Result<Self, DocError> {
        let escaped = encode_path(path)?;
        let ancestors = ancestor_escaped_paths(path)?;
        let pos = self
            .texts
            .binary_search_by(|(p, _)| p.as_slice().cmp(escaped.as_slice()));
        let cur_len = match pos {
            Ok(idx) => self.texts[idx].1.len(),
            Err(_) => 0,
        };
        if index > cur_len {
            return Err(DocError::Fugue(FugueError::IndexOutOfBounds {
                index,
                len: cur_len,
            }));
        }
        if chars.is_empty() {
            return Ok(Self::bottom());
        }
        if let Ok(idx) = pos {
            let count = u64::try_from(chars.len()).unwrap_or(u64::MAX);
            if self.texts[idx]
                .1
                .context()
                .max_seq(replica)
                .checked_add(count)
                .is_none()
            {
                return Err(DocError::Context(ContextError::SequenceOverflow(replica)));
            }
        }
        let (fields_delta, mut text_deltas) =
            self.retire_conflicts(&escaped, &ancestors, DocKind::Text);

        let text_delta = if chars.is_empty() {
            Fugue::bottom()
        } else {
            let idx = match self
                .texts
                .binary_search_by(|(p, _)| p.as_slice().cmp(escaped.as_slice()))
            {
                Ok(i) => i,
                Err(i) => {
                    self.texts.insert(i, (escaped.clone(), Fugue::new()));
                    i
                }
            };
            self.texts[idx].1.insert_slice(replica, index, chars)?
        };
        if !text_delta.is_bottom() {
            match text_deltas.binary_search_by(|(p, _)| p.as_slice().cmp(escaped.as_slice())) {
                Ok(i) => text_deltas[i].1.join(&text_delta),
                Err(i) => text_deltas.insert(i, (escaped, text_delta)),
            }
        }
        if !fields_delta.is_bottom() || !text_deltas.is_empty() {
            self.state_version = self.state_version.wrapping_add(1);
        }
        Ok(Self {
            fields: fields_delta,
            texts: text_deltas,
            state_version: 0,
        })
    }

    /// Deletes the visible character at `index` in the text field at `path`.
    pub fn text_delete(&mut self, path: &[&str], index: usize) -> Result<Self, DocError> {
        let escaped = encode_path(path)?;
        let Ok(idx) = self
            .texts
            .binary_search_by(|(p, _)| p.as_slice().cmp(escaped.as_slice()))
        else {
            return Err(DocError::Fugue(FugueError::IndexOutOfBounds {
                index,
                len: 0,
            }));
        };
        let delta = self.texts[idx].1.delete(index)?;
        self.state_version = self.state_version.wrapping_add(1);
        Ok(Self {
            fields: LwwMap::new(),
            texts: vec![(escaped, delta)],
            state_version: 0,
        })
    }

    /// Observed-remove deletion of `path` and every locally observed descendant
    /// subtree under `path` in `O(n log n)` worst case.
    pub fn remove_path(&mut self, path: &[&str]) -> Result<Self, DocError> {
        let escaped = encode_path(path)?;
        let fields_delta = self
            .fields
            .remove_where(|key| is_same_or_descendant(field_key_path(key), &escaped));
        let mut text_deltas: Vec<(Vec<u8>, Fugue<char>)> = Vec::new();
        for (tp, fugue) in &mut self.texts {
            if is_same_or_descendant(tp, &escaped) {
                let d = fugue.clear();
                if !d.is_bottom() {
                    text_deltas.push((tp.clone(), d));
                }
            }
        }
        if !fields_delta.is_bottom() || !text_deltas.is_empty() {
            self.state_version = self.state_version.wrapping_add(1);
        }
        Ok(Self {
            fields: fields_delta,
            texts: text_deltas,
            state_version: 0,
        })
    }

    /// Produces a deterministic [`DocStabilityReport`] for 2-round tombstone GC
    /// gossip across text fields.
    ///
    /// If the document holds more than [`MAX_DOC_TEXT_FIELDS`] non-bottom texts,
    /// selects deterministically by prioritizing entries with tombstones
    /// (`(tombstone_count() == 0, canonical_path)`) up to [`MAX_DOC_TEXT_FIELDS`],
    /// then sorts selected entries in canonical path order.
    pub fn stability_report(&self, replica: ReplicaId) -> DocStabilityReport {
        if self.texts.len() <= MAX_DOC_TEXT_FIELDS {
            let fields = self
                .texts
                .iter()
                .map(|(p, f)| (p.clone(), f.context().clone(), f.deleted_context().clone()))
                .collect();
            return DocStabilityReport { replica, fields };
        }
        let mut order: Vec<(bool, usize)> = self
            .texts
            .iter()
            .enumerate()
            .map(|(i, (_, f))| (f.tombstone_count() == 0, i))
            .collect();
        crate::map::compact_sort_by(&mut order, Ord::cmp);
        order.truncate(MAX_DOC_TEXT_FIELDS);
        crate::map::compact_sort_by(&mut order, |a, b| a.1.cmp(&b.1));
        let fields = order
            .into_iter()
            .map(|(_, i)| {
                let (p, f) = &self.texts[i];
                (p.clone(), f.context().clone(), f.deleted_context().clone())
            })
            .collect();
        DocStabilityReport { replica, fields }
    }

    /// Runs decentralized 2-round causal tombstone compaction across all tracked
    /// text fields in `O(n log n)`, returning the minimal GC delta.
    #[must_use]
    pub fn compact_tombstones(&mut self, tracker: &DocStabilityTracker) -> Self {
        let mut gc_texts: Vec<(Vec<u8>, Fugue<char>)> = Vec::new();
        for (tp, fugue) in &mut self.texts {
            if let Some(st) = tracker.tracker_for(tp) {
                let gc = fugue.compact_tombstones(st);
                if !gc.is_bottom() {
                    gc_texts.push((tp.clone(), gc));
                }
            }
        }
        if !gc_texts.is_empty() {
            self.state_version = self.state_version.wrapping_add(1);
        }
        Self {
            fields: LwwMap::new(),
            texts: gc_texts,
            state_version: 0,
        }
    }

    /// Computes a bounded delta against `peer` targeting at most `budget`
    /// weighted bytes, returning `(delta, complete)`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn delta_since_bounded(&self, peer: &DocDigest, budget: usize) -> (Self, bool) {
        let (fields_delta, fields_complete) =
            self.fields
                .delta_since_bounded(&peer.fields, budget, |k, lv| {
                    k.len()
                        .saturating_add(lv.value.len())
                        .saturating_add(SYNC_DOT_ITEM_OVERHEAD)
                });
        if !fields_complete {
            return (
                Self {
                    fields: fields_delta,
                    texts: Vec::new(),
                    state_version: 0,
                },
                false,
            );
        }
        let mut used = if fields_delta.is_bottom() {
            0
        } else {
            fields_delta.sync_weight().max(SYNC_DOT_ITEM_OVERHEAD)
        };
        let mut complete = true;
        let mut delta_texts: Vec<(Vec<u8>, Fugue<char>)> = Vec::new();
        let empty_fd = FugueDigest::default();

        for (tp, fugue) in &self.texts {
            let peer_fd = peer.text_digest(tp).unwrap_or(&empty_fd);
            if fugue.digest() == *peer_fd {
                continue;
            }
            let remaining = budget.saturating_sub(used);
            if used > 0 && remaining < SYNC_FUGUE_NODE_WEIGHT.saturating_add(tp.len()) {
                complete = false;
                break;
            }
            let text_budget = remaining.max(SYNC_FUGUE_NODE_WEIGHT);
            let (td, t_complete) =
                fugue.delta_since_bounded(peer_fd, text_budget, |_| SYNC_FUGUE_NODE_WEIGHT);
            if !td.is_bottom() {
                used = used
                    .saturating_add(td.sync_weight())
                    .saturating_add(tp.len());
                delta_texts.push((tp.clone(), td));
            }
            if !t_complete {
                complete = false;
                break;
            }
        }

        (
            Self {
                fields: fields_delta,
                texts: delta_texts,
                state_version: 0,
            },
            complete,
        )
    }
}

impl JoinSemilattice for DocMap {
    fn bottom() -> Self {
        Self::new()
    }

    fn is_bottom(&self) -> bool {
        self.fields.is_bottom() && self.texts.is_empty()
    }

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn join(&mut self, other: &Self) {
        if other.is_bottom() {
            return;
        }
        self.fields.join(&other.fields);

        if !other.texts.is_empty() {
            let a = core::mem::take(&mut self.texts);
            let b = &other.texts;
            let mut merged: Vec<(Vec<u8>, Fugue<char>)> = Vec::with_capacity(a.len().max(b.len()));
            let mut iter_a = a.into_iter().peekable();
            let mut idx_b = 0usize;

            while iter_a.peek().is_some() || idx_b < b.len() {
                match (iter_a.peek(), b.get(idx_b)) {
                    (Some((pa, _)), Some((pb, _))) => match pa.cmp(pb) {
                        Ordering::Less => {
                            if let Some(entry) = iter_a.next() {
                                merged.push(entry);
                            }
                        }
                        Ordering::Greater => {
                            let (pb_k, fb) = &b[idx_b];
                            if !fb.is_bottom() {
                                merged.push((pb_k.clone(), fb.clone()));
                            }
                            idx_b += 1;
                        }
                        Ordering::Equal => {
                            if let Some((pa_k, mut fa)) = iter_a.next() {
                                fa.join(&b[idx_b].1);
                                if !fa.is_bottom() {
                                    merged.push((pa_k, fa));
                                }
                            }
                            idx_b += 1;
                        }
                    },
                    (Some(_), None) => {
                        if let Some(entry) = iter_a.next() {
                            merged.push(entry);
                        }
                    }
                    (None, Some((pb_k, fb))) => {
                        if !fb.is_bottom() {
                            merged.push((pb_k.clone(), fb.clone()));
                        }
                        idx_b += 1;
                    }
                    (None, None) => break,
                }
            }
            self.texts = merged;
        }

        self.state_version = self.state_version.wrapping_add(1);
    }
}

impl DeltaCrdt for DocMap {
    type Digest = DocDigest;

    fn digest(&self) -> Self::Digest {
        let texts = self
            .texts
            .iter()
            .filter_map(|(p, f)| {
                let fd = f.digest();
                if fd.is_empty() {
                    None
                } else {
                    Some((p.clone(), fd))
                }
            })
            .collect();
        DocDigest {
            fields: self.fields.digest(),
            texts,
        }
    }

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn delta_since(&self, peer: &Self::Digest) -> Self {
        let fields = self.fields.delta_since(&peer.fields);
        let empty_fd = FugueDigest::default();
        let mut texts: Vec<(Vec<u8>, Fugue<char>)> = Vec::new();
        for (tp, fugue) in &self.texts {
            let peer_fd = peer.text_digest(tp).unwrap_or(&empty_fd);
            let td = fugue.delta_since(peer_fd);
            if !td.is_bottom() {
                texts.push((tp.clone(), td));
            }
        }
        Self {
            fields,
            texts,
            state_version: 0,
        }
    }
}

impl WireEncode for DocMap {
    const WIRE_TAG: WireTag = WireTag::DocMap;

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError> {
        self.fields.encode_body(w)?;
        w.write_usize(self.texts.len())?;
        for (escaped_path, fugue) in &self.texts {
            if fugue.is_bottom() {
                return Err(WireError::InvalidData);
            }
            encode_wire_path(w, escaped_path)?;
            fugue.encode_body(w)?;
        }
        Ok(())
    }
}

impl WireDecode for DocMap {
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let fields = LwwMap::<Vec<u8>, Vec<u8>>::decode_body(r)?;
        for (key, vals) in fields.raw_entries() {
            let (_, kind, _) = decode_field_key(key)?;
            for (_, lv) in vals {
                if lv.value.len() > MAX_DOC_VALUE_BYTES {
                    return Err(WireError::InvalidData);
                }
                if kind == FIELD_KIND_SET && (lv.timestamp != 0 || !lv.value.is_empty()) {
                    return Err(WireError::InvalidData);
                }
            }
        }
        // Minimum per text entry: path_len(1) + seg_len(1) + fugue(5) = 7 B.
        let text_count = r.read_len(7)?;
        let mut texts: Vec<(Vec<u8>, Fugue<char>)> = Vec::with_capacity(text_count);
        for _ in 0..text_count {
            let escaped = decode_wire_path(r)?;
            if let Some((prev, _)) = texts.last() {
                if escaped <= *prev {
                    return Err(WireError::InvalidData);
                }
            }
            let fugue = Fugue::<char>::decode_body(r)?;
            if fugue.is_bottom() {
                return Err(WireError::InvalidData);
            }
            texts.push((escaped, fugue));
        }
        Ok(Self {
            fields,
            texts,
            state_version: 0,
        })
    }
}

/// Builds the normative injective `DocMap` Merkle tree from `fields` and
/// `texts` digests in `O(total_intervals + texts_active + 2^depth)`.
///
/// For each bucket `b`, `active_texts(b)` consists of every entry in `texts`
/// (including empty shells with `len() == 0`) that has at least one of its five
/// `FugueDigest` contexts non-empty after restriction to bucket `b`, in
/// canonical escaped-path order.
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn build_doc_merkle(depth: u8, digest: &DocDigest) -> Result<ContextMerkle, SyncError> {
    if depth == 0 || depth > MAX_MERKLE_DEPTH {
        return Err(SyncError::InvalidDepth);
    }
    let leaf_count = 1usize << depth;

    // 1. Bucketize fields.ctx and fields.live in two linear passes.
    let mut field_ctx_buckets: Vec<Vec<(ReplicaId, u64, u64)>> = vec![Vec::new(); leaf_count];
    bucketize_context(&digest.fields.ctx, depth, &mut field_ctx_buckets);
    let mut field_live_buckets: Vec<Vec<(ReplicaId, u64, u64)>> = vec![Vec::new(); leaf_count];
    bucketize_context(&digest.fields.live, depth, &mut field_live_buckets);

    // 2. For each text entry in canonical escaped-path order, collect its active
    //    buckets and the 5 bucket-restricted range slices.
    let mut per_bucket_texts: Vec<Vec<TextBucketRanges>> = vec![Vec::new(); leaf_count];
    let mut decoded_paths: Vec<Vec<String>> = Vec::with_capacity(digest.texts.len());
    for (text_idx, (escaped_path, fd)) in digest.texts.iter().enumerate() {
        let segs = decode_path_segments(escaped_path)?;
        decoded_paths.push(segs);

        let ctxs = [
            &fd.ctx,
            &fd.deleted,
            &fd.pruned,
            &fd.cleared_ro,
            &fd.orphans,
        ];
        // Identify buckets that receive at least one interval from any of the 5 contexts.
        let mut active_mask = [0u64; 4];
        for ctx in ctxs {
            let mut last: Option<ReplicaId> = None;
            for &(r, _, _) in ctx.ranges() {
                if last == Some(r) {
                    continue;
                }
                last = Some(r);
                let b = bucket_of(r, depth);
                active_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
            }
        }
        // Populate per-bucket entries only for active buckets.
        let mut slot_of: Vec<usize> = vec![usize::MAX; leaf_count];
        for b in 0..leaf_count {
            if ((active_mask[b >> 6] >> (b & 63)) & 1) != 0 {
                slot_of[b] = per_bucket_texts[b].len();
                per_bucket_texts[b].push((
                    text_idx,
                    [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()],
                ));
            }
        }
        for (c_idx, ctx) in ctxs.iter().enumerate() {
            let mut last: Option<(ReplicaId, usize)> = None;
            for &(r, lo, hi) in ctx.ranges() {
                let b = match last {
                    Some((lr, lb)) if lr == r => lb,
                    _ => {
                        let b = usize::from(bucket_of(r, depth));
                        last = Some((r, b));
                        b
                    }
                };
                let slot = slot_of[b];
                if slot != usize::MAX {
                    per_bucket_texts[b][slot].1[c_idx].push((r, lo, hi));
                }
            }
        }
    }

    // 3. Stream normative DCRD-M1-DOC-LEAF preimage per bucket.
    let mut leaves: Vec<[u8; 32]> = Vec::with_capacity(leaf_count);
    for b in 0..leaf_count {
        let mut h = Sha256::new();
        h.update(DOC_LEAF_DOMAIN);
        h.update(&[WireTag::DocMap as u8, depth]);
        #[allow(clippy::cast_possible_truncation)]
        h.update(&(b as u16).to_le_bytes());
        h.update_ranges_body(&field_ctx_buckets[b]);
        h.update_ranges_body(&field_live_buckets[b]);
        let active = &per_bucket_texts[b];
        h.update_uleb_usize(active.len());
        for (text_idx, five_ranges) in active {
            let segs = &decoded_paths[*text_idx];
            h.update_uleb_usize(segs.len());
            for seg in segs {
                h.update_uleb_usize(seg.len());
                h.update(seg.as_bytes());
            }
            for ranges in five_ranges {
                h.update_ranges_body(ranges);
            }
        }
        leaves.push(h.finalize());
    }

    ContextMerkle::from_leaf_hashes(depth, &leaves)
}

fn bucketize_context(ctx: &CausalContext, depth: u8, buckets: &mut [Vec<(ReplicaId, u64, u64)>]) {
    let mut last: Option<(ReplicaId, usize)> = None;
    for &(r, lo, hi) in ctx.ranges() {
        let b = match last {
            Some((lr, lb)) if lr == r => lb,
            _ => {
                let b = usize::from(bucket_of(r, depth));
                last = Some((r, b));
                b
            }
        };
        buckets[b].push((r, lo, hi));
    }
}

impl SyncableCrdt for DocMap {
    fn state_version(&self) -> u64 {
        Self::state_version(self)
    }

    fn merkle_tree(&self, depth: u8) -> Result<ContextMerkle, SyncError> {
        build_doc_merkle(depth, &self.digest())
    }

    fn merkle_of_digest(depth: u8, digest: &DocDigest) -> Result<ContextMerkle, SyncError> {
        build_doc_merkle(depth, digest)
    }

    fn filter_digest_buckets(digest: &DocDigest, depth: u8, buckets: &[u16]) -> DocDigest {
        let fields = CausalDigest {
            ctx: digest.fields.ctx.filter_buckets(depth, buckets),
            live: digest.fields.live.filter_buckets(depth, buckets),
        };
        let mut texts = Vec::new();
        for (p, fd) in &digest.texts {
            let filtered = Fugue::<char>::filter_digest_buckets(fd, depth, buckets);
            if !filtered.is_empty() {
                texts.push((p.clone(), filtered));
            }
        }
        DocDigest { fields, texts }
    }

    fn exclude_digest_buckets(digest: &DocDigest, depth: u8, buckets: &[u16]) -> DocDigest {
        let fields = CausalDigest {
            ctx: digest.fields.ctx.exclude_buckets(depth, buckets),
            live: digest.fields.live.exclude_buckets(depth, buckets),
        };
        let mut texts = Vec::new();
        for (p, fd) in &digest.texts {
            let excluded = Fugue::<char>::exclude_digest_buckets(fd, depth, buckets);
            if !excluded.is_empty() {
                texts.push((p.clone(), excluded));
            }
        }
        DocDigest { fields, texts }
    }

    fn union_digests(a: &DocDigest, b: &DocDigest) -> DocDigest {
        let fields = CausalDigest {
            ctx: a.fields.ctx.union(&b.fields.ctx),
            live: a.fields.live.union(&b.fields.live),
        };
        let mut texts: Vec<(Vec<u8>, FugueDigest)> =
            Vec::with_capacity(a.texts.len().max(b.texts.len()));
        let (mut ia, mut ib) = (0usize, 0usize);
        while ia < a.texts.len() || ib < b.texts.len() {
            match (a.texts.get(ia), b.texts.get(ib)) {
                (Some((pa, fa)), Some((pb, fb))) => match pa.cmp(pb) {
                    Ordering::Less => {
                        if !fa.is_empty() {
                            texts.push((pa.clone(), fa.clone()));
                        }
                        ia += 1;
                    }
                    Ordering::Greater => {
                        if !fb.is_empty() {
                            texts.push((pb.clone(), fb.clone()));
                        }
                        ib += 1;
                    }
                    Ordering::Equal => {
                        let u = Fugue::<char>::union_digests(fa, fb);
                        if !u.is_empty() {
                            texts.push((pa.clone(), u));
                        }
                        ia += 1;
                        ib += 1;
                    }
                },
                (Some((pa, fa)), None) => {
                    if !fa.is_empty() {
                        texts.push((pa.clone(), fa.clone()));
                    }
                    ia += 1;
                }
                (None, Some((pb, fb))) => {
                    if !fb.is_empty() {
                        texts.push((pb.clone(), fb.clone()));
                    }
                    ib += 1;
                }
                (None, None) => break,
            }
        }
        DocDigest { fields, texts }
    }

    fn digest_all_replicas_in_buckets(digest: &DocDigest, depth: u8, buckets: &[u16]) -> bool {
        if !digest.fields.ctx.all_replicas_in_buckets(depth, buckets)
            || !digest.fields.live.all_replicas_in_buckets(depth, buckets)
        {
            return false;
        }
        for (_, fd) in &digest.texts {
            if !Fugue::<char>::digest_all_replicas_in_buckets(fd, depth, buckets) {
                return false;
            }
        }
        true
    }

    fn sync_weight(&self) -> usize {
        let mut total = self.fields.sync_weight();
        for (p, f) in &self.texts {
            total = total
                .saturating_add(p.len())
                .saturating_add(f.sync_weight());
        }
        total
    }

    fn delta_since_weighted(&self, peer: &DocDigest, budget: usize) -> (Self, bool) {
        self.delta_since_bounded(peer, budget)
    }
}
