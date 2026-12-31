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
use crate::fugue::{Fugue, FugueDigest, FugueError, FugueNode};
use crate::hash::Sha256;
use crate::lwwmap::{LwwMap, LwwValue};
use crate::stability::StabilityTracker;
use crate::sync::{
    ContextMerkle, MAX_MERKLE_DEPTH, SYNC_DOT_ITEM_OVERHEAD, SYNC_FUGUE_NODE_WEIGHT, SyncError,
    SyncableCrdt, bucket_of,
};
use crate::wire::{
    WireDecode, WireEncode, WireError, WireReader, WireTag, WireWriter, is_valid_utf8,
};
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
#[cfg(not(target_arch = "wasm32"))]
type TextBucketRanges = (usize, [Vec<(ReplicaId, u64, u64)>; 5]);

/// Shared worst-case wire weight function for byte-keyed `LwwMap` bounded sync.
#[allow(clippy::ptr_arg)]
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn byte_map_wire_weight(k: &Vec<u8>, lv: &LwwValue<Vec<u8>>) -> usize {
    k.len()
        .saturating_add(lv.value.len())
        .saturating_add(SYNC_DOT_ITEM_OVERHEAD)
}

/// Shared worst-case wire weight function for `Fugue<char>` bounded sync.
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn fugue_char_wire_weight(_node: &FugueNode<char>) -> usize {
    SYNC_FUGUE_NODE_WEIGHT
}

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
    /// Supplied pre-escaped path violated canonical escaping or termination.
    InvalidPath,
    /// Supplied path segment or Set element was not valid UTF-8.
    InvalidUtf8,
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
            Self::InvalidPath => f.write_str("malformed escaped document path"),
            Self::InvalidUtf8 => f.write_str("document path or set element is not valid UTF-8"),
            Self::MaxDepthExceeded => f.write_str("document path exceeds maximum depth"),
            Self::KeyTooLarge => f.write_str("document path or set element exceeds size limit"),
            Self::ValueTooLarge => f.write_str("document LWW value exceeds size limit"),
            Self::Context(e) => e.fmt(f),
            Self::Fugue(e) => e.fmt(f),
        }
    }
}

impl core::error::Error for DocError {}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn append_escaped_seg(out: &mut Vec<u8>, seg: &[u8], first: bool) -> bool {
    if !first {
        out.push(0x00);
        out.push(0x01);
    }
    for &b in seg {
        if b == 0x00 {
            out.push(0x00);
            out.push(0xFF);
        } else {
            out.push(b);
        }
        if out.len() + 2 > MAX_DOC_PATH_BYTES {
            return false;
        }
    }
    true
}

/// Encodes `path` into its canonical order-preserving escaped form ending in
/// `[0x00, 0x00]`.
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn encode_path(path: &[&str]) -> Result<Vec<u8>, DocError> {
    if path.is_empty() {
        return Err(DocError::EmptyPath);
    }
    if path.len() > MAX_DOC_DEPTH {
        return Err(DocError::MaxDepthExceeded);
    }
    let mut out = Vec::new();
    for (idx, seg) in path.iter().enumerate() {
        if !append_escaped_seg(&mut out, seg.as_bytes(), idx == 0) {
            return Err(DocError::KeyTooLarge);
        }
    }
    out.push(0x00);
    out.push(0x00);
    if out.len() > MAX_DOC_PATH_BYTES {
        return Err(DocError::KeyTooLarge);
    }
    Ok(out)
}

/// Parses a binary staged path `[seg_count: u8]([seg_len: u32_le][utf8])*`
/// directly into `(escaped_path, trailing_bytes)` without allocating `Vec<&str>`
/// or pulling in `core::str::from_utf8` SIMD tables.
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn escape_staged_path(mut raw: &[u8]) -> Result<(Vec<u8>, &[u8]), DocError> {
    if raw.is_empty() {
        return Err(DocError::EmptyPath);
    }
    let count = usize::from(raw[0]);
    raw = &raw[1..];
    if count == 0 {
        return Err(DocError::EmptyPath);
    }
    if count > MAX_DOC_DEPTH {
        return Err(DocError::MaxDepthExceeded);
    }
    let mut out = Vec::new();
    for idx in 0..count {
        if raw.len() < 4 {
            return Err(DocError::EmptyPath);
        }
        let slen = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        raw = &raw[4..];
        if slen > raw.len() || !is_valid_utf8(&raw[..slen]) {
            return Err(DocError::EmptyPath);
        }
        if !append_escaped_seg(&mut out, &raw[..slen], idx == 0) {
            return Err(DocError::KeyTooLarge);
        }
        raw = &raw[slen..];
    }
    out.push(0x00);
    out.push(0x00);
    if out.len() > MAX_DOC_PATH_BYTES {
        return Err(DocError::KeyTooLarge);
    }
    Ok((out, raw))
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn encode_field_key_raw(escaped_path: &[u8], kind: u8, elem: &[u8]) -> Result<Vec<u8>, DocError> {
    validate_escaped_path(escaped_path)?;
    if kind == FIELD_KIND_SET {
        if elem.len() > MAX_DOC_SET_ELEM_BYTES {
            return Err(DocError::KeyTooLarge);
        }
        if !is_valid_utf8(elem) {
            return Err(DocError::InvalidUtf8);
        }
    }
    let mut key = Vec::with_capacity(escaped_path.len() + 1 + elem.len());
    key.extend_from_slice(escaped_path);
    key.push(kind);
    key.extend_from_slice(elem);
    if key.len() > MAX_DOC_KEY_BYTES {
        return Err(DocError::KeyTooLarge);
    }
    Ok(key)
}

fn encode_lww_key(escaped_path: &[u8]) -> Result<Vec<u8>, DocError> {
    encode_field_key_raw(escaped_path, FIELD_KIND_LWW, &[])
}

fn encode_set_key_bytes(escaped_path: &[u8], elem: &[u8]) -> Result<Vec<u8>, DocError> {
    encode_field_key_raw(escaped_path, FIELD_KIND_SET, elem)
}

fn encode_set_key(escaped_path: &[u8], elem: &str) -> Result<Vec<u8>, DocError> {
    encode_set_key_bytes(escaped_path, elem.as_bytes())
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

/// Validates a canonical escaped path prefix ending in `[0x00, 0x00]` without
/// heap allocation (`0x00` is a standalone 1-byte UTF-8 scalar, so each non-NUL
/// run between escapes is validated directly in place). When `exact` is `true`,
/// trailing bytes after `[0x00, 0x00]` are rejected.
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn parse_escaped_path(bytes: &[u8], exact: bool) -> Result<usize, u8> {
    if bytes.len() < 2 {
        return Err(1);
    }
    let mut idx = 0usize;
    let mut run_start = 0usize;
    let mut seg_count = 0usize;
    let term_end = loop {
        if idx >= MAX_DOC_PATH_BYTES {
            return Err(4);
        }
        if idx >= bytes.len() {
            return Err(1);
        }
        if bytes[idx] != 0x00 {
            idx += 1;
            continue;
        }
        if !is_valid_utf8(&bytes[run_start..idx]) {
            return Err(2);
        }
        if idx + 1 >= bytes.len() {
            return Err(1);
        }
        let next = bytes[idx + 1];
        idx += 2;
        run_start = idx;
        match next {
            0xFF => {}
            0x01 => {
                seg_count += 1;
                if seg_count >= MAX_DOC_DEPTH {
                    return Err(3);
                }
            }
            0x00 => {
                seg_count += 1;
                if seg_count > MAX_DOC_DEPTH {
                    return Err(3);
                }
                break idx;
            }
            _ => return Err(1),
        }
    };
    if term_end > MAX_DOC_PATH_BYTES {
        return Err(4);
    }
    if exact && term_end != bytes.len() {
        return Err(1);
    }
    Ok(term_end)
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn validate_escaped_path(escaped: &[u8]) -> Result<(), DocError> {
    match parse_escaped_path(escaped, true) {
        Ok(_) => Ok(()),
        Err(2) => Err(DocError::InvalidUtf8),
        Err(3) => Err(DocError::MaxDepthExceeded),
        Err(4) => Err(DocError::KeyTooLarge),
        Err(_) => Err(DocError::InvalidPath),
    }
}

/// Validates and splits a `fields` key into `(escaped_path, kind, set_elem_bytes)`
/// without heap allocation.
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn decode_field_key(key: &[u8]) -> Result<(&[u8], u8, &[u8]), WireError> {
    if key.len() < 3 || key.len() > MAX_DOC_KEY_BYTES {
        return Err(WireError::InvalidData);
    }
    let term_end = parse_escaped_path(key, false).map_err(|code| {
        if code == 2 {
            WireError::InvalidUtf8
        } else {
            WireError::InvalidData
        }
    })?;
    if term_end >= key.len() {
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
            if !is_valid_utf8(rest) {
                return Err(WireError::InvalidUtf8);
            }
            Ok((escaped_path, FIELD_KIND_SET, rest))
        }
        _ => Err(WireError::InvalidData),
    }
}

/// Returns `true` iff `candidate_escaped` is a strict descendant of `target_escaped`.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn is_strict_descendant(candidate_escaped: &[u8], target_escaped: &[u8]) -> bool {
    let prefix = &target_escaped[..target_escaped.len() - 2];
    candidate_escaped.len() >= prefix.len() + 2
        && candidate_escaped.starts_with(prefix)
        && candidate_escaped[prefix.len()] == 0x00
        && candidate_escaped[prefix.len() + 1] == 0x01
}

#[cfg(not(target_arch = "wasm32"))]
fn strict_ancestor_prefixes(escaped_path: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx + 1 < escaped_path.len() {
        if escaped_path[idx] == 0x00 {
            let next = escaped_path[idx + 1];
            if next == 0x01 {
                out.push(&escaped_path[..idx]);
            } else if next == 0x00 {
                break;
            }
            idx += 2;
        } else {
            idx += 1;
        }
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn with_suffix2(prefix: &[u8], b0: u8, b1: u8) -> Vec<u8> {
    let mut v = Vec::with_capacity(prefix.len() + 2);
    v.extend_from_slice(prefix);
    v.push(b0);
    v.push(b1);
    v
}

#[cfg(not(target_arch = "wasm32"))]
fn with_suffix1(base: &[u8], b0: u8) -> Vec<u8> {
    let mut v = Vec::with_capacity(base.len() + 1);
    v.extend_from_slice(base);
    v.push(b0);
    v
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

fn push_uleb_usize(out: &mut Vec<u8>, mut n: usize) {
    loop {
        #[allow(clippy::cast_possible_truncation)]
        let mut byte = (n & 0x7F) as u8;
        n >>= 7;
        if n != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if n == 0 {
            break;
        }
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn write_escaped_segments(
    escaped: &[u8],
    out: &mut Vec<u8>,
    uleb: bool,
) -> Result<usize, WireError> {
    if escaped.len() < 2 || escaped.len() > MAX_DOC_PATH_BYTES {
        return Err(WireError::InvalidData);
    }
    let mut cur = Vec::new();
    let mut count = 0usize;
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
            0x01 | 0x00 => {
                if uleb {
                    push_uleb_usize(out, cur.len());
                } else {
                    let slen = u32::try_from(cur.len()).map_err(|_| WireError::PayloadTooLarge)?;
                    out.extend_from_slice(&slen.to_le_bytes());
                }
                out.extend_from_slice(&cur);
                cur.clear();
                count += 1;
                if next == 0x01 {
                    if count >= MAX_DOC_DEPTH {
                        return Err(WireError::InvalidData);
                    }
                } else {
                    if idx != escaped.len() {
                        return Err(WireError::InvalidData);
                    }
                    return Ok(count);
                }
            }
            _ => return Err(WireError::InvalidData),
        }
    }
    Err(WireError::InvalidData)
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn encode_wire_path(w: &mut WireWriter, escaped: &[u8]) -> Result<(), WireError> {
    let mut seg_bytes = Vec::new();
    let count = write_escaped_segments(escaped, &mut seg_bytes, true)?;
    w.write_usize(count)?;
    w.write_raw_bytes(&seg_bytes)
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn decode_wire_path(r: &mut WireReader<'_>) -> Result<Vec<u8>, WireError> {
    let path_len = r.read_len(1)?;
    if path_len == 0 || path_len > MAX_DOC_DEPTH {
        return Err(WireError::InvalidData);
    }
    let mut out = Vec::new();
    for idx in 0..path_len {
        let seg = r.read_bytes(MAX_DOC_PATH_BYTES)?;
        if !is_valid_utf8(seg) {
            return Err(WireError::InvalidUtf8);
        }
        if !append_escaped_seg(&mut out, seg, idx == 0) {
            return Err(WireError::InvalidData);
        }
    }
    out.push(0x00);
    out.push(0x00);
    if out.len() > MAX_DOC_PATH_BYTES {
        return Err(WireError::InvalidData);
    }
    Ok(out)
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn decode_wire_path_next(
    r: &mut WireReader<'_>,
    prev: Option<&[u8]>,
) -> Result<Vec<u8>, WireError> {
    let escaped = decode_wire_path(r)?;
    if let Some(p) = prev {
        if escaped.as_slice() <= p {
            return Err(WireError::InvalidData);
        }
    }
    Ok(escaped)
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
        let mut texts: Vec<(Vec<u8>, FugueDigest)> = Vec::new();
        for _ in 0..text_count {
            let escaped = decode_wire_path_next(r, texts.last().map(|(p, _)| p.as_slice()))?;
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
        let mut fields: Vec<(Vec<u8>, CausalContext, CausalContext)> = Vec::new();
        for _ in 0..field_count {
            let escaped = decode_wire_path_next(r, fields.last().map(|(p, _, _)| p.as_slice()))?;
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
        let mut sorted_peers: Vec<ReplicaId> = Vec::new();
        for peer in peers {
            if let Err(idx) = sorted_peers.binary_search(&peer) {
                sorted_peers.insert(idx, peer);
            }
        }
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
    #[cfg_attr(target_arch = "wasm32", inline(never))]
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
                    let mut st = StabilityTracker::from_sorted_peers(&self.peers);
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

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn find_text(&self, escaped_path: &[u8]) -> Result<usize, usize> {
        self.texts
            .binary_search_by(|(p, _)| p.as_slice().cmp(escaped_path))
    }

    pub(crate) fn has_text_entry(&self, escaped_path: &[u8]) -> bool {
        self.find_text(escaped_path).is_ok()
    }

    /// Returns the number of live leaf paths (LWW scalars, non-empty Sets, and
    /// live Texts with `len() > 0`).
    pub fn len(&self) -> usize {
        self.live_escaped_paths().len()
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
        self.find_text(&escaped).ok().map(|idx| &self.texts[idx].1)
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

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn live_escaped_paths(&self) -> Vec<&[u8]> {
        // Both `fields` and `texts` are already strictly sorted by escaped path.
        let mut out: Vec<&[u8]> = Vec::new();
        let mut f_iter = self.fields.raw_entries();
        let mut cur_f = f_iter.next().map(|(k, _)| field_key_path(k));
        let mut t_idx = 0usize;
        loop {
            while t_idx < self.texts.len() && self.texts[t_idx].1.is_empty() {
                t_idx += 1;
            }
            let cur_t = self.texts.get(t_idx).map(|(p, _)| p.as_slice());
            let next = match (cur_f, cur_t) {
                (Some(fp), Some(tp)) if fp > tp => {
                    t_idx += 1;
                    tp
                }
                (Some(fp), Some(tp)) => {
                    if fp == tp {
                        t_idx += 1;
                    }
                    cur_f = f_iter.next().map(|(k, _)| field_key_path(k));
                    fp
                }
                (Some(fp), None) => {
                    cur_f = f_iter.next().map(|(k, _)| field_key_path(k));
                    fp
                }
                (None, Some(tp)) => {
                    t_idx += 1;
                    tp
                }
                (None, None) => break,
            };
            if out.last().copied() != Some(next) {
                out.push(next);
            }
        }
        out
    }

    /// Writes all live leaf paths in binary `[count: u32_le] ([seg_count: u32_le]
    /// ([seg_len: u32_le][utf8])*)*` format directly into `out`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn write_live_keys_binary(&self, out: &mut Vec<u8>) -> Result<(), WireError> {
        let escaped_keys = self.live_escaped_paths();
        let total = u32::try_from(escaped_keys.len()).map_err(|_| WireError::CollectionTooLarge)?;
        out.clear();
        out.extend_from_slice(&total.to_le_bytes());
        for escaped in escaped_keys {
            let count_pos = out.len();
            out.extend_from_slice(&0u32.to_le_bytes());
            let scount = write_escaped_segments(escaped, out, false)?;
            let scount_u32 = u32::try_from(scount).map_err(|_| WireError::InvalidData)?;
            out[count_pos..count_pos + 4].copy_from_slice(&scount_u32.to_le_bytes());
        }
        Ok(())
    }

    /// Writes all live Set elements at pre-escaped path `escaped` in binary
    /// `[count: u32_le] ([elem_len: u32_le][utf8])*` format directly into `out`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn write_set_elements_escaped(
        &self,
        escaped: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), WireError> {
        if validate_escaped_path(escaped).is_err() {
            return Err(WireError::InvalidData);
        }
        out.clear();
        out.extend_from_slice(&0u32.to_le_bytes());
        let mut count = 0u32;
        for (key, _) in self.fields.raw_entries() {
            if key.len() > escaped.len()
                && key.starts_with(escaped)
                && key[escaped.len()] == FIELD_KIND_SET
            {
                let rest = &key[escaped.len() + 1..];
                let slen = u32::try_from(rest.len()).map_err(|_| WireError::PayloadTooLarge)?;
                out.extend_from_slice(&slen.to_le_bytes());
                out.extend_from_slice(rest);
                count = count.checked_add(1).ok_or(WireError::CollectionTooLarge)?;
            }
        }
        out[0..4].copy_from_slice(&count.to_le_bytes());
        Ok(())
    }

    /// Reads the winning LWW scalar payload at a pre-escaped path, if present.
    pub fn get_lww_escaped(&self, escaped: &[u8]) -> Option<&[u8]> {
        let key = encode_lww_key(escaped).ok()?;
        self.fields.get(key.as_slice()).map(Vec::as_slice)
    }

    /// Writes the visible UTF-8 text at a pre-escaped path directly into `out`.
    pub fn write_text_utf8_escaped(&self, escaped: &[u8], out: &mut Vec<u8>) -> bool {
        out.clear();
        let Ok(idx) = self.find_text(escaped) else {
            return false;
        };
        if self.texts[idx].1.is_empty() {
            return false;
        }
        self.texts[idx].1.write_utf8_to(out);
        true
    }

    /// Sets an LWW scalar at a pre-escaped path.
    pub fn put_lww_escaped(
        &mut self,
        replica: ReplicaId,
        escaped: &[u8],
        value: Vec<u8>,
        timestamp: u64,
    ) -> Result<Self, DocError> {
        if value.len() > MAX_DOC_VALUE_BYTES {
            return Err(DocError::ValueTooLarge);
        }
        let key = encode_lww_key(escaped)?;
        self.put_field(replica, escaped, key, value, timestamp, DocKind::Lww)
    }

    /// Inserts UTF-8 validated element bytes into the Set at a pre-escaped path.
    pub fn set_insert_escaped(
        &mut self,
        replica: ReplicaId,
        escaped: &[u8],
        elem: &[u8],
    ) -> Result<Self, DocError> {
        let key = encode_set_key_bytes(escaped, elem)?;
        self.put_field(replica, escaped, key, Vec::new(), 0, DocKind::Set)
    }

    /// Removes UTF-8 validated element bytes from the Set at a pre-escaped path.
    pub fn set_remove_escaped(&mut self, escaped: &[u8], elem: &[u8]) -> Result<Self, DocError> {
        let key = encode_set_key_bytes(escaped, elem)?;
        let fields_delta = self.fields.remove(key.as_slice());
        if !fields_delta.is_bottom() {
            self.state_version = self.state_version.wrapping_add(1);
        }
        Ok(Self {
            fields: fields_delta,
            texts: Vec::new(),
            state_version: 0,
        })
    }

    /// Inserts `chars` into the text field at a pre-escaped path.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn text_insert_escaped(
        &mut self,
        replica: ReplicaId,
        escaped: Vec<u8>,
        index: usize,
        chars: &[char],
    ) -> Result<Self, DocError> {
        validate_escaped_path(&escaped)?;
        let text_delta = match self.find_text(&escaped) {
            Ok(idx) => {
                if chars.is_empty() {
                    let len = self.texts[idx].1.len();
                    if index > len {
                        return Err(DocError::Fugue(FugueError::IndexOutOfBounds { index, len }));
                    }
                    return Ok(Self::bottom());
                }
                self.texts[idx].1.insert_slice(replica, index, chars)?
            }
            Err(i) => {
                if index > 0 {
                    return Err(DocError::Fugue(FugueError::IndexOutOfBounds {
                        index,
                        len: 0,
                    }));
                }
                if chars.is_empty() {
                    return Ok(Self::bottom());
                }
                let mut f = Fugue::new();
                let td = f.insert_slice(replica, 0, chars)?;
                self.texts.insert(i, (escaped.clone(), f));
                td
            }
        };
        let (fields_delta, mut text_deltas) = self.retire_conflicts(&escaped, Some(DocKind::Text));
        let insert_at = text_deltas
            .binary_search_by(|(p, _)| p.as_slice().cmp(escaped.as_slice()))
            .unwrap_or_else(|i| i);
        text_deltas.insert(insert_at, (escaped, text_delta));
        self.state_version = self.state_version.wrapping_add(1);
        Ok(Self {
            fields: fields_delta,
            texts: text_deltas,
            state_version: 0,
        })
    }

    /// Deletes the visible character at `index` in the text field at a pre-escaped path.
    pub fn text_delete_escaped(
        &mut self,
        escaped: Vec<u8>,
        index: usize,
    ) -> Result<Self, DocError> {
        validate_escaped_path(&escaped)?;
        let Ok(idx) = self.find_text(&escaped) else {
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

    /// Observed-remove deletion of a pre-escaped path and its descendants.
    pub fn remove_path_escaped(&mut self, escaped: &[u8]) -> Result<Self, DocError> {
        validate_escaped_path(escaped)?;
        let (fields_delta, text_deltas) = self.retire_conflicts(escaped, None);
        if !fields_delta.is_bottom() || !text_deltas.is_empty() {
            self.state_version = self.state_version.wrapping_add(1);
        }
        Ok(Self {
            fields: fields_delta,
            texts: text_deltas,
            state_version: 0,
        })
    }

    /// Writes all live Set elements at `path` in binary `[count: u32_le]
    /// ([elem_len: u32_le][utf8])*` format directly into `out`.
    pub fn write_set_elements_binary(
        &self,
        path: &[&str],
        out: &mut Vec<u8>,
    ) -> Result<(), WireError> {
        let Ok(escaped) = encode_path(path) else {
            out.clear();
            out.extend_from_slice(&0u32.to_le_bytes());
            return Ok(());
        };
        self.write_set_elements_escaped(&escaped, out)
    }

    /// Returns all live leaf paths in canonical ascending escaped-path order.
    ///
    /// Deleted or pruned text shells with `len() == 0` are excluded.
    pub fn live_keys(&self) -> Vec<Vec<String>> {
        self.live_escaped_paths()
            .into_iter()
            .filter_map(|p| decode_path_segments(p).ok())
            .collect()
    }

    /// Reads the winning LWW scalar payload at `path`, if present.
    pub fn get_lww(&self, path: &[&str]) -> Option<&[u8]> {
        let escaped = encode_path(path).ok()?;
        self.get_lww_escaped(&escaped)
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
        self.fields.contains_key(key.as_slice())
    }

    /// Writes the visible UTF-8 text at `path` directly into `out` without
    /// allocating an intermediate `String`, returning `true` iff a non-empty
    /// text exists at `path`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn write_text_utf8(&self, path: &[&str], out: &mut Vec<u8>) -> bool {
        out.clear();
        let Some(fugue) = self.text_entry(path) else {
            return false;
        };
        if fugue.is_empty() {
            return false;
        }
        fugue.write_utf8_to(out);
        true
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
    ///   prefix of `escaped_path`.
    #[cfg(target_arch = "wasm32")]
    #[inline(never)]
    fn retire_conflicts(
        &mut self,
        escaped_path: &[u8],
        keep_kind: Option<DocKind>,
    ) -> (LwwMap<Vec<u8>, Vec<u8>>, TextEntries) {
        let fields_retire = self.fields.remove_where(&mut |key| {
            let kp = field_key_path(key);
            if is_strict_descendant(kp, escaped_path) {
                return true;
            }
            if keep_kind.is_some() && is_strict_descendant(escaped_path, kp) {
                return true;
            }
            if kp == escaped_path {
                let kind = field_key_kind(key);
                return match keep_kind {
                    Some(DocKind::Lww) => kind != FIELD_KIND_LWW,
                    Some(DocKind::Set) => kind != FIELD_KIND_SET,
                    Some(DocKind::Text | DocKind::Map) | None => true,
                };
            }
            false
        });

        let mut text_deltas: Vec<(Vec<u8>, Fugue<char>)> = Vec::new();
        for (tp, fugue) in &mut self.texts {
            let same = tp.as_slice() == escaped_path;
            let should_clear = is_strict_descendant(tp, escaped_path)
                || (keep_kind.is_some() && is_strict_descendant(escaped_path, tp))
                || (same && keep_kind != Some(DocKind::Text));
            if should_clear {
                let d = fugue.clear();
                if !d.is_bottom() {
                    text_deltas.push((tp.clone(), d));
                }
            }
        }
        (fields_retire, text_deltas)
    }

    /// Native `O(depth * log n + m log n)` range-indexed conflict retirement
    /// over `BTreeMap`-backed `fields` and sorted `texts`.
    #[cfg(not(target_arch = "wasm32"))]
    fn retire_conflicts(
        &mut self,
        escaped_path: &[u8],
        keep_kind: Option<DocKind>,
    ) -> (LwwMap<Vec<u8>, Vec<u8>>, TextEntries) {
        let prefix = &escaped_path[..escaped_path.len() - 2];
        let desc_lo = with_suffix2(prefix, 0x00, 0x01);
        let sub_hi = with_suffix2(prefix, 0x00, 0x02);
        let ancestors = if keep_kind.is_some() {
            strict_ancestor_prefixes(escaped_path)
        } else {
            Vec::new()
        };

        let mut ranges: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(ancestors.len() + 2);
        for &anc in &ancestors {
            ranges.push((with_suffix2(anc, 0x00, 0x00), with_suffix2(anc, 0x00, 0x01)));
        }
        match keep_kind {
            Some(DocKind::Lww) => {
                ranges.push((with_suffix1(escaped_path, FIELD_KIND_SET), sub_hi.clone()));
            }
            Some(DocKind::Set) => {
                ranges.push((
                    with_suffix1(escaped_path, FIELD_KIND_LWW),
                    with_suffix1(escaped_path, FIELD_KIND_SET),
                ));
                ranges.push((desc_lo.clone(), sub_hi.clone()));
            }
            Some(DocKind::Text | DocKind::Map) | None => {
                ranges.push((escaped_path.to_vec(), sub_hi.clone()));
            }
        }
        let fields_retire = self.fields.remove_byte_ranges(&ranges);

        let mut text_deltas: Vec<(Vec<u8>, Fugue<char>)> = Vec::new();
        if !self.texts.is_empty() {
            for &anc in &ancestors {
                let anc_path = with_suffix2(anc, 0x00, 0x00);
                if let Ok(idx) = self.find_text(&anc_path) {
                    let d = self.texts[idx].1.clear();
                    if !d.is_bottom() {
                        text_deltas.push((anc_path, d));
                    }
                }
            }
            let text_lo = if keep_kind == Some(DocKind::Text) {
                desc_lo.as_slice()
            } else {
                escaped_path
            };
            let start = self.texts.partition_point(|(p, _)| p.as_slice() < text_lo);
            let end = self
                .texts
                .partition_point(|(p, _)| p.as_slice() < sub_hi.as_slice());
            for (tp, fugue) in &mut self.texts[start..end] {
                let d = fugue.clear();
                if !d.is_bottom() {
                    text_deltas.push((tp.clone(), d));
                }
            }
        }
        (fields_retire, text_deltas)
    }

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn put_field(
        &mut self,
        replica: ReplicaId,
        escaped: &[u8],
        key: Vec<u8>,
        value: Vec<u8>,
        timestamp: u64,
        keep_kind: DocKind,
    ) -> Result<Self, DocError> {
        if self.fields.context().max_seq(replica) == u64::MAX {
            return Err(DocError::Context(ContextError::SequenceOverflow(replica)));
        }
        let (mut fields_delta, text_deltas) = self.retire_conflicts(escaped, Some(keep_kind));
        let put_delta = self.fields.put(replica, key, value, timestamp)?;
        fields_delta.join(&put_delta);
        self.state_version = self.state_version.wrapping_add(1);
        Ok(Self {
            fields: fields_delta,
            texts: text_deltas,
            state_version: 0,
        })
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
        let escaped = encode_path(path)?;
        self.put_lww_escaped(replica, &escaped, value, timestamp)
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
        self.set_insert_escaped(replica, &escaped, elem.as_bytes())
    }

    /// Removes `elem` from the Set at `path`, returning the minimal delta.
    pub fn set_remove(&mut self, path: &[&str], elem: &str) -> Result<Self, DocError> {
        let escaped = encode_path(path)?;
        self.set_remove_escaped(&escaped, elem.as_bytes())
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
        self.text_insert_escaped(replica, escaped, index, chars)
    }

    /// Deletes the visible character at `index` in the text field at `path`.
    pub fn text_delete(&mut self, path: &[&str], index: usize) -> Result<Self, DocError> {
        let escaped = encode_path(path)?;
        self.text_delete_escaped(escaped, index)
    }

    /// Observed-remove deletion of `path` and every locally observed descendant
    /// subtree under `path` in `O(n log n)` worst case.
    pub fn remove_path(&mut self, path: &[&str]) -> Result<Self, DocError> {
        let escaped = encode_path(path)?;
        self.remove_path_escaped(&escaped)
    }

    /// Streams a deterministic [`DocStabilityReport`] directly to wire bytes
    /// without cloning intermediate contexts.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn encode_stability_report_to_vec(&self, replica: ReplicaId) -> Result<Vec<u8>, WireError> {
        let mut with_tomb = 0usize;
        for (_, f) in &self.texts {
            if f.tombstone_count() > 0 {
                with_tomb += 1;
            }
        }
        let mut tomb_quota = with_tomb.min(MAX_DOC_TEXT_FIELDS);
        let mut clean_quota = MAX_DOC_TEXT_FIELDS.saturating_sub(tomb_quota);
        let count = self.texts.len().min(MAX_DOC_TEXT_FIELDS);
        let mut w = WireWriter::begin(WireTag::DocStabilityReport)?;
        w.write_u64(replica)?;
        w.write_usize(count)?;
        for (p, f) in &self.texts {
            let quota = if f.tombstone_count() > 0 {
                &mut tomb_quota
            } else {
                &mut clean_quota
            };
            if *quota > 0 {
                *quota -= 1;
                encode_wire_path(&mut w, p)?;
                f.context().encode_body(&mut w)?;
                f.deleted_context().encode_body(&mut w)?;
            }
        }
        Ok(w.into_bytes())
    }

    /// Streams this document's [`DocDigest`] (optionally restricted to `buckets`
    /// at `depth`) directly to wire bytes in a single pass.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn encode_digest_to_vec(&self, filter: Option<(u8, &[u16])>) -> Result<Vec<u8>, WireError> {
        let mut w = WireWriter::begin(WireTag::DocDigest)?;
        let live = self.fields.live_context();
        for ctx in [self.fields.context(), &live] {
            if let Some((depth, buckets)) = filter {
                ctx.filter_buckets(depth, buckets).encode_body(&mut w)?;
            } else {
                ctx.encode_body(&mut w)?;
            }
        }
        let mut w_entries = WireWriter::new();
        let mut count = 0usize;
        for (p, f) in &self.texts {
            let mut fd = f.digest();
            if let Some((depth, buckets)) = filter {
                fd = Fugue::<char>::filter_digest_buckets(&fd, depth, buckets);
            }
            if !fd.is_empty() {
                encode_wire_path(&mut w_entries, p)?;
                fd.encode_body_framed(&mut w_entries)?;
                count += 1;
            }
        }
        w.write_usize(count)?;
        w.write_raw_bytes(&w_entries.into_bytes())?;
        Ok(w.into_bytes())
    }

    /// Reconstructs a peer's full [`DocDigest`] by combining `self` outside
    /// `buckets` with `peer_slice` inside `buckets` in one linear two-pointer pass.
    #[allow(clippy::needless_pass_by_value)]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn reconstruct_peer_digest(
        &self,
        depth: u8,
        buckets: &[u16],
        peer_slice: DocDigest,
    ) -> DocDigest {
        let fields = CausalDigest {
            ctx: self
                .fields
                .context()
                .exclude_buckets(depth, buckets)
                .union(&peer_slice.fields.ctx),
            live: self
                .fields
                .live_context()
                .exclude_buckets(depth, buckets)
                .union(&peer_slice.fields.live),
        };
        let p = &peer_slice.texts;
        let s = &self.texts;
        let mut texts = Vec::new();
        let (mut ip, mut is) = (0usize, 0usize);
        while ip < p.len() || is < s.len() {
            let ord = if is >= s.len() {
                Ordering::Less
            } else if ip >= p.len() {
                Ordering::Greater
            } else {
                p[ip].0.cmp(&s[is].0)
            };
            let (key, opt_p, opt_s) = match ord {
                Ordering::Less => {
                    let r = (&p[ip].0, Some(&p[ip].1), None);
                    ip += 1;
                    r
                }
                Ordering::Greater => {
                    let r = (&s[is].0, None, Some(&s[is].1));
                    is += 1;
                    r
                }
                Ordering::Equal => {
                    let r = (&p[ip].0, Some(&p[ip].1), Some(&s[is].1));
                    ip += 1;
                    is += 1;
                    r
                }
            };
            let val = if let Some(sf) = opt_s {
                let ex = Fugue::<char>::exclude_digest_buckets(&sf.digest(), depth, buckets);
                if let Some(pf) = opt_p {
                    Fugue::<char>::union_digests(pf, &ex)
                } else {
                    ex
                }
            } else if let Some(pf) = opt_p {
                pf.clone()
            } else {
                continue;
            };
            if !val.is_empty() {
                texts.push((key.clone(), val));
            }
        }
        DocDigest { fields, texts }
    }

    /// Builds the normative `DocMap` Merkle tree directly from `self` without
    /// cloning an intermediate `DocDigest`.
    #[cfg(target_arch = "wasm32")]
    #[inline(never)]
    pub fn merkle_tree_direct(&self, depth: u8) -> Result<ContextMerkle, SyncError> {
        if depth == 0 || depth > MAX_MERKLE_DEPTH {
            return Err(SyncError::InvalidDepth);
        }
        let leaf_count = 1usize << depth;
        let leaf_offset = leaf_count - 1;
        let mut nodes = vec![[0u8; 32]; leaf_offset + leaf_count];
        let fields_live = self.fields.live_context();
        for b in 0..leaf_count {
            #[allow(clippy::cast_possible_truncation)]
            let b16 = b as u16;
            let mut h = Sha256::new();
            h.update(DOC_LEAF_DOMAIN);
            h.update(&[WireTag::DocMap as u8, depth]);
            h.update(&b16.to_le_bytes());
            h.update_ranges_for_bucket(self.fields.context().ranges(), depth, b16);
            h.update_ranges_for_bucket(fields_live.ranges(), depth, b16);

            let mut active_count = 0usize;
            for (_, f) in &self.texts {
                if fugue_has_bucket(f, depth, b16) {
                    active_count += 1;
                }
            }
            h.update_uleb_usize(active_count);
            for (escaped_path, f) in &self.texts {
                if !fugue_has_bucket(f, depth, b16) {
                    continue;
                }
                let orphans = f.orphan_context();
                let mut wp = WireWriter::new();
                encode_wire_path(&mut wp, escaped_path)?;
                h.update(&wp.into_bytes());
                for ctx in [
                    f.context(),
                    f.deleted_context(),
                    f.pruned_context(),
                    f.cleared_ro_context(),
                    &orphans,
                ] {
                    h.update_ranges_for_bucket(ctx.ranges(), depth, b16);
                }
            }
            nodes[leaf_offset + b] = h.finalize();
        }
        Ok(ContextMerkle::finish_internal_nodes(depth, nodes))
    }

    /// Produces a deterministic [`DocStabilityReport`] for 2-round tombstone GC
    /// gossip across text fields.
    ///
    /// If the document holds more than [`MAX_DOC_TEXT_FIELDS`] non-bottom texts,
    /// selects deterministically by prioritizing entries with tombstones
    /// (`(tombstone_count() == 0, canonical_path)`) up to [`MAX_DOC_TEXT_FIELDS`],
    /// then sorts selected entries in canonical path order.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn stability_report(&self, replica: ReplicaId) -> DocStabilityReport {
        // `self.texts` is already in strictly ascending canonical escaped-path order.
        // Selecting up to `MAX_DOC_TEXT_FIELDS` prioritizing tombstoned entries
        // preserves canonical order in a single linear pass with zero sorting.
        let with_tomb = self
            .texts
            .iter()
            .filter(|(_, f)| f.tombstone_count() > 0)
            .count();
        let mut tomb_quota = with_tomb.min(MAX_DOC_TEXT_FIELDS);
        let mut clean_quota = MAX_DOC_TEXT_FIELDS.saturating_sub(tomb_quota);
        let mut fields = Vec::with_capacity(self.texts.len().min(MAX_DOC_TEXT_FIELDS));
        for (p, f) in &self.texts {
            let take = if f.tombstone_count() > 0 {
                if tomb_quota > 0 {
                    tomb_quota -= 1;
                    true
                } else {
                    false
                }
            } else if clean_quota > 0 {
                clean_quota -= 1;
                true
            } else {
                false
            };
            if take {
                fields.push((p.clone(), f.context().clone(), f.deleted_context().clone()));
            }
        }
        DocStabilityReport { replica, fields }
    }

    /// Runs decentralized 2-round causal tombstone compaction across all tracked
    /// text fields in `O(n log n)`, returning the minimal GC delta.
    #[must_use]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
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
        let weight_fn: fn(&Vec<u8>, &LwwValue<Vec<u8>>) -> usize = byte_map_wire_weight;
        let (fields_delta, fields_complete) =
            self.fields
                .delta_since_bounded(&peer.fields, budget, weight_fn);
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
            fields_delta
                .len()
                .saturating_mul(SYNC_DOT_ITEM_OVERHEAD)
                .max(SYNC_DOT_ITEM_OVERHEAD)
        };
        let mut complete = true;
        let mut delta_texts: Vec<(Vec<u8>, Fugue<char>)> = Vec::new();
        let empty_fd = FugueDigest::default();
        let fugue_weight_fn: fn(&FugueNode<char>) -> usize = fugue_char_wire_weight;

        for (tp, fugue) in &self.texts {
            let peer_fd = peer.text_digest(tp).unwrap_or(&empty_fd);
            let remaining = budget.saturating_sub(used);
            let text_budget = remaining.max(SYNC_FUGUE_NODE_WEIGHT);
            let (td, t_complete) = fugue.delta_since_bounded(peer_fd, text_budget, fugue_weight_fn);
            if td.is_bottom() && t_complete {
                continue;
            }
            if used > 0 && remaining < SYNC_FUGUE_NODE_WEIGHT.saturating_add(tp.len()) {
                complete = false;
                break;
            }
            if !td.is_bottom() {
                let td_w = td
                    .node_count()
                    .saturating_mul(SYNC_FUGUE_NODE_WEIGHT)
                    .max(CausalContext::MAX_INTERVAL_WIRE_BYTES);
                used = used.saturating_add(td_w).saturating_add(tp.len());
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

        #[cfg(target_arch = "wasm32")]
        if !other.texts.is_empty() {
            let a = &self.texts;
            let b = &other.texts;
            let mut merged = Vec::new();
            let (mut ia, mut ib) = (0usize, 0usize);
            while ia < a.len() || ib < b.len() {
                let ord = if ib >= b.len() {
                    Ordering::Less
                } else if ia >= a.len() {
                    Ordering::Greater
                } else {
                    a[ia].0.cmp(&b[ib].0)
                };
                let (key, opt_a, opt_b) = match ord {
                    Ordering::Less => {
                        let r = (&a[ia].0, Some(&a[ia].1), None);
                        ia += 1;
                        r
                    }
                    Ordering::Greater => {
                        let r = (&b[ib].0, None, Some(&b[ib].1));
                        ib += 1;
                        r
                    }
                    Ordering::Equal => {
                        let r = (&a[ia].0, Some(&a[ia].1), Some(&b[ib].1));
                        ia += 1;
                        ib += 1;
                        r
                    }
                };
                let Some(base) = opt_a.or(opt_b) else {
                    continue;
                };
                let mut f = base.clone();
                if let (Some(_), Some(fb)) = (opt_a, opt_b) {
                    f.join(fb);
                }
                if !f.is_bottom() {
                    merged.push((key.clone(), f));
                }
            }
            self.texts = merged;
        }

        #[cfg(not(target_arch = "wasm32"))]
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
        let mut texts = Vec::new();
        for (p, f) in &self.texts {
            let fd = f.digest();
            if !fd.is_empty() {
                texts.push((p.clone(), fd));
            }
        }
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
        let mut texts: Vec<(Vec<u8>, Fugue<char>)> = Vec::new();
        for _ in 0..text_count {
            let escaped = decode_wire_path_next(r, texts.last().map(|(p, _)| p.as_slice()))?;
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
#[allow(clippy::too_many_lines)]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn build_doc_merkle(depth: u8, digest: &DocDigest) -> Result<ContextMerkle, SyncError> {
    if depth == 0 || depth > MAX_MERKLE_DEPTH {
        return Err(SyncError::InvalidDepth);
    }
    let leaf_count = 1usize << depth;

    #[cfg(target_arch = "wasm32")]
    {
        let leaf_offset = leaf_count - 1;
        let mut nodes = vec![[0u8; 32]; leaf_offset + leaf_count];
        for b in 0..leaf_count {
            #[allow(clippy::cast_possible_truncation)]
            let b16 = b as u16;
            let mut h = Sha256::new();
            h.update(DOC_LEAF_DOMAIN);
            h.update(&[WireTag::DocMap as u8, depth]);
            h.update(&b16.to_le_bytes());
            h.update_ranges_for_bucket(digest.fields.ctx.ranges(), depth, b16);
            h.update_ranges_for_bucket(digest.fields.live.ranges(), depth, b16);

            let mut active_count = 0usize;
            for (_, fd) in &digest.texts {
                if fugue_digest_has_bucket(fd, depth, b16) {
                    active_count += 1;
                }
            }
            h.update_uleb_usize(active_count);
            for (escaped_path, fd) in &digest.texts {
                if !fugue_digest_has_bucket(fd, depth, b16) {
                    continue;
                }
                let mut wp = WireWriter::new();
                encode_wire_path(&mut wp, escaped_path)?;
                h.update(&wp.into_bytes());
                for ctx in [
                    &fd.ctx,
                    &fd.deleted,
                    &fd.pruned,
                    &fd.cleared_ro,
                    &fd.orphans,
                ] {
                    h.update_ranges_for_bucket(ctx.ranges(), depth, b16);
                }
            }
            nodes[leaf_offset + b] = h.finalize();
        }
        Ok(ContextMerkle::finish_internal_nodes(depth, nodes))
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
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
}

#[cfg(target_arch = "wasm32")]
fn fugue_ctxs_have_bucket(ctxs: &[&CausalContext], depth: u8, bucket: u16) -> bool {
    for ctx in ctxs {
        for &(r, _, _) in ctx.ranges() {
            if bucket_of(r, depth) == bucket {
                return true;
            }
        }
    }
    false
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
fn fugue_has_bucket(f: &Fugue<char>, depth: u8, bucket: u16) -> bool {
    fugue_ctxs_have_bucket(
        &[f.context(), f.deleted_context(), f.cleared_ro_context()],
        depth,
        bucket,
    )
}

#[cfg(target_arch = "wasm32")]
fn fugue_digest_has_bucket(fd: &FugueDigest, depth: u8, bucket: u16) -> bool {
    fugue_ctxs_have_bucket(&[&fd.ctx, &fd.deleted, &fd.cleared_ro], depth, bucket)
}

#[cfg(not(target_arch = "wasm32"))]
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

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn select_doc_digest_buckets(
    digest: &DocDigest,
    depth: u8,
    buckets: &[u16],
    exclude: bool,
) -> DocDigest {
    let fields = CausalDigest {
        ctx: digest.fields.ctx.select_buckets(depth, buckets, exclude),
        live: digest.fields.live.select_buckets(depth, buckets, exclude),
    };
    let mut texts = Vec::new();
    for (p, fd) in &digest.texts {
        let sub = if exclude {
            Fugue::<char>::exclude_digest_buckets(fd, depth, buckets)
        } else {
            Fugue::<char>::filter_digest_buckets(fd, depth, buckets)
        };
        if !sub.is_empty() {
            texts.push((p.clone(), sub));
        }
    }
    DocDigest { fields, texts }
}

impl SyncableCrdt for DocMap {
    fn state_version(&self) -> u64 {
        Self::state_version(self)
    }

    fn merkle_tree(&self, depth: u8) -> Result<ContextMerkle, SyncError> {
        #[cfg(target_arch = "wasm32")]
        {
            self.merkle_tree_direct(depth)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            build_doc_merkle(depth, &self.digest())
        }
    }

    fn merkle_of_digest(depth: u8, digest: &DocDigest) -> Result<ContextMerkle, SyncError> {
        build_doc_merkle(depth, digest)
    }

    fn filter_digest_buckets(digest: &DocDigest, depth: u8, buckets: &[u16]) -> DocDigest {
        select_doc_digest_buckets(digest, depth, buckets, false)
    }

    fn exclude_digest_buckets(digest: &DocDigest, depth: u8, buckets: &[u16]) -> DocDigest {
        select_doc_digest_buckets(digest, depth, buckets, true)
    }

    fn union_digests(a: &DocDigest, b: &DocDigest) -> DocDigest {
        let fields = CausalDigest {
            ctx: a.fields.ctx.union(&b.fields.ctx),
            live: a.fields.live.union(&b.fields.live),
        };
        let mut texts: Vec<(Vec<u8>, FugueDigest)> =
            Vec::with_capacity(a.texts.len().max(b.texts.len()));
        let (mut ia, mut ib) = (0usize, 0usize);
        loop {
            let ord = match (a.texts.get(ia), b.texts.get(ib)) {
                (Some((pa, _)), Some((pb, _))) => pa.as_slice().cmp(pb.as_slice()),
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (None, None) => break,
            };
            match ord {
                Ordering::Less => {
                    let (pa, fa) = &a.texts[ia];
                    if !fa.is_empty() {
                        texts.push((pa.clone(), fa.clone()));
                    }
                    ia += 1;
                }
                Ordering::Greater => {
                    let (pb, fb) = &b.texts[ib];
                    if !fb.is_empty() {
                        texts.push((pb.clone(), fb.clone()));
                    }
                    ib += 1;
                }
                Ordering::Equal => {
                    let (pa, fa) = &a.texts[ia];
                    let u = Fugue::<char>::union_digests(fa, &b.texts[ib].1);
                    if !u.is_empty() {
                        texts.push((pa.clone(), u));
                    }
                    ia += 1;
                    ib += 1;
                }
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
