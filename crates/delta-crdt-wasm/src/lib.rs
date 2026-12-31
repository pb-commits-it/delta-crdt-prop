//! Compact (`< 60 KiB`) and full (`--features full`) zero-dependency
//! WebAssembly C-ABI bindings for `delta-crdt`.
//!
//! Safety architecture:
//! - Owned Rust-side staging buffers (`input_buf` and `result_buf`) eliminate
//!   JS-driven raw `dealloc(ptr, len)` and `from_raw_parts(js_ptr, js_len)` UB.
//! - Zero `static mut`: global runtime state uses a re-entrancy-guarded
//!   `UnsafeCell` on single-threaded `wasm32` and a `std::sync::Mutex` on host.
//! - Generational typed handles (`(gen: 19 bits, slot: 12 bits)`) detect
//!   use-after-free and wrong-kind handles deterministically: a slot whose
//!   generation is exhausted is retired forever instead of wrapping around.
//! - Resource limits: staged inputs are capped at [`MAX_WASM_INPUT_BYTES`] and
//!   every state-touching call first checks that the heap has room for the
//!   worst-case decode expansion of its input plus scratch proportional to
//!   the live state (`3x` for growing calls, `1.5x` for reads and deletions)
//!   (returning `ERR_RESOURCE_LIMIT` instead of trapping on allocation failure).
//! - A trap (for example an allocation failure that slipped past the limits)
//!   leaves the instance poisoned: every later call returns
//!   `ERR_INSTANCE_POISONED` and the embedder must re-instantiate.
//! - `AwOrSet`, `MvRegister`, and `LwwMap` share one unified causal `DotMap`
//!   representation over UTF-8-validated `Vec<u8>` keys/values while producing
//!   100% bit-for-bit identical `DCRD` v1 wire messages to native Rust types.

#![cfg_attr(target_arch = "wasm32", no_std)]
#![allow(clippy::cast_possible_truncation)]

extern crate alloc;

#[cfg(any(target_arch = "wasm32", test))]
mod alloc_wasm;

use alloc::vec::Vec;

use delta_crdt::doc::{byte_map_wire_weight, fugue_char_wire_weight};
use delta_crdt::wire::is_valid_utf8;
use delta_crdt::{
    CausalContext, CausalDigest, ContextError, ContextMerkle, DeltaCrdt, Dot, Fugue, FugueDigest,
    FugueError, FugueNode, JoinSemilattice, LwwMap, LwwValue, StabilityReport, StabilityTracker,
    SyncableCrdt, WireDecode, WireEncode, WireError, WireReader, WireTag, WireWriter,
};

#[cfg(feature = "doc")]
use delta_crdt::doc::escape_staged_path;
#[cfg(feature = "storage")]
use delta_crdt::{
    DELTA_LOG_FRAME_HEADER_LEN, DELTA_LOG_FRAME_TRAILER_LEN, DELTA_LOG_HEADER_LEN, DeltaLog,
    SNAPSHOT_HEADER_LEN, Snapshot, StorageError, StorageLimits,
};
#[cfg(feature = "doc")]
use delta_crdt::{DocDigest, DocError, DocMap, DocStabilityReport, DocStabilityTracker};

const MAX_HANDLES: usize = 4096;
const MAX_STABILITY_PEERS: usize = 4096;

const KIND_AWORSET: u32 = 1;
const KIND_MVREG: u32 = 2;
const KIND_LWWMAP: u32 = 3;
const KIND_FUGUE: u32 = 4;
const KIND_DOCMAP: u32 = 5;

const CAP_MERKLE: i32 = 1;
const CAP_SYNC_SLICE: i32 = 2;
const CAP_DOC: i32 = 4;
const CAP_STORAGE: i32 = 8;

const OP_CAPABILITIES: u32 = 0;
const OP_CREATE: u32 = 1;
const OP_FREE: u32 = 2;
const OP_ENCODE: u32 = 3;
const OP_APPLY_DELTA: u32 = 4;
const OP_DIGEST: u32 = 5;
const OP_DELTA_SINCE: u32 = 6;
const OP_LEN: u32 = 7;
const OP_TOMBSTONE_COUNT: u32 = 8;
const OP_MERKLE_DIGEST: u32 = 9;

const OP_AWORSET_INSERT: u32 = 10;
const OP_AWORSET_REMOVE: u32 = 11;
const OP_AWORSET_CONTAINS: u32 = 12;
const OP_AWORSET_ELEMENTS: u32 = 13;
const OP_DIGEST_BUCKETS: u32 = 14;
const OP_DELTA_SINCE_BUCKETS: u32 = 15;

const OP_MVREG_WRITE: u32 = 20;
const OP_MVREG_CLEAR: u32 = 21;
const OP_MVREG_VALUES: u32 = 22;

const OP_LWWMAP_PUT: u32 = 30;
const OP_LWWMAP_REMOVE: u32 = 31;
const OP_LWWMAP_GET: u32 = 32;
const OP_LWWMAP_ENTRIES: u32 = 33;

const OP_FUGUE_INSERT_CHAR: u32 = 40;
const OP_FUGUE_DELETE: u32 = 41;
const OP_FUGUE_TO_TEXT: u32 = 42;
const OP_FUGUE_NODE_COUNT: u32 = 43;
const OP_FUGUE_STABILITY_REPORT: u32 = 44;
const OP_FUGUE_COMPACT_TOMBSTONES: u32 = 45;
const OP_FUGUE_INSERT_TEXT: u32 = 46;

const OP_STABILITY_CREATE: u32 = 50;
const OP_STABILITY_OBSERVE: u32 = 51;
const OP_DOC_STABILITY_CREATE: u32 = 52;
const OP_DOC_STABILITY_OBSERVE: u32 = 53;

const OP_DOC_PUT_LWW: u32 = 60;
const OP_DOC_GET_LWW: u32 = 61;
const OP_DOC_SET_INSERT: u32 = 62;
const OP_DOC_SET_REMOVE: u32 = 63;
const OP_DOC_SET_ELEMENTS: u32 = 64;
const OP_DOC_TEXT_INSERT: u32 = 65;
const OP_DOC_TEXT_DELETE: u32 = 66;
const OP_DOC_TEXT_STRING: u32 = 67;
const OP_DOC_REMOVE_PATH: u32 = 68;
const OP_DOC_LIVE_KEYS: u32 = 69;
const OP_DOC_STABILITY_REPORT: u32 = 70;
const OP_DOC_COMPACT: u32 = 71;

const OP_SNAPSHOT_ENCODE: u32 = 80;
#[cfg(feature = "storage")]
const OP_SNAPSHOT_RESTORE: u32 = 81;
const OP_DELTALOG_INIT: u32 = 82;
const OP_DELTALOG_APPEND: u32 = 83;
#[cfg(feature = "storage")]
const OP_DELTALOG_REPLAY: u32 = 84;
const OP_DELTALOG_REPLAY_SEGMENT: u32 = 85;

const OK: i32 = 0;
const ERR_INVALID_HANDLE: i32 = -1;
const ERR_HANDLE_LIMIT: i32 = -2;
/// A previous call trapped mid-flight; the instance must be discarded.
const ERR_INSTANCE_POISONED: i32 = -3;
const ERR_INVALID_INPUT: i32 = -4;
const ERR_WIRE_DECODE: i32 = -5;
const ERR_WIRE_ENCODE: i32 = -6;
const ERR_SEQ_OVERFLOW: i32 = -7;
const ERR_INDEX_OUT_OF_BOUNDS: i32 = -8;
const ERR_ALLOC_FAILED: i32 = -9;
/// Input too large, or not enough heap headroom to process it safely.
const ERR_RESOURCE_LIMIT: i32 = -10;
/// Opcode requires a feature not compiled into this WASM artifact.
const ERR_UNSUPPORTED_FEATURE: i32 = -11;

/// Largest delta / value input accepted by any call (1 MiB).
pub const MAX_WASM_INPUT_BYTES: usize = 1024 * 1024;
/// Largest staged input overall: digests and stability reports (contexts
/// only, so they decode compactly) may be up to 8 MiB.
pub const MAX_STAGED_INPUT_BYTES: usize = 8 * 1024 * 1024;
/// Decode expansion of a context-only input (digest, stability report).
const CONTEXT_EXPANSION: usize = 6;
/// Peak heap per input byte of a text insert (each byte may become one node
/// plus its delta copy, ordering caches and encoding).
const TEXT_INSERT_EXPANSION: usize = 384;
/// Largest input for a local insert / put / write, leaving room for the
/// delta's header, contexts and dot so a single-value delta always fits a
/// peer's input cap.
const MAX_LOCAL_INPUT_BYTES: usize = MAX_WASM_INPUT_BYTES - 64 * 1024;
/// Largest byte budget of one bounded `delta_since` chunk.
const MAX_CHUNK_BYTES: usize = MAX_WASM_INPUT_BYTES - 64 * 1024;
/// Smallest chunk budget tried before giving up on fitting the input cap.
const MIN_CHUNK_BYTES: usize = 1024;
/// Transient heap per chunk byte (selected clones, delta rebuild, encoding).
const CHUNK_EXPANSION: usize = 8;
/// Assumed worst-case in-memory bytes per input byte while decoding and
/// joining (measured peaks reach ~30x; the extra margin covers minimal-size
/// dot-store entries).
const DECODE_EXPANSION: usize = 48;
/// Generation counter width; `slot` uses the low 12 bits of a handle.
const MAX_GENERATION: u32 = (1 << 19) - 1;
const SLOT_BITS: u32 = 12;

/// Largest `DeltaLog` record delta accepted by the WASM C-ABI (`1,048,491 B`),
/// ensuring every appended frame fits inside a single `1 MiB` replay segment
/// (`32 B prev_hash + 21 B frame header + delta + 32 B chain hash <= 1 MiB`).
#[cfg(feature = "storage")]
pub const MAX_WASM_DELTALOG_RECORD_BYTES: usize =
    MAX_WASM_INPUT_BYTES - 32 - DELTA_LOG_FRAME_HEADER_LEN - DELTA_LOG_FRAME_TRAILER_LEN;

#[cfg(feature = "storage")]
const WASM_STORAGE_LIMITS: StorageLimits = StorageLimits {
    max_snapshot_bytes: MAX_WASM_INPUT_BYTES,
    max_log_bytes: MAX_WASM_INPUT_BYTES,
    max_log_records: 65_536,
    max_record_bytes: MAX_WASM_DELTALOG_RECORD_BYTES,
};

type ByteMap = LwwMap<Vec<u8>, Vec<u8>>;
type ByteEntries = Vec<(Vec<u8>, Vec<(Dot, LwwValue<Vec<u8>>)>)>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum DotMapKind {
    AwOrSet,
    MvReg,
    LwwMap,
}

impl DotMapKind {
    const fn wire_tag(self) -> WireTag {
        match self {
            Self::AwOrSet => WireTag::AwOrSet,
            Self::MvReg => WireTag::MvRegister,
            Self::LwwMap => WireTag::LwwMap,
        }
    }
}

enum Entry {
    DotMap(DotMapKind, ByteMap),
    Fugue(Fugue<char>),
    Stability(StabilityTracker),
    #[cfg(feature = "doc")]
    DocMap(DocMap),
    #[cfg(feature = "doc")]
    DocStability(DocStabilityTracker),
}

struct Slot {
    /// `1..=MAX_GENERATION`, or `0` once the slot is retired.
    generation: u32,
    entry: Option<Entry>,
}

struct Runtime {
    slots: Vec<Slot>,
    input_buf: Vec<u8>,
    result_buf: Vec<u8>,
    last_error: i32,
}

impl Runtime {
    const fn new() -> Self {
        Self {
            slots: Vec::new(),
            input_buf: Vec::new(),
            result_buf: Vec::new(),
            last_error: OK,
        }
    }

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn alloc_handle(&mut self, entry: Entry) -> i32 {
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.entry.is_none() && slot.generation != 0 {
                slot.entry = Some(entry);
                return pack_handle(slot.generation, idx);
            }
        }
        if self.slots.len() >= MAX_HANDLES {
            return ERR_HANDLE_LIMIT;
        }
        let idx = self.slots.len();
        self.slots.push(Slot {
            generation: 1,
            entry: Some(entry),
        });
        pack_handle(1, idx)
    }

    fn free_handle(&mut self, handle: u32) -> i32 {
        let Ok((generation, idx)) = unpack_handle(handle) else {
            return ERR_INVALID_HANDLE;
        };
        let Some(slot) = self.slots.get_mut(idx) else {
            return ERR_INVALID_HANDLE;
        };
        if slot.generation != generation || slot.entry.is_none() {
            return ERR_INVALID_HANDLE;
        }
        slot.entry = None;
        slot.generation = if slot.generation >= MAX_GENERATION {
            0
        } else {
            slot.generation + 1
        };
        OK
    }
}

fn slot_get_mut(slots: &mut [Slot], handle: u32) -> Result<&mut Entry, i32> {
    let (generation, idx) = unpack_handle(handle)?;
    let slot = slots.get_mut(idx).ok_or(ERR_INVALID_HANDLE)?;
    if slot.generation != generation {
        return Err(ERR_INVALID_HANDLE);
    }
    slot.entry.as_mut().ok_or(ERR_INVALID_HANDLE)
}

#[cfg_attr(all(target_arch = "wasm32", feature = "doc"), inline(never))]
fn two_slots_mut(
    slots: &mut [Slot],
    first_handle: u32,
    second_handle: u32,
) -> Result<(&mut Entry, &Entry), i32> {
    let (fg, fi) = unpack_handle(first_handle)?;
    let (sg, si) = unpack_handle(second_handle)?;
    if fi == si || fi >= slots.len() || si >= slots.len() {
        return Err(ERR_INVALID_HANDLE);
    }
    let (lo, hi) = if fi < si { (fi, si) } else { (si, fi) };
    let (left, right) = slots.split_at_mut(hi);
    let (f_slot, s_slot) = if fi < si {
        (&mut left[lo], &right[0])
    } else {
        (&mut right[0], &left[lo])
    };
    if f_slot.generation != fg || s_slot.generation != sg {
        return Err(ERR_INVALID_HANDLE);
    }
    match (&mut f_slot.entry, &s_slot.entry) {
        (Some(f), Some(s)) => Ok((f, s)),
        _ => Err(ERR_INVALID_HANDLE),
    }
}

fn slice_input(input_buf: &[u8], len: u32) -> Result<&[u8], i32> {
    let n = len as usize;
    if n > input_buf.len() {
        return Err(ERR_INVALID_INPUT);
    }
    Ok(&input_buf[..n])
}

/// Decodes UTF-8 already accepted by [`is_valid_utf8`] into scalars
/// (avoids pulling `core::str` decoding tables into the module).
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn decode_utf8_chars(bytes: &[u8]) -> Vec<char> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let b0 = u32::from(bytes[i]);
        let (width, init) = match b0 {
            0x00..=0x7F => (1, b0),
            0xC0..=0xDF => (2, b0 & 0x1F),
            0xE0..=0xEF => (3, b0 & 0x0F),
            _ => (4, b0 & 0x07),
        };
        let mut cp = init;
        for k in 1..width {
            cp = (cp << 6) | (u32::from(*bytes.get(i + k).unwrap_or(&0)) & 0x3F);
        }
        if let Some(ch) = char::from_u32(cp) {
            out.push(ch);
        }
        i += width;
    }
    out
}

fn read_utf8_vec(r: &mut WireReader<'_>) -> Result<Vec<u8>, WireError> {
    let raw = r.read_bytes(delta_crdt::MAX_STRING_BYTES)?;
    if !is_valid_utf8(raw) {
        return Err(WireError::InvalidUtf8);
    }
    Ok(raw.to_vec())
}

fn slice_input_utf8(input_buf: &[u8], len: u32) -> Result<&[u8], i32> {
    let raw = slice_input(input_buf, len)?;
    if !is_valid_utf8(raw) {
        return Err(ERR_INVALID_INPUT);
    }
    Ok(raw)
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn store_encoded(result_buf: &mut Vec<u8>, encoded: Result<Vec<u8>, WireError>) -> i32 {
    if let Ok(bytes) = encoded {
        *result_buf = bytes;
        OK
    } else {
        result_buf.clear();
        ERR_WIRE_ENCODE
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn store_merkle(
    result_buf: &mut Vec<u8>,
    merkle: Result<ContextMerkle, delta_crdt::SyncError>,
) -> i32 {
    let Ok(tree) = merkle else {
        result_buf.clear();
        return ERR_INVALID_INPUT;
    };
    let nodes = tree.nodes();
    let count = nodes.len() as u16;
    result_buf.clear();
    result_buf.reserve(3 + nodes.len() * 32);
    result_buf.push(tree.depth());
    result_buf.extend_from_slice(&count.to_le_bytes());
    for node in nodes {
        result_buf.extend_from_slice(node);
    }
    OK
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn bounded_step(
    result_buf: &mut Vec<u8>,
    unbounded: bool,
    budget: &mut usize,
    encoded: Result<Vec<u8>, WireError>,
    complete: bool,
) -> Option<i32> {
    let fits = encoded
        .as_ref()
        .is_ok_and(|b| b.len() <= MAX_WASM_INPUT_BYTES);
    if unbounded || fits {
        let code = store_encoded(result_buf, encoded);
        return Some(if code == OK && !complete { 1 } else { code });
    }
    if *budget <= MIN_CHUNK_BYTES {
        result_buf.clear();
        return Some(ERR_RESOURCE_LIMIT);
    }
    *budget /= 2;
    None
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn run_dotmap_bounded(
    kind: DotMapKind,
    map: &ByteMap,
    peer: &CausalDigest,
    arg1: u32,
    result_buf: &mut Vec<u8>,
) -> i32 {
    let unbounded = arg1 == 0;
    let mut budget = chunk_bytes(arg1);
    let weight_fn: fn(&Vec<u8>, &LwwValue<Vec<u8>>) -> usize = byte_map_wire_weight;
    loop {
        let (delta, complete) = map.delta_since_bounded(peer, budget, weight_fn);
        if let Some(rc) = bounded_step(
            result_buf,
            unbounded,
            &mut budget,
            encode_dot_map(kind, &delta),
            complete,
        ) {
            return rc;
        }
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn run_fugue_bounded(
    fugue: &Fugue<char>,
    peer: &FugueDigest,
    arg1: u32,
    result_buf: &mut Vec<u8>,
) -> i32 {
    let unbounded = arg1 == 0;
    let mut budget = chunk_bytes(arg1);
    let weight_fn: fn(&FugueNode<char>) -> usize = fugue_char_wire_weight;
    loop {
        let (delta, complete) = fugue.delta_since_bounded(peer, budget, weight_fn);
        if let Some(rc) = bounded_step(
            result_buf,
            unbounded,
            &mut budget,
            delta.encode_to_vec(),
            complete,
        ) {
            return rc;
        }
    }
}

#[cfg(feature = "sync-slice")]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn parse_buckets(depth: u8, count: usize, raw: &[u8]) -> Result<(Vec<u16>, usize), i32> {
    if depth == 0 || depth > delta_crdt::MAX_MERKLE_DEPTH {
        return Err(ERR_INVALID_INPUT);
    }
    let max_b = 1u16 << depth;
    let byte_len = count.checked_mul(2).ok_or(ERR_INVALID_INPUT)?;
    if count == 0 || count > usize::from(max_b) || byte_len > raw.len() {
        return Err(ERR_INVALID_INPUT);
    }
    let mut buckets = Vec::with_capacity(count);
    let mut prev: Option<u16> = None;
    for chunk in raw[..byte_len].chunks_exact(2) {
        let b = u16::from_le_bytes([chunk[0], chunk[1]]);
        if b >= max_b {
            return Err(ERR_INVALID_INPUT);
        }
        if let Some(p) = prev {
            if b <= p {
                return Err(ERR_INVALID_INPUT);
            }
        }
        prev = Some(b);
        buckets.push(b);
    }
    Ok((buckets, byte_len))
}

#[cfg(feature = "sync-slice")]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn parse_delta_slice_input(input: &[u8]) -> Result<(u8, Vec<u16>, &[u8]), i32> {
    if input.len() < 3 {
        return Err(ERR_INVALID_INPUT);
    }
    let depth = input[0];
    let count = usize::from(u16::from_le_bytes([input[1], input[2]]));
    let (buckets, used) = parse_buckets(depth, count, &input[3..])?;
    Ok((depth, buckets, &input[3 + used..]))
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn encode_dot_map_body(
    kind: DotMapKind,
    map: &ByteMap,
    w: &mut WireWriter,
) -> Result<(), WireError> {
    #[cfg(feature = "doc")]
    if kind == DotMapKind::LwwMap {
        return map.encode_body(w);
    }
    map.context().encode_body(w)?;
    if kind == DotMapKind::MvReg {
        let vals = map.concurrent_values(&[][..]);
        w.write_usize(vals.len())?;
        for (dot, lv) in vals {
            w.write_dot(*dot)?;
            w.write_bytes(&lv.value)?;
        }
    } else {
        w.write_usize(map.len())?;
        for (key, vals) in map.raw_entries() {
            w.write_bytes(key)?;
            w.write_usize(vals.len())?;
            for (dot, lv) in vals {
                w.write_dot(*dot)?;
                if kind == DotMapKind::LwwMap {
                    w.write_u64(lv.timestamp)?;
                    w.write_bytes(&lv.value)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn encode_dot_map(kind: DotMapKind, map: &ByteMap) -> Result<Vec<u8>, WireError> {
    let mut w = WireWriter::begin(kind.wire_tag())?;
    encode_dot_map_body(kind, map, &mut w)?;
    Ok(w.into_bytes())
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn decode_dot_map(kind: DotMapKind, bytes: &[u8]) -> Result<ByteMap, WireError> {
    let mut r = WireReader::begin(bytes, kind.wire_tag())?;
    let ctx = CausalContext::decode_body(&mut r)?;
    let outer_count = if kind == DotMapKind::MvReg {
        1
    } else {
        r.read_len(if kind == DotMapKind::LwwMap { 6 } else { 4 })?
    };
    let mut raw: ByteEntries = Vec::with_capacity(outer_count);
    for _ in 0..outer_count {
        let key = if kind == DotMapKind::MvReg {
            Vec::new()
        } else {
            read_utf8_vec(&mut r)?
        };
        let min_inner = match kind {
            DotMapKind::AwOrSet => 2,
            DotMapKind::MvReg => 3,
            DotMapKind::LwwMap => 4,
        };
        let dcount = r.read_len(min_inner)?;
        let mut vals = Vec::with_capacity(dcount);
        for _ in 0..dcount {
            let dot = r.read_dot()?;
            let timestamp = if kind == DotMapKind::LwwMap {
                r.read_u64()?
            } else {
                0
            };
            let value = if kind == DotMapKind::AwOrSet {
                Vec::new()
            } else {
                read_utf8_vec(&mut r)?
            };
            vals.push((dot, LwwValue { timestamp, value }));
        }
        if kind != DotMapKind::MvReg || !vals.is_empty() {
            raw.push((key, vals));
        }
    }
    r.finish()?;
    ByteMap::from_parts(raw, ctx)
}

fn pack_handle(generation: u32, idx: usize) -> i32 {
    let raw = (generation << SLOT_BITS) | (idx as u32 & ((1 << SLOT_BITS) - 1));
    i32::from_ne_bytes(raw.to_ne_bytes())
}

fn unpack_handle(handle: u32) -> Result<(u32, usize), i32> {
    let generation = handle >> SLOT_BITS;
    if generation == 0 || generation > MAX_GENERATION {
        return Err(ERR_INVALID_HANDLE);
    }
    Ok((generation, (handle & ((1 << SLOT_BITS) - 1)) as usize))
}

fn within_budget(input_scratch: usize, live_halves: usize, extra: usize) -> bool {
    let in_use = heap_in_use();
    (in_use / 2)
        .saturating_mul(live_halves)
        .saturating_add(input_scratch)
        .saturating_add(extra)
        <= alloc_limit()
}

/// Largest staged input `op` accepts, and its heap cost per input byte.
const fn op_input_limits(op: u32) -> (usize, usize) {
    match op {
        OP_DELTA_SINCE
        | OP_DELTA_SINCE_BUCKETS
        | OP_STABILITY_OBSERVE
        | OP_DOC_STABILITY_OBSERVE => (MAX_STAGED_INPUT_BYTES, CONTEXT_EXPANSION),
        #[cfg(feature = "storage")]
        OP_DELTALOG_INIT | OP_DELTALOG_APPEND => (MAX_WASM_INPUT_BYTES, 4),
        OP_FUGUE_INSERT_TEXT | OP_DOC_TEXT_INSERT => (MAX_LOCAL_INPUT_BYTES, TEXT_INSERT_EXPANSION),
        OP_AWORSET_INSERT | OP_MVREG_WRITE | OP_LWWMAP_PUT | OP_DOC_PUT_LWW | OP_DOC_SET_INSERT => {
            (MAX_LOCAL_INPUT_BYTES, DECODE_EXPANSION)
        }
        _ => (MAX_WASM_INPUT_BYTES, DECODE_EXPANSION),
    }
}

/// Live-heap multiplier (in halves) required by `op`; `0` means exempt.
const fn op_live_halves(op: u32, arg1: u32) -> usize {
    match op {
        OP_DELTA_SINCE | OP_DELTA_SINCE_BUCKETS if arg1 > 0 => 3,
        #[cfg(feature = "storage")]
        OP_DELTALOG_REPLAY | OP_DELTALOG_REPLAY_SEGMENT if (arg1 & 2) != 0 => 2,
        OP_CAPABILITIES | OP_FREE | OP_LEN | OP_TOMBSTONE_COUNT | OP_FUGUE_NODE_COUNT => 0,
        OP_CREATE
        | OP_ENCODE
        | OP_DIGEST
        | OP_MERKLE_DIGEST
        | OP_DIGEST_BUCKETS
        | OP_AWORSET_REMOVE
        | OP_AWORSET_CONTAINS
        | OP_AWORSET_ELEMENTS
        | OP_MVREG_CLEAR
        | OP_MVREG_VALUES
        | OP_LWWMAP_REMOVE
        | OP_LWWMAP_GET
        | OP_LWWMAP_ENTRIES
        | OP_FUGUE_DELETE
        | OP_FUGUE_TO_TEXT
        | OP_FUGUE_STABILITY_REPORT
        | OP_STABILITY_CREATE
        | OP_STABILITY_OBSERVE
        | OP_DOC_STABILITY_CREATE
        | OP_DOC_STABILITY_OBSERVE
        | OP_DOC_GET_LWW
        | OP_DOC_SET_REMOVE
        | OP_DOC_SET_ELEMENTS
        | OP_DOC_TEXT_DELETE
        | OP_DOC_TEXT_STRING
        | OP_DOC_REMOVE_PATH
        | OP_DOC_LIVE_KEYS
        | OP_DOC_STABILITY_REPORT
        | OP_SNAPSHOT_ENCODE
        | OP_DELTALOG_INIT
        | OP_DELTALOG_APPEND => 3,
        OP_FUGUE_COMPACT_TOMBSTONES | OP_DOC_COMPACT => 4,
        OP_AWORSET_INSERT | OP_MVREG_WRITE | OP_LWWMAP_PUT | OP_FUGUE_INSERT_CHAR
        | OP_FUGUE_INSERT_TEXT | OP_DOC_PUT_LWW | OP_DOC_SET_INSERT | OP_DOC_TEXT_INSERT => 8,
        _ => 6,
    }
}

const fn is_unsupported_op(op: u32, arg0: u32) -> bool {
    if !cfg!(feature = "sync-slice") && (op == OP_DIGEST_BUCKETS || op == OP_DELTA_SINCE_BUCKETS) {
        return true;
    }
    if !cfg!(feature = "doc")
        && ((op == OP_CREATE && arg0 == KIND_DOCMAP)
            || op == OP_DOC_STABILITY_CREATE
            || op == OP_DOC_STABILITY_OBSERVE
            || (op >= OP_DOC_PUT_LWW && op <= OP_DOC_COMPACT))
    {
        return true;
    }
    if !cfg!(feature = "storage") && (op >= OP_SNAPSHOT_ENCODE && op <= OP_DELTALOG_REPLAY_SEGMENT)
    {
        return true;
    }
    false
}

#[cfg(target_arch = "wasm32")]
fn heap_in_use() -> usize {
    alloc_wasm::heap_in_use()
}

#[cfg(target_arch = "wasm32")]
fn alloc_limit() -> usize {
    alloc_wasm::MAX_HEAP_BYTES
}

#[cfg(not(target_arch = "wasm32"))]
fn heap_in_use() -> usize {
    0
}

#[cfg(not(target_arch = "wasm32"))]
fn alloc_limit() -> usize {
    usize::MAX
}

#[cfg(target_arch = "wasm32")]
mod state_lock {
    use core::cell::{Cell, UnsafeCell};

    use super::{ERR_INSTANCE_POISONED, Runtime};

    struct SyncCell<T>(UnsafeCell<T>);
    // SAFETY: `wasm32-unknown-unknown` without atomics is single-threaded.
    unsafe impl<T> Sync for SyncCell<T> {}

    static RUNTIME: SyncCell<Runtime> = SyncCell(UnsafeCell::new(Runtime::new()));
    static IN_CALL: SyncCell<Cell<bool>> = SyncCell(UnsafeCell::new(Cell::new(false)));

    pub fn with_runtime<R, F: FnOnce(&mut Runtime) -> R>(fallback: R, f: F) -> R {
        // SAFETY: single-threaded WASM + explicit re-entrancy guard prevents aliasing.
        let guard = unsafe { &*IN_CALL.0.get() };
        if guard.replace(true) {
            return fallback;
        }
        let rt = unsafe { &mut *RUNTIME.0.get() };
        let res = f(rt);
        guard.set(false);
        res
    }

    pub fn with_runtime_i32<F: FnOnce(&mut Runtime) -> i32>(f: F) -> i32 {
        with_runtime(ERR_INSTANCE_POISONED, |rt| {
            let code = f(rt);
            rt.last_error = if code < 0 { code } else { 0 };
            code
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod state_lock {
    use std::sync::Mutex;

    use super::{ERR_INSTANCE_POISONED, Runtime};

    static RUNTIME: Mutex<Runtime> = Mutex::new(Runtime::new());

    pub fn with_runtime<R, F: FnOnce(&mut Runtime) -> R>(fallback: R, f: F) -> R {
        let Ok(mut guard) = RUNTIME.lock() else {
            return fallback;
        };
        f(&mut guard)
    }

    pub fn with_runtime_i32<F: FnOnce(&mut Runtime) -> i32>(f: F) -> i32 {
        with_runtime(ERR_INSTANCE_POISONED, |rt| {
            let code = f(rt);
            rt.last_error = if code < 0 { code } else { 0 };
            code
        })
    }
}

fn map_ctx_err(err: ContextError) -> i32 {
    match err {
        ContextError::SequenceOverflow(_) => ERR_SEQ_OVERFLOW,
    }
}

fn map_fugue_err(err: FugueError) -> i32 {
    match err {
        FugueError::IndexOutOfBounds { .. } => ERR_INDEX_OUT_OF_BOUNDS,
        FugueError::Context(c) => map_ctx_err(c),
    }
}

#[cfg(feature = "doc")]
fn map_doc_err(err: DocError) -> i32 {
    match err {
        DocError::KeyTooLarge | DocError::ValueTooLarge => ERR_RESOURCE_LIMIT,
        DocError::Context(c) => map_ctx_err(c),
        DocError::Fugue(f) => map_fugue_err(f),
        _ => ERR_INVALID_INPUT,
    }
}

#[cfg(feature = "storage")]
fn map_storage_err(err: StorageError) -> i32 {
    match err {
        StorageError::SizeLimitExceeded { .. } | StorageError::RecordLimitExceeded { .. } => {
            ERR_RESOURCE_LIMIT
        }
        _ => ERR_WIRE_DECODE,
    }
}

fn write_u32_le(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_len_bytes(buf: &mut Vec<u8>, bytes: &[u8]) -> Result<(), i32> {
    let slen = u32::try_from(bytes.len()).map_err(|_| ERR_WIRE_ENCODE)?;
    write_u32_le(buf, slen);
    buf.extend_from_slice(bytes);
    Ok(())
}

fn begin_list(buf: &mut Vec<u8>, count: usize) -> Result<(), i32> {
    buf.clear();
    let n = u32::try_from(count).map_err(|_| ERR_WIRE_ENCODE)?;
    write_u32_le(buf, n);
    Ok(())
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn encode_contexts(
    tag: WireTag,
    prefix: Option<u64>,
    ctxs: &[&CausalContext],
) -> Result<Vec<u8>, WireError> {
    let mut w = WireWriter::begin(tag)?;
    if let Some(v) = prefix {
        w.write_u64(v)?;
    }
    for ctx in ctxs {
        ctx.encode_body(&mut w)?;
    }
    Ok(w.into_bytes())
}

fn encode_dot_map_digest(map: &ByteMap) -> Result<Vec<u8>, WireError> {
    let live = map.live_context();
    encode_contexts(WireTag::CausalDigest, None, &[map.context(), &live])
}

fn chunk_bytes(arg1: u32) -> usize {
    if arg1 == 0 {
        usize::MAX
    } else {
        (arg1 as usize).min(MAX_CHUNK_BYTES)
    }
}

fn to_i32(n: usize) -> i32 {
    i32::try_from(n).unwrap_or(ERR_INVALID_INPUT)
}

#[cfg(feature = "doc")]
fn read_staged_len_bytes(raw: &[u8]) -> Result<&[u8], i32> {
    if raw.len() < 4 {
        return Err(ERR_INVALID_INPUT);
    }
    let blen = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    if 4 + blen != raw.len() {
        return Err(ERR_INVALID_INPUT);
    }
    Ok(&raw[4..])
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn apply_or_validate_delta(entry: &mut Entry, bytes: &[u8], apply: bool) -> Result<(), i32> {
    match entry {
        Entry::DotMap(kind, map) => {
            let d = decode_dot_map(*kind, bytes).map_err(|_| ERR_WIRE_DECODE)?;
            if apply {
                map.join(&d);
            }
            Ok(())
        }
        Entry::Fugue(fugue) => {
            let d = Fugue::<char>::decode_from_slice(bytes).map_err(|_| ERR_WIRE_DECODE)?;
            if apply {
                fugue.join(&d);
            }
            Ok(())
        }
        #[cfg(feature = "doc")]
        Entry::DocMap(doc) => {
            let d = DocMap::decode_from_slice(bytes).map_err(|_| ERR_WIRE_DECODE)?;
            if apply {
                doc.join(&d);
            }
            Ok(())
        }
        _ => Err(ERR_INVALID_HANDLE),
    }
}

#[allow(unused_mut)]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn dispatch_delta_since(
    entry: &Entry,
    input_buf: &[u8],
    result_buf: &mut Vec<u8>,
    arg0: u32,
    arg1: u32,
    is_buckets: bool,
) -> i32 {
    let Ok(input) = slice_input(input_buf, arg0) else {
        return ERR_INVALID_INPUT;
    };
    #[cfg(feature = "sync-slice")]
    let (bucket_filter, digest_bytes) = if is_buckets {
        let Ok((depth, buckets, slice_bytes)) = parse_delta_slice_input(input) else {
            return ERR_INVALID_INPUT;
        };
        (Some((depth, buckets)), slice_bytes)
    } else {
        (None, input)
    };
    #[cfg(not(feature = "sync-slice"))]
    let digest_bytes = {
        let _ = is_buckets;
        input
    };
    match entry {
        Entry::DotMap(kind, map) => {
            let Ok(mut peer) = CausalDigest::decode_from_slice(digest_bytes) else {
                return ERR_WIRE_DECODE;
            };
            #[cfg(feature = "sync-slice")]
            if let Some((depth, buckets)) = bucket_filter {
                if !peer.ctx.all_replicas_in_buckets(depth, &buckets)
                    || !peer.live.all_replicas_in_buckets(depth, &buckets)
                {
                    return ERR_WIRE_DECODE;
                }
                peer = CausalDigest {
                    ctx: map
                        .context()
                        .exclude_buckets(depth, &buckets)
                        .union(&peer.ctx),
                    live: map
                        .live_context()
                        .exclude_buckets(depth, &buckets)
                        .union(&peer.live),
                };
            }
            run_dotmap_bounded(*kind, map, &peer, arg1, result_buf)
        }
        Entry::Fugue(fugue) => {
            let Ok(mut peer) = FugueDigest::decode_from_slice(digest_bytes) else {
                return ERR_WIRE_DECODE;
            };
            #[cfg(feature = "sync-slice")]
            if let Some((depth, buckets)) = bucket_filter {
                if !Fugue::<char>::digest_all_replicas_in_buckets(&peer, depth, &buckets) {
                    return ERR_WIRE_DECODE;
                }
                peer = Fugue::<char>::union_digests(
                    &Fugue::<char>::exclude_digest_buckets(&fugue.digest(), depth, &buckets),
                    &peer,
                );
            }
            run_fugue_bounded(fugue, &peer, arg1, result_buf)
        }
        #[cfg(feature = "doc")]
        Entry::DocMap(doc) => {
            let Ok(mut peer) = DocDigest::decode_from_slice(digest_bytes) else {
                return ERR_WIRE_DECODE;
            };
            #[cfg(feature = "sync-slice")]
            if let Some((depth, buckets)) = bucket_filter {
                if !DocMap::digest_all_replicas_in_buckets(&peer, depth, &buckets) {
                    return ERR_WIRE_DECODE;
                }
                peer = doc.reconstruct_peer_digest(depth, &buckets, peer);
            }
            run_doc_bounded(doc, &peer, arg1, result_buf)
        }
        _ => ERR_INVALID_HANDLE,
    }
}

#[allow(unused_variables)]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn dispatch_sync_on_entry(
    entry: &Entry,
    input_buf: &[u8],
    result_buf: &mut Vec<u8>,
    op: u32,
    arg0: u32,
    arg1: u32,
) -> i32 {
    match op {
        OP_ENCODE => {
            let encoded = match entry {
                Entry::DotMap(kind, map) => encode_dot_map(*kind, map),
                Entry::Fugue(fugue) => fugue.encode_to_vec(),
                #[cfg(feature = "doc")]
                Entry::DocMap(doc) => doc.encode_to_vec(),
                _ => return ERR_INVALID_HANDLE,
            };
            store_encoded(result_buf, encoded)
        }
        OP_DIGEST => {
            let encoded = match entry {
                Entry::DotMap(_, map) => encode_dot_map_digest(map),
                Entry::Fugue(fugue) => fugue.digest().encode_to_vec(),
                #[cfg(feature = "doc")]
                Entry::DocMap(doc) => doc.encode_digest_to_vec(None),
                _ => return ERR_INVALID_HANDLE,
            };
            store_encoded(result_buf, encoded)
        }
        OP_MERKLE_DIGEST => {
            let Ok(depth) = u8::try_from(arg0) else {
                return ERR_INVALID_INPUT;
            };
            let tree = match entry {
                Entry::DotMap(kind, map) => {
                    let live = map.live_context();
                    ContextMerkle::from_contexts(kind.wire_tag(), depth, &[map.context(), &live])
                }
                Entry::Fugue(fugue) => fugue.merkle_tree(depth),
                #[cfg(feature = "doc")]
                Entry::DocMap(doc) => doc.merkle_tree(depth),
                _ => return ERR_INVALID_HANDLE,
            };
            store_merkle(result_buf, tree)
        }
        #[cfg(feature = "sync-slice")]
        OP_DIGEST_BUCKETS => {
            let Ok(depth) = u8::try_from(arg0) else {
                return ERR_INVALID_INPUT;
            };
            let Ok((buckets, _)) = parse_buckets(depth, arg1 as usize, input_buf) else {
                return ERR_INVALID_INPUT;
            };
            let encoded = match entry {
                Entry::DotMap(_, map) => {
                    let ctx_f = map.context().filter_buckets(depth, &buckets);
                    let live_f = map.live_context().filter_buckets(depth, &buckets);
                    encode_contexts(WireTag::CausalDigest, None, &[&ctx_f, &live_f])
                }
                Entry::Fugue(fugue) => {
                    Fugue::<char>::filter_digest_buckets(&fugue.digest(), depth, &buckets)
                        .encode_to_vec()
                }
                #[cfg(feature = "doc")]
                Entry::DocMap(doc) => doc.encode_digest_to_vec(Some((depth, &buckets))),
                _ => return ERR_INVALID_HANDLE,
            };
            store_encoded(result_buf, encoded)
        }
        OP_DELTA_SINCE | OP_DELTA_SINCE_BUCKETS => dispatch_delta_since(
            entry,
            input_buf,
            result_buf,
            arg0,
            arg1,
            op == OP_DELTA_SINCE_BUCKETS,
        ),
        _ => ERR_INVALID_HANDLE,
    }
}

#[cfg(feature = "storage")]
fn store_replay_head(result_buf: &mut Vec<u8>, seq: u64, hash: [u8; 32], discarded: usize) {
    *result_buf = Vec::new();
    result_buf.extend_from_slice(&seq.to_le_bytes());
    result_buf.extend_from_slice(&hash);
    result_buf.extend_from_slice(&(discarded as u32).to_le_bytes());
}

#[cfg(feature = "storage")]
fn entry_wire_tag(entry: &Entry) -> Result<WireTag, i32> {
    match entry {
        Entry::DotMap(kind, _) => Ok(kind.wire_tag()),
        Entry::Fugue(_) => Ok(WireTag::Fugue),
        #[cfg(feature = "doc")]
        Entry::DocMap(_) => Ok(WireTag::DocMap),
        _ => Err(ERR_INVALID_HANDLE),
    }
}

#[cfg(feature = "storage")]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn dispatch_storage_on_entry(
    entry: &mut Entry,
    input_buf: &[u8],
    result_buf: &mut Vec<u8>,
    op: u32,
    arg0: u32,
    arg1: u32,
    val0: u64,
) -> i32 {
    let Ok(expected_tag) = entry_wire_tag(entry) else {
        return ERR_INVALID_HANDLE;
    };
    match op {
        OP_SNAPSHOT_ENCODE => {
            let mut w = WireWriter::new();
            let write_res = w
                .write_raw_bytes(&[0u8; SNAPSHOT_HEADER_LEN])
                .and_then(|()| w.write_header(expected_tag))
                .and_then(|()| match entry {
                    Entry::DotMap(kind, map) => encode_dot_map_body(*kind, map, &mut w),
                    Entry::Fugue(fugue) => fugue.encode_body(&mut w),
                    #[cfg(feature = "doc")]
                    Entry::DocMap(doc) => doc.encode_body(&mut w),
                    _ => Err(WireError::InvalidData),
                });
            let Ok(()) = write_res else {
                result_buf.clear();
                return ERR_WIRE_ENCODE;
            };
            if let Ok(bytes) = Snapshot::finalize_in_place(expected_tag, val0, w.into_bytes()) {
                *result_buf = bytes;
                OK
            } else {
                result_buf.clear();
                ERR_WIRE_ENCODE
            }
        }
        OP_SNAPSHOT_RESTORE => {
            let Ok(input) = slice_input(input_buf, arg0) else {
                return ERR_INVALID_INPUT;
            };
            let (tag, _, _, payload) = match Snapshot::verify_slice(input, &WASM_STORAGE_LIMITS) {
                Ok(v) => v,
                Err(e) => return map_storage_err(e),
            };
            if tag != expected_tag {
                return ERR_WIRE_DECODE;
            }
            match apply_or_validate_delta(entry, payload, true) {
                Ok(()) => OK,
                Err(code) => code,
            }
        }
        OP_DELTALOG_REPLAY | OP_DELTALOG_REPLAY_SEGMENT => {
            let Ok(input) = slice_input(input_buf, arg0) else {
                return ERR_INVALID_INPUT;
            };
            if arg1 > 3 {
                return ERR_INVALID_INPUT;
            }
            let (prev_seq, prev_hash, seg_bytes) = if op == OP_DELTALOG_REPLAY {
                let hdr = match DeltaLog::decode_header(input) {
                    Ok(h) => h,
                    Err(e) => return map_storage_err(e),
                };
                if hdr.payload_tag != expected_tag {
                    return ERR_WIRE_DECODE;
                }
                (0u64, hdr.genesis_hash, &input[DELTA_LOG_HEADER_LEN..])
            } else {
                if input.len() < 32 {
                    return ERR_INVALID_INPUT;
                }
                let mut h = [0u8; 32];
                h.copy_from_slice(&input[..32]);
                (val0, h, &input[32..])
            };
            let tolerant = (arg1 & 1) != 0;
            let verify_only = (arg1 & 2) != 0;
            let passes = if verify_only { 1u8 } else { 2u8 };
            let mut final_head = (prev_seq, prev_hash);
            let mut count = 0usize;
            let mut discarded = 0usize;
            for pass in 0..passes {
                let apply = pass == 1;
                let mut cur_head = (prev_seq, prev_hash);
                let (c, d) = match DeltaLog::visit_segment(
                    expected_tag,
                    &mut cur_head,
                    seg_bytes,
                    &WASM_STORAGE_LIMITS,
                    tolerant,
                    &mut |_, _, delta_bytes| {
                        apply_or_validate_delta(entry, delta_bytes, apply)
                            .map_err(|_| StorageError::Wire(WireError::InvalidData))
                    },
                ) {
                    Ok(v) => v,
                    Err(e) => return map_storage_err(e),
                };
                final_head = cur_head;
                count = c;
                discarded = d;
                if count == 0 {
                    break;
                }
            }
            store_replay_head(result_buf, final_head.0, final_head.1, discarded);
            to_i32(count)
        }
        _ => ERR_INVALID_HANDLE,
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn dispatch_dotmap(
    kind: DotMapKind,
    map: &mut ByteMap,
    input_buf: &[u8],
    result_buf: &mut Vec<u8>,
    op: u32,
    arg0: u32,
    arg1: u32,
    val0: u64,
    val1: u64,
) -> i32 {
    let delta_out: ByteMap = match op {
        OP_LEN => {
            let count = if kind == DotMapKind::MvReg {
                map.concurrent_values(&[][..]).len()
            } else {
                map.len()
            };
            return to_i32(count);
        }
        OP_TOMBSTONE_COUNT => return to_i32(map.tombstone_count()),
        OP_AWORSET_INSERT | OP_MVREG_WRITE | OP_LWWMAP_PUT => {
            let (key, val, ts) = match (op, kind) {
                (OP_AWORSET_INSERT, DotMapKind::AwOrSet) => {
                    let Ok(s) = slice_input_utf8(input_buf, arg0) else {
                        return ERR_INVALID_INPUT;
                    };
                    (s.to_vec(), Vec::new(), 0)
                }
                (OP_MVREG_WRITE, DotMapKind::MvReg) => {
                    let Ok(s) = slice_input_utf8(input_buf, arg0) else {
                        return ERR_INVALID_INPUT;
                    };
                    (Vec::new(), s.to_vec(), 0)
                }
                (OP_LWWMAP_PUT, DotMapKind::LwwMap) => {
                    let (klen, vlen) = (arg0 as usize, arg1 as usize);
                    let Some(total) = klen.checked_add(vlen) else {
                        return ERR_INVALID_INPUT;
                    };
                    if total > input_buf.len()
                        || !is_valid_utf8(&input_buf[..klen])
                        || !is_valid_utf8(&input_buf[klen..total])
                    {
                        return ERR_INVALID_INPUT;
                    }
                    (
                        input_buf[..klen].to_vec(),
                        input_buf[klen..total].to_vec(),
                        val1,
                    )
                }
                _ => return ERR_INVALID_HANDLE,
            };
            match map.put(val0, key, val, ts) {
                Ok(d) => d,
                Err(e) => return map_ctx_err(e),
            }
        }
        OP_AWORSET_REMOVE | OP_MVREG_CLEAR | OP_LWWMAP_REMOVE => {
            let key: &[u8] = match (op, kind) {
                (OP_MVREG_CLEAR, DotMapKind::MvReg) => &[],
                (OP_AWORSET_REMOVE, DotMapKind::AwOrSet)
                | (OP_LWWMAP_REMOVE, DotMapKind::LwwMap) => {
                    let Ok(s) = slice_input_utf8(input_buf, arg0) else {
                        return ERR_INVALID_INPUT;
                    };
                    s
                }
                _ => return ERR_INVALID_HANDLE,
            };
            map.remove(key)
        }
        OP_AWORSET_CONTAINS if kind == DotMapKind::AwOrSet => {
            let Ok(elem) = slice_input_utf8(input_buf, arg0) else {
                return ERR_INVALID_INPUT;
            };
            return i32::from(map.contains_key(elem));
        }
        OP_LWWMAP_GET if kind == DotMapKind::LwwMap => {
            let Ok(key) = slice_input_utf8(input_buf, arg0) else {
                return ERR_INVALID_INPUT;
            };
            result_buf.clear();
            return if let Some(val) = map.get(key) {
                result_buf.extend_from_slice(val);
                1
            } else {
                0
            };
        }
        OP_AWORSET_ELEMENTS | OP_MVREG_VALUES | OP_LWWMAP_ENTRIES => {
            return write_dotmap_list(op, kind, map, result_buf);
        }
        _ => return ERR_INVALID_HANDLE,
    };
    store_encoded(result_buf, encode_dot_map(kind, &delta_out))
}

fn write_dotmap_list(op: u32, kind: DotMapKind, map: &ByteMap, result_buf: &mut Vec<u8>) -> i32 {
    if let Err(code) = write_dotmap_list_inner(op, kind, map, result_buf) {
        result_buf.clear();
        code
    } else {
        OK
    }
}

fn write_dotmap_list_inner(
    op: u32,
    kind: DotMapKind,
    map: &ByteMap,
    result_buf: &mut Vec<u8>,
) -> Result<(), i32> {
    match (op, kind) {
        (OP_AWORSET_ELEMENTS, DotMapKind::AwOrSet) => {
            begin_list(result_buf, map.len())?;
            for (k, _) in map.raw_entries() {
                push_len_bytes(result_buf, k)?;
            }
            Ok(())
        }
        (OP_MVREG_VALUES, DotMapKind::MvReg) => {
            let entries = map.concurrent_values(&[][..]);
            begin_list(result_buf, entries.len())?;
            for (_, lv) in entries {
                push_len_bytes(result_buf, &lv.value)?;
            }
            Ok(())
        }
        (OP_LWWMAP_ENTRIES, DotMapKind::LwwMap) => {
            begin_list(result_buf, map.len())?;
            for (k, _) in map.raw_entries() {
                if let Some(v) = map.get(k.as_slice()) {
                    push_len_bytes(result_buf, k)?;
                    push_len_bytes(result_buf, v)?;
                }
            }
            Ok(())
        }
        _ => Err(ERR_INVALID_HANDLE),
    }
}

#[allow(clippy::too_many_lines)]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn dispatch_fugue(
    fugue: &mut Fugue<char>,
    input_buf: &[u8],
    result_buf: &mut Vec<u8>,
    op: u32,
    arg0: u32,
    arg1: u32,
    val0: u64,
) -> i32 {
    let delta_out: Fugue<char> = match op {
        OP_LEN => return to_i32(fugue.len()),
        OP_TOMBSTONE_COUNT => return to_i32(fugue.tombstone_count()),
        OP_FUGUE_INSERT_CHAR => {
            let Some(ch) = char::from_u32(arg1) else {
                return ERR_INVALID_INPUT;
            };
            match fugue.insert(val0, arg0 as usize, ch) {
                Ok(d) => d,
                Err(e) => return map_fugue_err(e),
            }
        }
        OP_FUGUE_INSERT_TEXT => {
            let Ok(raw) = slice_input_utf8(input_buf, arg1) else {
                return ERR_INVALID_INPUT;
            };
            match fugue.insert_slice(val0, arg0 as usize, &decode_utf8_chars(raw)) {
                Ok(d) => d,
                Err(e) => return map_fugue_err(e),
            }
        }
        OP_FUGUE_DELETE => match fugue.delete(arg0 as usize) {
            Ok(d) => d,
            Err(e) => return map_fugue_err(e),
        },
        OP_FUGUE_TO_TEXT => {
            result_buf.clear();
            fugue.write_utf8_to(result_buf);
            return OK;
        }
        OP_FUGUE_NODE_COUNT => return to_i32(fugue.node_count()),
        OP_FUGUE_STABILITY_REPORT => {
            return store_encoded(
                result_buf,
                encode_contexts(
                    WireTag::StabilityReport,
                    Some(val0),
                    &[fugue.context(), fugue.deleted_context()],
                ),
            );
        }
        _ => return ERR_INVALID_HANDLE,
    };
    store_encoded(result_buf, delta_out.encode_to_vec())
}

#[cfg(feature = "doc")]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn run_doc_bounded(doc: &DocMap, peer: &DocDigest, arg1: u32, result_buf: &mut Vec<u8>) -> i32 {
    let unbounded = arg1 == 0;
    let mut budget = chunk_bytes(arg1);
    loop {
        let (delta, complete) = doc.delta_since_bounded(peer, budget);
        if let Some(rc) = bounded_step(
            result_buf,
            unbounded,
            &mut budget,
            delta.encode_to_vec(),
            complete,
        ) {
            return rc;
        }
    }
}

#[cfg(feature = "doc")]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn dispatch_docmap(
    doc: &mut DocMap,
    input_buf: &[u8],
    result_buf: &mut Vec<u8>,
    op: u32,
    arg0: u32,
    arg1: u32,
    val0: u64,
    val1: u64,
) -> i32 {
    match op {
        OP_LEN => return to_i32(doc.len()),
        OP_TOMBSTONE_COUNT => return to_i32(doc.tombstone_count()),
        OP_FUGUE_NODE_COUNT => return to_i32(doc.text_node_count()),
        OP_DOC_LIVE_KEYS => {
            if doc.write_live_keys_binary(result_buf).is_err() {
                result_buf.clear();
                return ERR_WIRE_ENCODE;
            }
            return OK;
        }
        OP_DOC_STABILITY_REPORT => {
            return store_encoded(result_buf, doc.encode_stability_report_to_vec(val0));
        }
        _ => {}
    }

    // All remaining DocMap operations take a binary staged path prefix in `input_buf[..arg0]`.
    let Ok(input) = slice_input(input_buf, arg0) else {
        return ERR_INVALID_INPUT;
    };
    let (escaped, rest) = match escape_staged_path(input) {
        Ok(v) => v,
        Err(e) => return map_doc_err(e),
    };
    let payload = match op {
        OP_DOC_PUT_LWW | OP_DOC_SET_INSERT | OP_DOC_SET_REMOVE | OP_DOC_TEXT_INSERT => {
            let Ok(p) = read_staged_len_bytes(rest) else {
                return ERR_INVALID_INPUT;
            };
            p
        }
        _ => {
            if !rest.is_empty() {
                return ERR_INVALID_INPUT;
            }
            &[]
        }
    };
    let delta_res = match op {
        OP_DOC_GET_LWW => {
            result_buf.clear();
            return if let Some(val) = doc.get_lww_escaped(&escaped) {
                result_buf.extend_from_slice(val);
                1
            } else {
                0
            };
        }
        OP_DOC_SET_ELEMENTS => {
            if doc
                .write_set_elements_escaped(&escaped, result_buf)
                .is_err()
            {
                result_buf.clear();
                return ERR_WIRE_ENCODE;
            }
            return OK;
        }
        OP_DOC_TEXT_STRING => {
            return i32::from(doc.write_text_utf8_escaped(&escaped, result_buf));
        }
        OP_DOC_PUT_LWW => doc.put_lww_escaped(val0, &escaped, payload.to_vec(), val1),
        OP_DOC_SET_INSERT => doc.set_insert_escaped(val0, &escaped, payload),
        OP_DOC_SET_REMOVE => doc.set_remove_escaped(&escaped, payload),
        OP_DOC_TEXT_INSERT => {
            if !is_valid_utf8(payload) {
                return ERR_INVALID_INPUT;
            }
            doc.text_insert_escaped(val0, escaped, arg1 as usize, &decode_utf8_chars(payload))
        }
        OP_DOC_TEXT_DELETE => doc.text_delete_escaped(escaped, arg1 as usize),
        OP_DOC_REMOVE_PATH => doc.remove_path_escaped(&escaped),
        _ => return ERR_INVALID_HANDLE,
    };
    match delta_res {
        Ok(d) => store_encoded(result_buf, d.encode_to_vec()),
        Err(e) => map_doc_err(e),
    }
}

/// Resizes the Rust-owned input staging buffer to `len` bytes and returns its
/// linear-memory address (`0` when `len == 0` or on allocation failure; check
/// `wasm_last_error`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_input_prepare(len: u32) -> u32 {
    state_lock::with_runtime(0, |rt| {
        let n = len as usize;
        if n == 0 {
            rt.input_buf.clear();
            rt.last_error = OK;
            return 0;
        }
        if n > MAX_STAGED_INPUT_BYTES {
            rt.last_error = ERR_RESOURCE_LIMIT;
            return 0;
        }
        rt.input_buf.clear();
        if rt.input_buf.try_reserve_exact(n).is_err() {
            rt.last_error = ERR_ALLOC_FAILED;
            return 0;
        }
        rt.input_buf.resize(n, 0);
        rt.last_error = OK;
        rt.input_buf.as_ptr() as usize as u32
    })
}

/// Returns the linear-memory pointer to the last result payload (`0` if empty).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_result_ptr() -> u32 {
    state_lock::with_runtime(0, |rt| {
        if rt.result_buf.is_empty() {
            0
        } else {
            rt.result_buf.as_ptr() as usize as u32
        }
    })
}

/// Returns the byte length of the last result payload.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_result_len() -> u32 {
    state_lock::with_runtime(0, |rt| rt.result_buf.len() as u32)
}

/// Returns the error code from the most recent FFI call (`0` on success).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_last_error() -> i32 {
    state_lock::with_runtime(ERR_INSTANCE_POISONED, |rt| rt.last_error)
}

/// Unified re-entrancy-guarded C-ABI command dispatcher for all CRDT,
/// stability-tracker, Merkle sync, and storage operations.
#[allow(clippy::too_many_lines)]
#[unsafe(no_mangle)]
pub extern "C" fn crdt_call(
    op: u32,
    handle: u32,
    arg0: u32,
    arg1: u32,
    val0: u64,
    val1: u64,
) -> i32 {
    state_lock::with_runtime_i32(|rt| {
        if is_unsupported_op(op, arg0) {
            rt.input_buf.clear();
            return ERR_UNSUPPORTED_FEATURE;
        }
        let halves = op_live_halves(op, arg1);
        let chunk_extra = if (op == OP_DELTA_SINCE || op == OP_DELTA_SINCE_BUCKETS) && arg1 > 0 {
            chunk_bytes(arg1).saturating_mul(CHUNK_EXPANSION)
        } else {
            0
        };
        let (input_cap, input_factor) = op_input_limits(op);
        let input_len = rt.input_buf.len();
        let code = if halves == 0
            || (input_len <= input_cap
                && within_budget(input_len.saturating_mul(input_factor), halves, chunk_extra))
        {
            dispatch_call(rt, op, handle, arg0, arg1, val0, val1)
        } else {
            ERR_RESOURCE_LIMIT
        };
        rt.input_buf.clear();
        code
    })
}

fn parse_peer_ids(input: &[u8], count: usize) -> Result<Vec<u64>, i32> {
    let byte_len = count.checked_mul(8).ok_or(ERR_INVALID_INPUT)?;
    if count == 0 || count > MAX_STABILITY_PEERS || byte_len > input.len() {
        return Err(ERR_INVALID_INPUT);
    }
    Ok(input[..byte_len]
        .chunks_exact(8)
        .map(|chunk| {
            let mut arr = [0u8; 8];
            arr.copy_from_slice(chunk);
            u64::from_le_bytes(arr)
        })
        .collect())
}

#[cfg(feature = "storage")]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn dispatch_storage_stateless(
    input_buf: &[u8],
    result_buf: &mut Vec<u8>,
    op: u32,
    arg0: u32,
    arg1: u32,
    val0: u64,
) -> i32 {
    if op == OP_DELTALOG_INIT {
        let Ok(raw_tag) = u8::try_from(arg0) else {
            return ERR_INVALID_INPUT;
        };
        let Ok(tag) = WireTag::from_u8(raw_tag) else {
            return ERR_INVALID_INPUT;
        };
        let mut base_digest = [0u8; 32];
        if arg1 == 32 {
            let Ok(slice) = slice_input(input_buf, 32) else {
                return ERR_INVALID_INPUT;
            };
            base_digest.copy_from_slice(slice);
        } else if arg1 != 0 {
            return ERR_INVALID_INPUT;
        }
        match DeltaLog::encode_header(tag, val0, base_digest) {
            Ok((hdr, h0)) => {
                result_buf.clear();
                result_buf.extend_from_slice(&hdr);
                result_buf.extend_from_slice(&h0);
                OK
            }
            Err(e) => map_storage_err(e),
        }
    } else {
        let Ok(input) = slice_input(input_buf, arg0) else {
            return ERR_INVALID_INPUT;
        };
        if input.len() < 41 {
            return ERR_INVALID_INPUT;
        }
        let Ok(tag) = WireTag::from_u8(input[0]) else {
            return ERR_INVALID_INPUT;
        };
        let prev_seq = u64::from_le_bytes([
            input[1], input[2], input[3], input[4], input[5], input[6], input[7], input[8],
        ]);
        let mut prev_hash = [0u8; 32];
        prev_hash.copy_from_slice(&input[9..41]);
        match DeltaLog::encode_next_frame(
            tag,
            prev_seq,
            prev_hash,
            &input[41..],
            &WASM_STORAGE_LIMITS,
        ) {
            Ok((new_seq, new_hash, frame)) => {
                result_buf.clear();
                result_buf.extend_from_slice(&new_seq.to_le_bytes());
                result_buf.extend_from_slice(&new_hash);
                result_buf.extend_from_slice(&frame);
                OK
            }
            Err(e) => map_storage_err(e),
        }
    }
}

#[allow(clippy::too_many_lines)]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn dispatch_call(
    rt: &mut Runtime,
    op: u32,
    handle: u32,
    arg0: u32,
    arg1: u32,
    val0: u64,
    val1: u64,
) -> i32 {
    match op {
        OP_CAPABILITIES => {
            let mut caps = CAP_MERKLE;
            if cfg!(feature = "sync-slice") {
                caps |= CAP_SYNC_SLICE;
            }
            if cfg!(feature = "doc") {
                caps |= CAP_DOC;
            }
            if cfg!(feature = "storage") {
                caps |= CAP_STORAGE;
            }
            caps
        }
        OP_CREATE => {
            let entry = match arg0 {
                KIND_AWORSET => Entry::DotMap(DotMapKind::AwOrSet, ByteMap::new()),
                KIND_MVREG => Entry::DotMap(DotMapKind::MvReg, ByteMap::new()),
                KIND_LWWMAP => Entry::DotMap(DotMapKind::LwwMap, ByteMap::new()),
                KIND_FUGUE => Entry::Fugue(Fugue::new()),
                #[cfg(feature = "doc")]
                KIND_DOCMAP => Entry::DocMap(DocMap::new()),
                _ => return ERR_INVALID_INPUT,
            };
            rt.alloc_handle(entry)
        }
        OP_FREE => rt.free_handle(handle),
        OP_STABILITY_CREATE | OP_DOC_STABILITY_CREATE => {
            let Ok(peers) = parse_peer_ids(&rt.input_buf, arg0 as usize) else {
                return ERR_INVALID_INPUT;
            };
            let entry = if op == OP_STABILITY_CREATE {
                Entry::Stability(StabilityTracker::new(peers))
            } else {
                #[cfg(feature = "doc")]
                {
                    Entry::DocStability(DocStabilityTracker::new(peers))
                }
                #[cfg(not(feature = "doc"))]
                {
                    return ERR_UNSUPPORTED_FEATURE;
                }
            };
            rt.alloc_handle(entry)
        }
        #[cfg(feature = "doc")]
        OP_DOC_STABILITY_OBSERVE => {
            let Ok(input) = slice_input(&rt.input_buf, arg0) else {
                return ERR_INVALID_INPUT;
            };
            let Ok(report) = DocStabilityReport::decode_from_slice(input) else {
                return ERR_WIRE_DECODE;
            };
            match two_slots_mut(&mut rt.slots, handle, arg1) {
                Ok((Entry::DocStability(tracker), Entry::DocMap(local_doc))) => {
                    i32::from(tracker.observe_from(val0, &report, local_doc))
                }
                Ok(_) => ERR_INVALID_HANDLE,
                Err(code) => code,
            }
        }
        OP_FUGUE_COMPACT_TOMBSTONES | OP_DOC_COMPACT => {
            let encoded = match two_slots_mut(&mut rt.slots, handle, arg0) {
                Ok((Entry::Fugue(fugue), Entry::Stability(tracker)))
                    if op == OP_FUGUE_COMPACT_TOMBSTONES =>
                {
                    fugue.compact_tombstones(tracker).encode_to_vec()
                }
                #[cfg(feature = "doc")]
                Ok((Entry::DocMap(doc), Entry::DocStability(tracker))) if op == OP_DOC_COMPACT => {
                    doc.compact_tombstones(tracker).encode_to_vec()
                }
                Ok(_) => return ERR_INVALID_HANDLE,
                Err(code) => return code,
            };
            store_encoded(&mut rt.result_buf, encoded)
        }
        #[cfg(feature = "storage")]
        OP_DELTALOG_INIT | OP_DELTALOG_APPEND => {
            dispatch_storage_stateless(&rt.input_buf, &mut rt.result_buf, op, arg0, arg1, val0)
        }
        _ => {
            let entry = match slot_get_mut(&mut rt.slots, handle) {
                Ok(e) => e,
                Err(code) => return code,
            };
            match op {
                OP_APPLY_DELTA => {
                    let Ok(input) = slice_input(&rt.input_buf, arg0) else {
                        return ERR_INVALID_INPUT;
                    };
                    match apply_or_validate_delta(entry, input, true) {
                        Ok(()) => OK,
                        Err(code) => code,
                    }
                }
                OP_ENCODE
                | OP_DIGEST
                | OP_DELTA_SINCE
                | OP_MERKLE_DIGEST
                | OP_DIGEST_BUCKETS
                | OP_DELTA_SINCE_BUCKETS => {
                    dispatch_sync_on_entry(entry, &rt.input_buf, &mut rt.result_buf, op, arg0, arg1)
                }
                #[cfg(feature = "storage")]
                OP_SNAPSHOT_ENCODE
                | OP_SNAPSHOT_RESTORE
                | OP_DELTALOG_REPLAY
                | OP_DELTALOG_REPLAY_SEGMENT => dispatch_storage_on_entry(
                    entry,
                    &rt.input_buf,
                    &mut rt.result_buf,
                    op,
                    arg0,
                    arg1,
                    val0,
                ),
                _ => match entry {
                    Entry::DotMap(kind, map) => dispatch_dotmap(
                        *kind,
                        map,
                        &rt.input_buf,
                        &mut rt.result_buf,
                        op,
                        arg0,
                        arg1,
                        val0,
                        val1,
                    ),
                    Entry::Fugue(fugue) => dispatch_fugue(
                        fugue,
                        &rt.input_buf,
                        &mut rt.result_buf,
                        op,
                        arg0,
                        arg1,
                        val0,
                    ),
                    #[cfg(feature = "doc")]
                    Entry::DocMap(doc) => dispatch_docmap(
                        doc,
                        &rt.input_buf,
                        &mut rt.result_buf,
                        op,
                        arg0,
                        arg1,
                        val0,
                        val1,
                    ),
                    Entry::Stability(tracker) => match op {
                        OP_LEN => to_i32(tracker.peer_count()),
                        OP_STABILITY_OBSERVE => {
                            let Ok(input) = slice_input(&rt.input_buf, arg0) else {
                                return ERR_INVALID_INPUT;
                            };
                            let Ok(report) = StabilityReport::decode_from_slice(input) else {
                                return ERR_WIRE_DECODE;
                            };
                            i32::from(tracker.observe_from(val0, &report))
                        }
                        _ => ERR_INVALID_HANDLE,
                    },
                    #[cfg(feature = "doc")]
                    Entry::DocStability(tracker) => match op {
                        OP_LEN => to_i32(tracker.peer_count()),
                        _ => ERR_INVALID_HANDLE,
                    },
                },
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static RUNTIME_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    #[allow(clippy::cast_sign_loss)]
    fn stale_handles_never_revive_after_generation_exhaustion() {
        let _serial = RUNTIME_TESTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let first = crdt_call(OP_CREATE, 0, KIND_FUGUE, 0, 0, 0);
        assert!(first > 0);
        let first = first as u32;
        let (_, first_slot) = unpack_handle(first).unwrap();
        assert_eq!(crdt_call(OP_FREE, first, 0, 0, 0, 0), OK);
        let mut last_on_slot = first;
        for _ in 0..=MAX_GENERATION {
            let h = crdt_call(OP_CREATE, 0, KIND_LWWMAP, 0, 0, 0) as u32;
            assert_ne!(h, first, "stale handle revived");
            assert_eq!(crdt_call(OP_LEN, first, 0, 0, 0, 0), ERR_INVALID_HANDLE);
            if unpack_handle(h).unwrap().1 == first_slot {
                last_on_slot = h;
            }
            assert_eq!(crdt_call(OP_FREE, h, 0, 0, 0, 0), OK);
        }
        let h = crdt_call(OP_CREATE, 0, KIND_FUGUE, 0, 0, 0) as u32;
        assert_ne!(unpack_handle(h).unwrap().1, first_slot);
        assert_eq!(
            crdt_call(OP_LEN, last_on_slot, 0, 0, 0, 0),
            ERR_INVALID_HANDLE
        );
        assert_eq!(crdt_call(OP_FREE, h, 0, 0, 0, 0), OK);
    }

    #[test]
    fn oversized_input_is_refused_not_trapped() {
        let _serial = RUNTIME_TESTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(wasm_input_prepare((MAX_STAGED_INPUT_BYTES + 1) as u32), 0);
        assert_eq!(wasm_last_error(), ERR_RESOURCE_LIMIT);
        let h = crdt_call(OP_CREATE, 0, KIND_FUGUE, 0, 0, 0);
        assert!(h > 0);
        let h = u32::try_from(h).unwrap();
        let len = MAX_WASM_INPUT_BYTES + 1;
        assert_ne!(wasm_input_prepare(u32::try_from(len).unwrap()), 0);
        assert_eq!(
            crdt_call(OP_APPLY_DELTA, h, u32::try_from(len).unwrap(), 0, 0, 0),
            ERR_RESOURCE_LIMIT
        );
        assert_eq!(crdt_call(OP_FREE, h, 0, 0, 0, 0), OK);
    }

    #[test]
    fn utf8_validator_matches_core_str_on_edge_cases() {
        let cases: &[&[u8]] = &[
            b"",
            b"hello world",
            "café 🚀 日本語".as_bytes(),
            &[0xC0, 0xAF],
            &[0xC1, 0xBF],
            &[0xE0, 0x80, 0xAF],
            &[0xED, 0xA0, 0x80],
            &[0xED, 0xBF, 0xBF],
            &[0xF0, 0x80, 0x80, 0x80],
            &[0xF4, 0x90, 0x80, 0x80],
            &[0x80],
            &[0xC2],
            &[0xE2, 0x82],
            &[0xF0, 0x9F, 0x98],
            &[0xF4, 0x8F, 0xBF, 0xBF],
            &[0xED, 0x9F, 0xBF],
            &[0xEE, 0x80, 0x80],
        ];
        for &bytes in cases {
            assert_eq!(
                is_valid_utf8(bytes),
                core::str::from_utf8(bytes).is_ok(),
                "mismatch for {bytes:?}"
            );
        }
    }

    fn to_hex(bytes: &[u8]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            out.push(char::from(HEX[usize::from(b >> 4)]));
            out.push(char::from(HEX[usize::from(b & 0x0F)]));
        }
        out
    }

    fn stage_bytes(bytes: &[u8]) -> u32 {
        let ptr = wasm_input_prepare(u32::try_from(bytes.len()).unwrap());
        if !bytes.is_empty() {
            assert_ne!(ptr, 0);
            state_lock::with_runtime((), |rt| {
                rt.input_buf[..bytes.len()].copy_from_slice(bytes);
            });
        }
        u32::try_from(bytes.len()).unwrap()
    }

    fn read_result() -> Vec<u8> {
        state_lock::with_runtime(Vec::new(), |rt| rt.result_buf.clone())
    }

    #[test]
    fn capabilities_and_feature_gating_are_fail_closed_and_budget_exempt() {
        let _serial = RUNTIME_TESTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(op_live_halves(OP_CAPABILITIES, 0), 0);
        let caps = crdt_call(OP_CAPABILITIES, 0, 0, 0, 0, 0);
        assert_ne!(caps & CAP_MERKLE, 0);
        assert_eq!((caps & CAP_SYNC_SLICE) != 0, cfg!(feature = "sync-slice"));
        assert_eq!((caps & CAP_DOC) != 0, cfg!(feature = "doc"));
        assert_eq!((caps & CAP_STORAGE) != 0, cfg!(feature = "storage"));

        if !cfg!(feature = "doc") {
            assert_eq!(
                crdt_call(OP_CREATE, 0, KIND_DOCMAP, 0, 0, 0),
                ERR_UNSUPPORTED_FEATURE
            );
            assert_eq!(
                crdt_call(OP_DOC_STABILITY_CREATE, 0, 1, 0, 0, 0),
                ERR_UNSUPPORTED_FEATURE
            );
        }
        if !cfg!(feature = "storage") {
            assert_eq!(
                crdt_call(OP_SNAPSHOT_ENCODE, 0, 0, 0, 0, 0),
                ERR_UNSUPPORTED_FEATURE
            );
            assert_eq!(
                crdt_call(OP_DELTALOG_REPLAY_SEGMENT, 0, 0, 0, 0, 0),
                ERR_UNSUPPORTED_FEATURE
            );
        }
        if !cfg!(feature = "sync-slice") {
            assert_eq!(
                crdt_call(OP_DIGEST_BUCKETS, 0, 4, 1, 0, 0),
                ERR_UNSUPPORTED_FEATURE
            );
            assert_eq!(
                crdt_call(OP_DELTA_SINCE_BUCKETS, 0, 0, 0, 0, 0),
                ERR_UNSUPPORTED_FEATURE
            );
        }
    }

    #[test]
    fn merkle_digest_matches_native_level_order_tree() {
        let _serial = RUNTIME_TESTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let h = u32::try_from(crdt_call(OP_CREATE, 0, KIND_AWORSET, 0, 0, 0)).unwrap();
        let mut native = delta_crdt::AwOrSet::<String>::new();
        for (r, item) in [(1u64, "a"), (2, "b"), (7, "c")] {
            let _ = native.insert(r, item.to_string()).unwrap();
            let len = stage_bytes(item.as_bytes());
            assert_eq!(crdt_call(OP_AWORSET_INSERT, h, len, 0, r, 0), OK);
        }
        assert_eq!(crdt_call(OP_MERKLE_DIGEST, h, 4, 0, 0, 0), OK);
        let raw = read_result();
        let expected = native.merkle_tree(4).unwrap();
        assert_eq!(raw[0], 4);
        let count = usize::from(u16::from_le_bytes([raw[1], raw[2]]));
        assert_eq!(count, expected.nodes().len());
        assert_eq!(raw.len(), 3 + count * 32);
        for (i, node) in expected.nodes().iter().enumerate() {
            assert_eq!(&raw[3 + i * 32..3 + (i + 1) * 32], node);
        }
        assert_eq!(crdt_call(OP_FREE, h, 0, 0, 0, 0), OK);
    }

    #[test]
    fn delta_since_buckets_matches_delta_since_budget_limits() {
        assert_eq!(
            op_input_limits(OP_DELTA_SINCE_BUCKETS),
            op_input_limits(OP_DELTA_SINCE)
        );
        assert_eq!(op_live_halves(OP_DELTA_SINCE_BUCKETS, 1024), 3);
        assert_eq!(op_live_halves(OP_DELTA_SINCE_BUCKETS, 0), 6);
        assert_eq!(op_live_halves(OP_SNAPSHOT_ENCODE, 0), 3);
        assert_eq!(op_live_halves(OP_DOC_COMPACT, 0), 4);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn canonical_v02_wire_vectors_and_same_dot_reference_vectors() {
        use delta_crdt::{
            AwOrSet, DeltaLog, DocMap, MvRegister, Snapshot, StorageLimits, SyncFrame,
        };

        // 1. Canonical v0.2 wire vectors shared with TypeScript SDK tests.
        let mut doc = DocMap::new();
        let _ = doc.put_lww(1, &["meta", "k"], b"v".to_vec(), 7).unwrap();
        let _ = doc.set_insert(1, &["tags"], "ok").unwrap();
        let _ = doc.text_insert(1, &["body"], 0, 'A').unwrap();
        let doc_wire = doc.encode_to_vec().unwrap();
        assert_eq!(
            to_hex(&doc_wire),
            "44435244010a0101010102020a6d65746100016b00000101010107017609746167730000026f6b0101020000010104626f647901010101010000000101010001000141"
        );

        let doc_rep = doc.stability_report(1);
        let doc_rep_wire = doc_rep.encode_to_vec().unwrap();
        assert_eq!(
            to_hex(&doc_rep_wire),
            "44435244010c01010104626f6479010101010100"
        );

        let hello = SyncFrame::Hello {
            target: WireTag::DocMap,
            depth: 4,
            root_hash: [0x11; 32],
            max_chunk_bytes: 512 * 1024,
        };
        assert_eq!(
            to_hex(&hello.encode_to_vec().unwrap()),
            "444352440109010a041111111111111111111111111111111111111111111111111111111111111111808020"
        );

        let insync = SyncFrame::InSync {
            target: WireTag::DocMap,
            root_hash: [0x22; 32],
        };
        assert_eq!(
            to_hex(&insync.encode_to_vec().unwrap()),
            "444352440109020a2222222222222222222222222222222222222222222222222222222222222222"
        );

        let snap = Snapshot::capture(1, &doc).unwrap();
        let snap_wire = snap.encode_to_vec().unwrap();
        assert_eq!(snap_wire, Snapshot::encode_in_place(1, &doc).unwrap());
        assert_eq!(snap_wire[5], WireTag::Snapshot as u8);
        assert_eq!(snap_wire[6], WireTag::DocMap as u8);
        assert_eq!(to_hex(&snap.digest()), to_hex(&snap_wire[15..47]));

        let mut dlog = DeltaLog::from_snapshot(&snap);
        let d_next = doc.text_insert(1, &["body"], 1, 'B').unwrap();
        let _ = dlog
            .append_delta(&d_next, &StorageLimits::default())
            .unwrap();
        let dlog_wire = dlog.encode_to_vec().unwrap();
        assert_eq!(dlog_wire[5], WireTag::DeltaLog as u8);
        assert_eq!(dlog_wire[6], WireTag::DocMap as u8);

        // 2. Adversarial same-dot collision reference vectors for native-vs-WASM differential parity.
        let mut aw_a = AwOrSet::<String>::new();
        let _ = aw_a.insert(1, "alpha".to_string()).unwrap();
        let mut aw_b = AwOrSet::<String>::new();
        let _ = aw_b.insert(1, "beta".to_string()).unwrap();
        assert_eq!(aw_a.merged(&aw_b), aw_b.merged(&aw_a));
        assert_eq!(
            to_hex(&aw_a.merged(&aw_b).encode_to_vec().unwrap()),
            "444352440102010101010100"
        );

        let mut mv_a = MvRegister::<String>::new();
        let _ = mv_a.write(1, "alpha".to_string()).unwrap();
        let mut mv_b = MvRegister::<String>::new();
        let _ = mv_b.write(1, "beta".to_string()).unwrap();
        assert_eq!(mv_a.merged(&mv_b), mv_b.merged(&mv_a));
        assert_eq!(
            to_hex(&mv_a.merged(&mv_b).encode_to_vec().unwrap()),
            "44435244010301010101010101010462657461"
        );

        let mut lw_a = LwwMap::<String, String>::new();
        let _ = lw_a
            .put(1, "k".to_string(), "alpha".to_string(), 10)
            .unwrap();
        let mut lw_b = LwwMap::<String, String>::new();
        let _ = lw_b
            .put(1, "k".to_string(), "beta".to_string(), 10)
            .unwrap();
        assert_eq!(lw_a.merged(&lw_b), lw_b.merged(&lw_a));
        assert_eq!(
            to_hex(&lw_a.merged(&lw_b).encode_to_vec().unwrap()),
            "444352440104010101010101016b0101010a0462657461"
        );

        let mut fg_a = Fugue::<char>::new();
        let _ = fg_a.insert(1, 0, 'A').unwrap();
        let mut fg_b = Fugue::<char>::new();
        let _ = fg_b.insert(1, 0, 'B').unwrap();
        assert_eq!(fg_a.merged(&fg_b), fg_b.merged(&fg_a));
        assert_eq!(
            to_hex(&fg_a.merged(&fg_b).encode_to_vec().unwrap()),
            "44435244010501010101010000000101010001000142"
        );

        let mut dm_a = DocMap::new();
        let _ = dm_a.put_lww(1, &["k"], b"alpha".to_vec(), 10).unwrap();
        let _ = dm_a.text_insert(1, &["t"], 0, 'A').unwrap();
        let mut dm_b = DocMap::new();
        let _ = dm_b.put_lww(1, &["k"], b"beta".to_vec(), 10).unwrap();
        let _ = dm_b.text_insert(1, &["t"], 0, 'B').unwrap();
        assert_eq!(dm_a.merged(&dm_b), dm_b.merged(&dm_a));
        assert_eq!(
            to_hex(&dm_a.merged(&dm_b).encode_to_vec().unwrap()),
            "44435244010a010101010101046b0000010101010a04626574610101017401010101010000000101010001000142"
        );
    }

    #[cfg(feature = "full")]
    #[test]
    fn full_host_docmap_storage_and_sync_slice_roundtrip() {
        let _serial = RUNTIME_TESTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let h1 = u32::try_from(crdt_call(OP_CREATE, 0, KIND_DOCMAP, 0, 0, 0)).unwrap();
        let h2 = u32::try_from(crdt_call(OP_CREATE, 0, KIND_DOCMAP, 0, 0, 0)).unwrap();

        // Stage ["meta", "k"] + len(1) + b"v"
        let mut put_in = vec![2u8];
        put_in.extend_from_slice(&4u32.to_le_bytes());
        put_in.extend_from_slice(b"meta");
        put_in.extend_from_slice(&1u32.to_le_bytes());
        put_in.extend_from_slice(b"k");
        put_in.extend_from_slice(&1u32.to_le_bytes());
        put_in.extend_from_slice(b"v");
        let len = stage_bytes(&put_in);
        assert_eq!(crdt_call(OP_DOC_PUT_LWW, h1, len, 0, 1, 7), OK);
        let d_put = read_result();

        // Snapshot encode + restore into h2
        assert_eq!(crdt_call(OP_SNAPSHOT_ENCODE, h1, 0, 0, 1, 0), OK);
        let snap = read_result();
        let slen = stage_bytes(&snap);
        assert_eq!(crdt_call(OP_SNAPSHOT_RESTORE, h2, slen, 0, 0, 0), OK);

        // DeltaLog init + append + header tag rejection + replay segment
        assert_eq!(
            crdt_call(
                OP_DELTALOG_INIT,
                0,
                u32::from(WireTag::DocMap as u8),
                0,
                0,
                0
            ),
            OK
        );
        let init_out = read_result();
        assert_eq!(init_out.len(), DELTA_LOG_HEADER_LEN + 32);
        let mut h0 = [0u8; 32];
        h0.copy_from_slice(&init_out[DELTA_LOG_HEADER_LEN..]);

        let mut app_in = Vec::new();
        app_in.push(WireTag::DocMap as u8);
        app_in.extend_from_slice(&0u64.to_le_bytes());
        app_in.extend_from_slice(&h0);
        app_in.extend_from_slice(&d_put);
        let alen = stage_bytes(&app_in);
        assert_eq!(crdt_call(OP_DELTALOG_APPEND, 0, alen, 0, 0, 0), OK);
        let app_out = read_result();
        let frame = &app_out[40..];

        // Wrong payload tag inside OP_DELTALOG_APPEND must be rejected fail-closed.
        let mut bad_app = Vec::new();
        bad_app.push(WireTag::DocMap as u8);
        bad_app.extend_from_slice(&0u64.to_le_bytes());
        bad_app.extend_from_slice(&h0);
        bad_app.extend_from_slice(b"DCRD\x01\x02\x00\x00");
        let blen = stage_bytes(&bad_app);
        assert_eq!(
            crdt_call(OP_DELTALOG_APPEND, 0, blen, 0, 0, 0),
            ERR_WIRE_DECODE
        );

        // Segment replay from (0, h0) into a fresh DocMap handle.
        let h3 = u32::try_from(crdt_call(OP_CREATE, 0, KIND_DOCMAP, 0, 0, 0)).unwrap();
        let mut seg_in = Vec::new();
        seg_in.extend_from_slice(&h0);
        seg_in.extend_from_slice(frame);
        let rlen = stage_bytes(&seg_in);
        assert_eq!(crdt_call(OP_DELTALOG_REPLAY_SEGMENT, h3, rlen, 0, 0, 0), 1);
        assert_eq!(crdt_call(OP_ENCODE, h1, 0, 0, 0, 0), OK);
        let enc1 = read_result();
        assert_eq!(crdt_call(OP_ENCODE, h3, 0, 0, 0, 0), OK);
        assert_eq!(read_result(), enc1);

        assert_eq!(crdt_call(OP_FREE, h1, 0, 0, 0, 0), OK);
        assert_eq!(crdt_call(OP_FREE, h2, 0, 0, 0, 0), OK);
        assert_eq!(crdt_call(OP_FREE, h3, 0, 0, 0, 0), OK);
    }

    #[cfg(feature = "full")]
    #[test]
    fn full_host_atomic_replay_and_bucket_slice_sync() {
        let _serial = RUNTIME_TESTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let h_a = u32::try_from(crdt_call(OP_CREATE, 0, KIND_AWORSET, 0, 0, 0)).unwrap();
        let h_b = u32::try_from(crdt_call(OP_CREATE, 0, KIND_AWORSET, 0, 0, 0)).unwrap();

        let len = stage_bytes(b"hello");
        assert_eq!(crdt_call(OP_AWORSET_INSERT, h_a, len, 0, 1, 0), OK);
        let d1 = read_result();

        // Bucket slice digest + delta_since_buckets syncs h_a -> h_b.
        let b_idx = delta_crdt::bucket_of(1, 4);
        let b_len = stage_bytes(&b_idx.to_le_bytes());
        assert_eq!(b_len, 2);
        assert_eq!(crdt_call(OP_DIGEST_BUCKETS, h_b, 4, 1, 0, 0), OK);
        let empty_slice = read_result();

        let mut slice_in = vec![4u8];
        slice_in.extend_from_slice(&1u16.to_le_bytes());
        slice_in.extend_from_slice(&b_idx.to_le_bytes());
        slice_in.extend_from_slice(&empty_slice);
        let slen = stage_bytes(&slice_in);
        assert_eq!(crdt_call(OP_DELTA_SINCE_BUCKETS, h_a, slen, 4096, 0, 0), OK);
        let sync_delta = read_result();
        let dlen = stage_bytes(&sync_delta);
        assert_eq!(crdt_call(OP_APPLY_DELTA, h_b, dlen, 0, 0, 0), OK);
        assert_eq!(crdt_call(OP_LEN, h_b, 0, 0, 0, 0), 1);

        // Atomic replay: record 1 valid, record 2 has valid header tag but corrupt body -> h_c stays empty!
        let h_c = u32::try_from(crdt_call(OP_CREATE, 0, KIND_AWORSET, 0, 0, 0)).unwrap();
        let (mut raw_log, h0) = DeltaLog::encode_header(WireTag::AwOrSet, 0, [0u8; 32]).unwrap();
        let (s1, h1, f1) =
            DeltaLog::encode_next_frame(WireTag::AwOrSet, 0, h0, &d1, &WASM_STORAGE_LIMITS)
                .unwrap();
        let corrupt = [
            b'D',
            b'C',
            b'R',
            b'D',
            0x01,
            WireTag::AwOrSet as u8,
            0xFF,
            0xFF,
        ];
        let (_s2, _h2, f2) =
            DeltaLog::encode_next_frame(WireTag::AwOrSet, s1, h1, &corrupt, &WASM_STORAGE_LIMITS)
                .unwrap();
        raw_log.extend_from_slice(&f1);
        raw_log.extend_from_slice(&f2);
        let rlen = stage_bytes(&raw_log);
        assert_eq!(
            crdt_call(OP_DELTALOG_REPLAY, h_c, rlen, 0, 0, 0),
            ERR_WIRE_DECODE
        );
        assert_eq!(crdt_call(OP_LEN, h_c, 0, 0, 0, 0), 0);

        assert_eq!(crdt_call(OP_FREE, h_a, 0, 0, 0, 0), OK);
        assert_eq!(crdt_call(OP_FREE, h_b, 0, 0, 0, 0), OK);
        assert_eq!(crdt_call(OP_FREE, h_c, 0, 0, 0, 0), OK);
    }

    #[cfg(feature = "full")]
    #[test]
    fn full_host_doc_stability_ignores_absent_junk_paths() {
        let _serial = RUNTIME_TESTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let h_doc = u32::try_from(crdt_call(OP_CREATE, 0, KIND_DOCMAP, 0, 0, 0)).unwrap();
        let peers = [1u64, 2u64];
        let mut peer_bytes = Vec::new();
        for p in peers {
            peer_bytes.extend_from_slice(&p.to_le_bytes());
        }
        let plen = stage_bytes(&peer_bytes);
        assert_eq!(plen, 16);
        let h_tr = u32::try_from(crdt_call(OP_DOC_STABILITY_CREATE, 0, 2, 0, 0, 0)).unwrap();

        let mut junk = DocMap::new();
        let _ = junk.text_insert(2, &["absent-junk"], 0, 'x').unwrap();
        let junk_rep = junk.stability_report(2).encode_to_vec().unwrap();
        let jlen = stage_bytes(&junk_rep);
        assert_eq!(
            crdt_call(OP_DOC_STABILITY_OBSERVE, h_tr, jlen, h_doc, 2, 0),
            0
        );

        assert_eq!(crdt_call(OP_FREE, h_tr, 0, 0, 0, 0), OK);
        assert_eq!(crdt_call(OP_FREE, h_doc, 0, 0, 0, 0), OK);
    }

    #[cfg(feature = "full")]
    #[test]
    fn full_host_deltalog_verify_only_and_record_size_cap() {
        let _serial = RUNTIME_TESTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(MAX_WASM_DELTALOG_RECORD_BYTES, 1_048_491);

        let h_src = u32::try_from(crdt_call(OP_CREATE, 0, KIND_AWORSET, 0, 0, 0)).unwrap();
        let h_dst = u32::try_from(crdt_call(OP_CREATE, 0, KIND_AWORSET, 0, 0, 0)).unwrap();

        let elem = b"verified-not-applied";
        let elem_len = stage_bytes(elem);
        assert_eq!(crdt_call(OP_AWORSET_INSERT, h_src, elem_len, 0, 1, 0), OK);
        let d1 = read_result();

        // Build header + frame via WASM stateless ops.
        assert_eq!(
            crdt_call(OP_DELTALOG_INIT, 0, WireTag::AwOrSet as u32, 0, 0, 0),
            OK
        );
        let init_res = read_result();
        let hdr = &init_res[..DELTA_LOG_HEADER_LEN];
        let h0 = &init_res[DELTA_LOG_HEADER_LEN..DELTA_LOG_HEADER_LEN + 32];

        let mut app_in = Vec::with_capacity(41 + d1.len());
        app_in.push(WireTag::AwOrSet as u8);
        app_in.extend_from_slice(&0u64.to_le_bytes());
        app_in.extend_from_slice(h0);
        app_in.extend_from_slice(&d1);
        let alen = stage_bytes(&app_in);
        assert_eq!(crdt_call(OP_DELTALOG_APPEND, 0, alen, 0, 0, 0), OK);
        let app_out = read_result();
        let frame1 = &app_out[40..];

        let mut log = Vec::new();
        log.extend_from_slice(hdr);
        log.extend_from_slice(frame1);

        // arg1 = 2 (verify_only, strict) validates without mutating h_dst.
        let llen = stage_bytes(&log);
        assert_eq!(crdt_call(OP_DELTALOG_REPLAY, h_dst, llen, 2, 0, 0), 1);
        assert_eq!(crdt_call(OP_LEN, h_dst, 0, 0, 0, 0), 0);

        // arg1 = 4 (invalid flag bit) fails closed with ERR_INVALID_INPUT.
        let llen2 = stage_bytes(&log);
        assert_eq!(
            crdt_call(OP_DELTALOG_REPLAY, h_dst, llen2, 4, 0, 0),
            ERR_INVALID_INPUT
        );

        // arg1 = 0 applies cleanly.
        let llen3 = stage_bytes(&log);
        assert_eq!(crdt_call(OP_DELTALOG_REPLAY, h_dst, llen3, 0, 0, 0), 1);
        assert_eq!(crdt_call(OP_LEN, h_dst, 0, 0, 0, 0), 1);

        // OP_DELTALOG_APPEND rejects a 1,048,492 B payload with ERR_RESOURCE_LIMIT.
        let mut oversized = Vec::with_capacity(41 + MAX_WASM_DELTALOG_RECORD_BYTES + 1);
        oversized.push(WireTag::AwOrSet as u8);
        oversized.extend_from_slice(&0u64.to_le_bytes());
        oversized.extend_from_slice(h0);
        oversized.extend_from_slice(&[b'D', b'C', b'R', b'D', 0x01, WireTag::AwOrSet as u8]);
        oversized.resize(41 + MAX_WASM_DELTALOG_RECORD_BYTES + 1, 0);
        let olen = stage_bytes(&oversized);
        assert_eq!(
            crdt_call(OP_DELTALOG_APPEND, 0, olen, 0, 0, 0),
            ERR_RESOURCE_LIMIT
        );

        assert_eq!(crdt_call(OP_FREE, h_src, 0, 0, 0, 0), OK);
        assert_eq!(crdt_call(OP_FREE, h_dst, 0, 0, 0, 0), OK);
    }
}
