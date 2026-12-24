//! Compact (`< 60 KiB`) zero-dependency WebAssembly C-ABI bindings for `delta-crdt`.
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

use delta_crdt::{
    CausalContext, CausalDigest, ContextError, DeltaCrdt, Dot, Fugue, FugueDigest, FugueError,
    JoinSemilattice, LwwMap, LwwValue, StabilityReport, StabilityTracker, WireDecode, WireEncode,
    WireError, WireReader, WireTag, WireWriter,
};

const MAX_HANDLES: usize = 4096;
const MAX_STABILITY_PEERS: usize = 4096;

const KIND_AWORSET: u32 = 1;
const KIND_MVREG: u32 = 2;
const KIND_LWWMAP: u32 = 3;
const KIND_FUGUE: u32 = 4;

const OP_CREATE: u32 = 1;
const OP_FREE: u32 = 2;
const OP_ENCODE: u32 = 3;
const OP_APPLY_DELTA: u32 = 4;
const OP_DIGEST: u32 = 5;
const OP_DELTA_SINCE: u32 = 6;
const OP_LEN: u32 = 7;
const OP_TOMBSTONE_COUNT: u32 = 8;

const OP_AWORSET_INSERT: u32 = 10;
const OP_AWORSET_REMOVE: u32 = 11;
const OP_AWORSET_CONTAINS: u32 = 12;
const OP_AWORSET_ELEMENTS: u32 = 13;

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
/// Worst-case encoded bytes of one Fugue node: three 20-byte dots, four
/// flag bytes, a char, plus its dot's interval in the chunk's contexts.
const FUGUE_NODE_WIRE_BYTES: usize = 136;
/// Worst-case per-value wire overhead of a dot-store entry (dot, timestamp,
/// length prefixes, key prefix, and its dot's context interval).
const WIRE_ITEM_OVERHEAD: usize = 96;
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
        // Retire the slot rather than wrap, so a stale handle never revives.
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

fn slice_input(input_buf: &[u8], len: u32) -> Result<&[u8], i32> {
    let n = len as usize;
    if n > input_buf.len() {
        return Err(ERR_INVALID_INPUT);
    }
    Ok(&input_buf[..n])
}

/// Safe RFC 3629 UTF-8 byte sequence validator (eliminates ~1 KB of
/// prebuilt `core::str::from_utf8` SIMD lookup tables from compact WASM).
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn is_valid_utf8(bytes: &[u8]) -> bool {
    let mut i = 0usize;
    while i < bytes.len() {
        let b0 = bytes[i];
        if b0 < 0x80 {
            i += 1;
            continue;
        }
        let (width, min_b1, max_b1) = match b0 {
            0xC2..=0xDF => (2, 0x80u8, 0xBFu8),
            0xE0 => (3, 0xA0, 0xBF),
            0xE1..=0xEC | 0xEE..=0xEF => (3, 0x80, 0xBF),
            0xED => (3, 0x80, 0x9F),
            0xF0 => (4, 0x90, 0xBF),
            0xF1..=0xF3 => (4, 0x80, 0xBF),
            0xF4 => (4, 0x80, 0x8F),
            _ => return false,
        };
        if i + width > bytes.len() {
            return false;
        }
        let b1 = bytes[i + 1];
        if b1 < min_b1 || b1 > max_b1 {
            return false;
        }
        if width >= 3 && (bytes[i + 2] & 0xC0) != 0x80 {
            return false;
        }
        if width == 4 && (bytes[i + 3] & 0xC0) != 0x80 {
            return false;
        }
        i += width;
    }
    true
}

/// Decodes UTF-8 already accepted by [`is_valid_utf8`] into scalars
/// (avoids pulling `core::str` decoding tables into the module).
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
fn encode_dot_map(kind: DotMapKind, map: &ByteMap) -> Result<Vec<u8>, WireError> {
    let mut w = WireWriter::begin(kind.wire_tag())?;
    map.context().encode_body(&mut w)?;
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

/// Returns `true` when the heap can absorb `input_len` bytes of worst-case
/// decode expansion, `extra` bytes of call-specific scratch, and
/// `live_halves / 2` times everything currently live.
///
/// Merges and other growing calls use `3x` the live heap (a growing `Vec`
/// briefly holds its old and doubled buffers, and merges / rebuilds allocate
/// state-sized scratch); local inserts use `4x`. Reads, exports, bounded
/// `delta_since` and shrinking edits use `1.5x`, so a document that reached
/// a growth limit can still be read, exported, synced out in chunks, edited
/// down and freed: the largest state a single permitted growing call can
/// leave behind (about 35 MiB) still passes the `1.5x` check.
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
        OP_DELTA_SINCE | OP_STABILITY_OBSERVE => (MAX_STAGED_INPUT_BYTES, CONTEXT_EXPANSION),
        OP_FUGUE_INSERT_TEXT => (MAX_LOCAL_INPUT_BYTES, TEXT_INSERT_EXPANSION),
        OP_AWORSET_INSERT | OP_MVREG_WRITE | OP_LWWMAP_PUT => {
            (MAX_LOCAL_INPUT_BYTES, DECODE_EXPANSION)
        }
        _ => (MAX_WASM_INPUT_BYTES, DECODE_EXPANSION),
    }
}

/// Live-heap multiplier (in halves) required by `op`; `0` means exempt.
/// A bounded `delta_since` (`arg1 > 0`) only copies one chunk, so it is a
/// read; an unbounded one may copy the whole state.
const fn op_live_halves(op: u32, arg1: u32) -> usize {
    match op {
        OP_DELTA_SINCE if arg1 > 0 => 3,
        OP_FREE | OP_LEN | OP_TOMBSTONE_COUNT | OP_FUGUE_NODE_COUNT => 0,
        OP_CREATE
        | OP_ENCODE
        | OP_DIGEST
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
        | OP_STABILITY_OBSERVE => 3,
        // GC needs about half the state as scratch and then shrinks it.
        OP_FUGUE_COMPACT_TOMBSTONES => 4,
        // Local edits stop one notch earlier than remote merges, so any
        // document built locally can still be received, chunk by chunk, by
        // a fresh peer under the merge rule.
        OP_AWORSET_INSERT | OP_MVREG_WRITE | OP_LWWMAP_PUT | OP_FUGUE_INSERT_CHAR
        | OP_FUGUE_INSERT_TEXT => 8,
        _ => 6,
    }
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

/// Byte budget of one `delta_since` chunk from `arg1` (`0` = unlimited),
/// clamped so a chunk always fits a peer's [`MAX_WASM_INPUT_BYTES`] cap.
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

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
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
        OP_ENCODE => return store_encoded(result_buf, encode_dot_map(kind, map)),
        OP_APPLY_DELTA => {
            let Ok(input) = slice_input(input_buf, arg0) else {
                return ERR_INVALID_INPUT;
            };
            let Ok(delta) = decode_dot_map(kind, input) else {
                return ERR_WIRE_DECODE;
            };
            map.join(&delta);
            return OK;
        }
        OP_DIGEST => return store_encoded(result_buf, encode_dot_map_digest(map)),
        OP_DELTA_SINCE => {
            let Ok(input) = slice_input(input_buf, arg0) else {
                return ERR_INVALID_INPUT;
            };
            let Ok(peer) = CausalDigest::decode_from_slice(input) else {
                return ERR_WIRE_DECODE;
            };
            let unbounded = arg1 == 0;
            let mut budget = chunk_bytes(arg1);
            // Weights are worst-case estimates; still verify the encoded size
            // and halve the budget until the chunk fits a peer's input cap.
            loop {
                let (delta, complete) = map.delta_since_bounded(&peer, budget, |k, lv| {
                    k.len() + lv.value.len() + WIRE_ITEM_OVERHEAD
                });
                let encoded = encode_dot_map(kind, &delta);
                let fits = encoded
                    .as_ref()
                    .is_ok_and(|b| b.len() <= MAX_WASM_INPUT_BYTES);
                if unbounded || fits {
                    let code = store_encoded(result_buf, encoded);
                    return if code == OK && !complete { 1 } else { code };
                }
                if budget <= MIN_CHUNK_BYTES {
                    // Never hand out a chunk the peer would refuse.
                    result_buf.clear();
                    return ERR_RESOURCE_LIMIT;
                }
                budget /= 2;
            }
        }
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
        OP_ENCODE => return store_encoded(result_buf, fugue.encode_to_vec()),
        OP_APPLY_DELTA => {
            let Ok(input) = slice_input(input_buf, arg0) else {
                return ERR_INVALID_INPUT;
            };
            let Ok(delta) = Fugue::<char>::decode_from_slice(input) else {
                return ERR_WIRE_DECODE;
            };
            fugue.join(&delta);
            return OK;
        }
        OP_DIGEST => return store_encoded(result_buf, fugue.digest().encode_to_vec()),
        OP_DELTA_SINCE => {
            let Ok(input) = slice_input(input_buf, arg0) else {
                return ERR_INVALID_INPUT;
            };
            let Ok(peer) = FugueDigest::decode_from_slice(input) else {
                return ERR_WIRE_DECODE;
            };
            let unbounded = arg1 == 0;
            let mut budget = chunk_bytes(arg1);
            loop {
                let (delta, complete) =
                    fugue.delta_since_bounded(&peer, budget, |_| FUGUE_NODE_WIRE_BYTES);
                let encoded = delta.encode_to_vec();
                let fits = encoded
                    .as_ref()
                    .is_ok_and(|b| b.len() <= MAX_WASM_INPUT_BYTES);
                if unbounded || fits {
                    let code = store_encoded(result_buf, encoded);
                    return if code == OK && !complete { 1 } else { code };
                }
                if budget <= MIN_CHUNK_BYTES {
                    // Never hand out a chunk the peer would refuse.
                    result_buf.clear();
                    return ERR_RESOURCE_LIMIT;
                }
                budget /= 2;
            }
        }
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

/// Unified re-entrancy-guarded C-ABI command dispatcher for all CRDT and
/// stability-tracker operations.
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
        let halves = op_live_halves(op, arg1);
        // A bounded sync chunk's own work, and the input of a local edit.
        let chunk_extra = if op == OP_DELTA_SINCE && arg1 > 0 {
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
        // Inputs are single-use; a stale length must not skew the next budget check.
        rt.input_buf.clear();
        code
    })
}

#[allow(clippy::too_many_lines)]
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
        OP_CREATE => {
            let entry = match arg0 {
                KIND_AWORSET => Entry::DotMap(DotMapKind::AwOrSet, ByteMap::new()),
                KIND_MVREG => Entry::DotMap(DotMapKind::MvReg, ByteMap::new()),
                KIND_LWWMAP => Entry::DotMap(DotMapKind::LwwMap, ByteMap::new()),
                KIND_FUGUE => Entry::Fugue(Fugue::new()),
                _ => return ERR_INVALID_INPUT,
            };
            rt.alloc_handle(entry)
        }
        OP_FREE => rt.free_handle(handle),
        OP_STABILITY_CREATE => {
            let count = arg0 as usize;
            let Some(byte_len) = count.checked_mul(8) else {
                return ERR_INVALID_INPUT;
            };
            if count == 0 || count > MAX_STABILITY_PEERS || byte_len > rt.input_buf.len() {
                return ERR_INVALID_INPUT;
            }
            let tracker =
                StabilityTracker::new(rt.input_buf[..byte_len].chunks_exact(8).map(|chunk| {
                    let mut arr = [0u8; 8];
                    arr.copy_from_slice(chunk);
                    u64::from_le_bytes(arr)
                }));
            rt.alloc_handle(Entry::Stability(tracker))
        }
        OP_FUGUE_COMPACT_TOMBSTONES => {
            let (Ok((fg, fi)), Ok((tg, ti))) = (unpack_handle(handle), unpack_handle(arg0)) else {
                return ERR_INVALID_HANDLE;
            };
            if fi == ti || fi >= rt.slots.len() || ti >= rt.slots.len() {
                return ERR_INVALID_HANDLE;
            }
            let (lo, hi) = if fi < ti { (fi, ti) } else { (ti, fi) };
            let (left, right) = rt.slots.split_at_mut(hi);
            let (f_slot, t_slot) = if fi < ti {
                (&mut left[lo], &right[0])
            } else {
                (&mut right[0], &left[lo])
            };
            if f_slot.generation != fg || t_slot.generation != tg {
                return ERR_INVALID_HANDLE;
            }
            let encoded = match (&mut f_slot.entry, &t_slot.entry) {
                (Some(Entry::Fugue(fugue)), Some(Entry::Stability(tracker))) => {
                    fugue.compact_tombstones(tracker).encode_to_vec()
                }
                _ => return ERR_INVALID_HANDLE,
            };
            store_encoded(&mut rt.result_buf, encoded)
        }
        _ => match slot_get_mut(&mut rt.slots, handle) {
            Ok(Entry::DotMap(kind, map)) => dispatch_dotmap(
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
            Ok(Entry::Fugue(fugue)) => dispatch_fugue(
                fugue,
                &rt.input_buf,
                &mut rt.result_buf,
                op,
                arg0,
                arg1,
                val0,
            ),
            Ok(Entry::Stability(tracker)) => match op {
                OP_LEN => to_i32(tracker.peer_count()),
                OP_STABILITY_OBSERVE => {
                    let Ok(input) = slice_input(&rt.input_buf, arg0) else {
                        return ERR_INVALID_INPUT;
                    };
                    let Ok(report) = StabilityReport::decode_from_slice(input) else {
                        return ERR_WIRE_DECODE;
                    };
                    // `val0` carries the authenticated sender replica.
                    i32::from(tracker.observe_from(val0, &report))
                }
                _ => ERR_INVALID_HANDLE,
            },
            Err(code) => code,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The host runtime is one process-wide instance; tests that drive it
    /// must not interleave (they read `last_error` across calls).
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
        // Cycle the same slot through every generation (the old 15-bit
        // counter wrapped after 32,767 cycles and revived `first`).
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
        // The exhausted slot is retired; new handles land elsewhere.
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
        // A digest-sized input stages, but no delta may be that large.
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
            &[0xC0, 0xAF],             // overlong 2-byte '/'
            &[0xC1, 0xBF],             // overlong 2-byte
            &[0xE0, 0x80, 0xAF],       // overlong 3-byte
            &[0xED, 0xA0, 0x80],       // UTF-16 high surrogate U+D800
            &[0xED, 0xBF, 0xBF],       // UTF-16 low surrogate U+DFFF
            &[0xF0, 0x80, 0x80, 0x80], // overlong 4-byte
            &[0xF4, 0x90, 0x80, 0x80], // > U+10FFFF
            &[0x80],                   // stray continuation
            &[0xC2],                   // truncated 2-byte
            &[0xE2, 0x82],             // truncated 3-byte
            &[0xF0, 0x9F, 0x98],       // truncated 4-byte
            &[0xF4, 0x8F, 0xBF, 0xBF], // U+10FFFF (valid max scalar)
            &[0xED, 0x9F, 0xBF],       // U+D7FF (valid just before surrogates)
            &[0xEE, 0x80, 0x80],       // U+E000 (valid just after surrogates)
        ];
        for &bytes in cases {
            assert_eq!(
                is_valid_utf8(bytes),
                core::str::from_utf8(bytes).is_ok(),
                "mismatch for {bytes:?}"
            );
        }
    }
}
