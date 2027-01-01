# `delta-crdt-prop`

Zero-dependency causal delta-state CRDT library (`AW-ORSet`, `MV-Register`, `LWW-Map`, `Fugue` maximal-non-interleaving sequence/text, and nested composable `DocMap` documents) with Merkle anti-entropy (`ContextMerkle` + `SyncSession`) and offline persistence (`Snapshot` + `DeltaLog`). The `#![no_std]` + `alloc` Rust core (`crates/delta-crdt` and `crates/delta-crdt-sim` enforce `#![forbid(unsafe_code)]`, MSRV `1.85.0`) compiles to native Rust and split WebAssembly artifacts: a compact default `< 60 KiB` raw `.wasm` (`57,620` B ≈ `56.27 KiB` raw / `26.88 KiB` gzipped on stable; `60,320` B ≈ `58.91 KiB` on MSRV) plus a `--features full` `.wasm` (`92,043` B ≈ `89.89 KiB` on stable; `95,016` B ≈ `92.79 KiB` on MSRV) carrying bucket-scoped sync slices, `DocMap`, and storage codecs (`unsafe` is confined to `crates/delta-crdt-wasm`'s `wasm32` allocator and C-ABI boundary). Paired with a zero-runtime-dependency TypeScript SDK (`v0.2.0`), deterministic 8-peer chaos and Byzantine convergence proofs, a non-vacuous 14-tag wire/lattice fuzzer, and an `O(n log n)` scaling & adversarial CPU-cost suite.

![delta-crdt-prop v0.2.0 layered architecture](assets/architecture-v02.svg)

## Why Delta-State Causal CRDTs

Full-document CRDT frameworks carry large dependency graphs and multi-hundred-kilobyte WASM bundles when an application only needs embeddable replicated data structures. Lightweight hand-rolled CRDTs, meanwhile, commonly break under real networks in five ways:

1. **Full-state sync overhead:** Naive state-based CRDTs transmit the entire replica on every sync ($O(|S|)$ instead of $O(|\delta|)$), and flat digest exchange grows linearly with replica count even when two peers are already synchronized.
2. **Out-of-order corruption:** Plain contiguous Version Vectors (`Map<ReplicaId, u64>`) lose or corrupt updates when deltas arrive out of order across lossy links.
3. **Concurrent sequence interleaving:** Classic sequence CRDTs (WOOT, LSEQ, Logoot, and backward-typing in RGA) interleave characters when peers concurrently type multi-character bursts at the same cursor.
4. **Unbounded tombstones:** Naive maps and text CRDTs accumulate permanent deletion metadata over long-lived workloads.
5. **Fragile offline persistence:** Unverified snapshots or logs silently corrupt state on torn writes or bit flips.

`delta-crdt-prop` v0.2.0 addresses all five with zero external Rust crates and zero runtime JavaScript dependencies.

## Workspace Structure

- **`crates/delta-crdt`** — `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero-dependency core crate implementing:
  - `CausalContext`: flat sorted interval-set Dotted Version Vector (`(ReplicaId, lo, hi)`) with $O(|\text{intervals}|)$ union/intersection/difference, automatic out-of-order coalescing, replica-bucket filtering (`filter_buckets` / `exclude_buckets` / `all_replicas_in_buckets`), and checked `u64::MAX` overflow protection (`ContextError::SequenceOverflow`).
  - `DeltaBuffer<T>`: bounded anti-entropy outgoing delta buffer that coalesces oldest entries when full to cap memory under prolonged partitions.
  - `hash::Sha256`: zero-dependency `#![no_std]` FIPS 180-4 SHA-256 streaming hasher.
  - `AwOrSet<T>` (`0x02`), `MvRegister<T>` (`0x03`), `LwwMap<K, V>` (`0x04`): zero-tombstone causal CRDTs with bounded chunked anti-entropy (`delta_since_bounded`) and exact `CausalDigest` (`0x06`) deletion soundness.
  - `Fugue<T>` (`0x05`) + `StabilityTracker`: `FugueMax` maximal-non-interleaving sequence/text CRDT (Weidner & Kleppmann, 2023) with linear Kahn combined-DAG causal readiness, `O(n log n)` order-maintenance list rebuilds, `O(n log n)` `clear()`, atomic bulk `insert_slice`, decentralized 2-round causal-stability GC (`compact_tombstones`), and `FugueDigest.orphans` (`0x07`) repair for premature GC.
  - `DocMap` (`0x0A`), `DocDigest` (`0x0B`), `DocStabilityReport` (`0x0C`), `DocStabilityTracker`: nested composable document container combining LWW scalars, add-wins sets, `Fugue<char>` text fields, and recursive maps under bounded canonical NUL-escaped UTF-8 paths (`MAX_DOC_DEPTH = 16`, `MAX_DOC_PATH_BYTES = 4096`, `MAX_DOC_SET_ELEM_BYTES = 65_536`, `MAX_DOC_VALUE_BYTES = 768 KiB`). Range-indexed `BTreeMap` conflict retirement on native delivers `O(depth · log n + m log n)` causal overwrite (including non-map ancestor prefixes), concurrent multi-kind conflict preservation, observed-remove subtrees, and 2-round per-document GC with junk-path anti-starvation.
  - `ContextMerkle`, `MerkleCache`, `SyncFrame` (`0x09`), `SyncSession`: injective replica-bucket Merkle trees (`depth ∈ 1..=8`, `SplitMix64` routing), `state_version`-keyed caching, 1-RTT `Hello` (44 B) → `InSync` (40 B) fast path, 4-ary `Probe` descent (> 90% negotiation wire reduction at 1,024 replicas), multi-frame `DigestSlice` / `PullSlice` streaming, and `Ack`-slice chunk continuation with fail-closed root verification.
  - `Snapshot` (`0x0D`) & `DeltaLog` (`0x0E`): deterministic header-bound SHA-256 checkpoints (`51 B` header + payload) and self-verifying append-only SHA-256 hash-chained logs (`55 B` header + `21 B` frame headers with `frame_hdr_check` + `32 B` chain hashes), supporting `O(1)` incremental frame appends (`encode_next_frame`), atomic decode-all-before-join `replay_into`, strict and prefix-tolerant torn-tail decoding, explicit `decode_salvage`, arbitrary-length bounded `decode_segment` replay, and out-of-band external anchor verification (`Snapshot::verify_digest`, `DeltaLog::verify_against`).
  - `WireEncode` / `WireDecode`: backward-compatible `DCRD` v1 canonical LEB128 binary codec across tags `0x01..=0x0E` (`#[non_exhaustive]` `WireTag` and error enums; `MAX_WIRE_BYTES = 16 MiB`, `MAX_COLLECTION_LEN = 1,000,000`, `MAX_STRING_BYTES = 1 MiB`).
- **`crates/delta-crdt-wasm`** — `#![no_std]` `cdylib` (`wasm32-unknown-unknown`) split into two feature-gated artifacts sharing the exact same 5-export C-ABI, `64 MiB`-capped coalescing freelist allocator, Rust-owned I/O buffers, generational handles (`MAX_HANDLES = 4096`), and fail-closed heap-budget guards:
  - **Compact (default, `< 60 KiB`):** all v0.1 CRDT ops + budget-exempt `OP_CAPABILITIES` + full level-order `OP_MERKLE_DIGEST`; disabled feature opcodes fail closed with `UnsupportedFeature (-11)`.
  - **Full (`--features full` = `sync-slice,doc,storage`):** adds bucket-scoped `OP_DIGEST_BUCKETS` / `OP_DELTA_SINCE_BUCKETS`, `DocMap` + `DocStabilityTracker`, single-buffer in-place `OP_SNAPSHOT_ENCODE` / `OP_SNAPSHOT_RESTORE`, `O(1)` `OP_DELTALOG_INIT` / `OP_DELTALOG_APPEND`, and `OP_DELTALOG_REPLAY` / `OP_DELTALOG_REPLAY_SEGMENT`.
- **`ts/`** — Strict TypeScript SDK v0.2.0 (`dependencies: {}`, `erasableSyntaxOnly`) supporting both compact and full `.wasm` builds with automatic capability discovery, `DocMapHandle`, `DocStabilityTrackerHandle`, `SyncFrameCodec`, `syncHandles`, `DeltaLogAppender`, and transparent `> 1 MiB` segment log replay.
- **`crates/delta-crdt-sim`** — Zero-dependency deterministic 8-peer chaos & Byzantine proof engine, non-vacuous 14-tag wire/lattice fuzzer, `O(n log n)` scaling & microbenchmark runner, adversarial CPU-cost suite, and canonical wire-vector emitter.

## Quickstart (Rust)

```rust
use delta_crdt::{
    DeltaLog, DocMap, JoinSemilattice, Snapshot, StorageLimits, SyncConfig, sync_bidirectional,
};

let mut a = DocMap::new();
let mut b = DocMap::new();

let _ = a.put_lww(1, &["meta", "title"], b"v0.2".to_vec(), 10).unwrap();
let _ = a.set_insert(1, &["tags"], "local-first").unwrap();
let _ = a.text_insert(1, &["body"], 0, 'A').unwrap();
let _ = b.text_insert(2, &["body"], 0, 'B').unwrap();

// Merkle 4-ary Probe anti-entropy syncs A <-> B over canonical SyncFrame (0x09) bytes:
let _ = sync_bidirectional(&mut a, &mut b, &SyncConfig::default()).unwrap();
assert_eq!(a, b);

// Header-bound Snapshot (0x0D) + hash-chained DeltaLog (0x0E) with external anchor:
let snap = Snapshot::capture(1, &a).unwrap();
let mut log = DeltaLog::from_snapshot(&snap);
let d_next = a.put_lww(1, &["meta", "rev"], b"2".to_vec(), 20).unwrap();
let _ = log.append_delta(&d_next, &StorageLimits::default()).unwrap();
let anchor = log.head(); // Store (seq, chain_hash) out-of-band for tamper evidence.

let restored_log =
    DeltaLog::decode_with_limits(&log.encode_to_vec().unwrap(), &StorageLimits::default()).unwrap();
restored_log.verify_against(anchor).unwrap();
```

## Quickstart (TypeScript / WebAssembly)

```ts
import { readFile } from "node:fs/promises";
import {
  DeltaCrdtRuntime,
  DeltaLogAppender,
  inspectSnapshotHeader,
  syncHandles,
} from "delta-crdt-prop";

const wasmBytes = await readFile(
  "target/wasm32-unknown-unknown/wasm-release/delta_crdt_wasm_full.opt.wasm",
);
const rt = await DeltaCrdtRuntime.instantiate(wasmBytes);

const d1 = rt.createDocMap();
const d2 = rt.createDocMap();
try {
  d1.putLww(1n, ["meta", "title"], "v0.2", 10n);
  d1.textInsert(1n, ["body"], 0, "hello");
  syncHandles(d1, d2, { depth: 4, maxChunkBytes: 4096 });

  const snap = d1.snapshot(1n);
  const { digest } = inspectSnapshotHeader(snap);
  const appender = DeltaLogAppender.fromSnapshot(rt, snap);
  appender.append(d1.textInsert(1n, ["body"], 5, " world"));

  // Restores snapshot + replays logs of arbitrary size (> 1 MiB via segment replay):
  d2.restoreSnapshot(snap, digest);
  d2.replayDeltaLog(appender.toBytes(), { expectedHead: appender.head });
} finally {
  d1.free();
  d2.free();
}
```

## Security Model & Resource Limits

- **Untrusted input is bounded in time and session memory.** Every decode, join, digest, rebuild, native `ContextMerkle` build (`O(intervals + 2^depth)`; WASM scans intervals per bucket, bounded by `2^depth <= 256`), `DocMap` conflict retirement (`O(depth · log n + m log n)` on native) and text merge/digest reconstruction (`O(n + m)` on both native and WASM), `Fugue::clear`, tombstone GC, and `DeltaLog` verification runs in `O(n log n)` worst case (with amortized `O(log n)` order-maintenance list insertion). `SyncSession` caps cumulative digest-slice payload bytes per session across initial `DigestSlice` and `Ack` slices (`SyncConfig::max_session_slice_bytes`, default `16 MiB`), merges disjoint bucket batches without quadratic re-copying, and negotiates `agreed_max_chunk = min(initiator, responder)` on the responder's first `Probe` reply so both peers enforce the agreed frame ceiling on every outbound and inbound frame. One accepted residual: the WASM freelist allocator scans its free blocks on each allocation and free, bounded by the `1 MiB` input cap and `64 MiB` heap.
- **Storage trust model.** Unkeyed SHA-256 digests in `Snapshot` (`0x0D`) and `DeltaLog` (`0x0E`) provide **integrity against accidental corruption; tamper-evidence only relative to an externally stored anchor.** Every bit of the 51-byte snapshot header, 55-byte log header, 21-byte frame headers (`frame_hdr_check`), and frame bodies is covered by SHA-256 so accidental corruption and corrupted length fields fail closed even in prefix-tolerant torn-tail recovery mode. Without an externally stored anchor (`Snapshot::digest()` / `DeltaLog::head()` checked via `verify_digest` / `verify_against`), an attacker with write access to storage can truncate a log at a frame boundary or replace the entire file with a freshly hashed valid log.
- **Explicit Byzantine threat model (no general BFT claim).** `delta-crdt-prop` makes **no** general Byzantine-fault-tolerance claim.
  - **In scope (defended across the core integration suite and exercised in `byzantine-proof`):** malformed/invalid wire inputs across all 14 non-recursive wire tags; forged stability reports (`report.replica != sender`); absent-path junk reports targeting `DocStabilityTracker`; self-lying stability reports from a member causing premature GC (repaired via `FugueDigest.orphans` + `SyncSession`); post-join `Fugue` `right_origin` cycles; spoofed `SyncFrame` packets (wrong target tag, forged `InSync` root, unexpected `Probe` in `byzantine-proof`, plus out-of-bucket / oversized / malformed `DigestSlice` and `Ack` slices in `sync_protocol`); corrupted, anchor-mismatched, or torn-tail `Snapshot`/`DeltaLog` storage files.
  - **Explicitly out of scope for convergence:** **author payload self-equivocation** (a malicious replica authoring two different payloads for the same `(replica, seq)` dot and sending them to different honest peers). Digest- and Merkle-based anti-entropy cannot detect payload self-equivocation because both peers hold the same dot in their contexts. Accept each dot only from its authenticated author; same-dot collisions still preserve join-semilattice commutativity/associativity/idempotence with zero panics.
- **`Hello` CPU amplification & caching.** A responder should bind one `MerkleCache` per live CRDT instance (keyed on `(state_version, depth)` — never reuse a cache warmed on one instance with a freshly decoded or restored instance whose `state_version` starts at `0`) so repeated `Hello` probes against unchanged state execute in `O(1)` without rebuilding the Merkle tree, and enforce per-peer `Hello` rate limits (`SyncConfig::max_hellos_per_session`).
- **Native vs. WASM storage & input caps.** Native `StorageLimits::default()` caps snapshots and logs at `16 MiB` (`MAX_WIRE_BYTES`) and individual records at `1 MiB`. WASM caps single-call inputs (`applyDelta`, `restoreSnapshot`, `replayDeltaLog` segments, local values) at `1 MiB` (`MAX_INPUT_BYTES`), `DeltaLog` records at `1,048,491 B` (`MAX_DELTALOG_RECORD_BYTES`, guaranteeing every appended frame fits inside a single `1 MiB` replay segment), and digests/reports at `8 MiB` (`MAX_DIGEST_BYTES`). In TypeScript, `DeltaLogAppender` appends frames in `O(1)` time without re-hashing prior records, and `replayDeltaLog` performs a full verify-only pass over the entire log (checking `expectedBase`, `expectedHead`, every frame's chain hash and inner CRDT encoding, and failing closed with `ResourceLimit` on any oversized frame even in tolerant mode) before applying any record, with automatic segment halving down to one frame per call (throwing `DeltaLogPartialReplayError` with the exact reached head if a single frame exhausts WASM heap after partial progress). For WASM states exceeding `1 MiB`, checkpoint as a genesis-anchored `DeltaLog` of `deltaSinceChunk` deltas rather than a single `Snapshot`.
- **WASM heap budgeting & fatal traps.** Every state-touching WASM op checks heap headroom before executing (local growth `4×`, merges/unbounded sync `3×`, reads/in-place snapshot/bounded sync `1.5×`, verify-only log replay `1×`; `OP_CAPABILITIES` is exempt), returning `ResourceLimit (-10)` instead of trapping. If a trap ever occurs, the instance is permanently poisoned (`InstancePoisoned (-3)` / `DeltaCrdtInstanceDeadError` with `runtime.isDead === true`) and must be re-instantiated.
- **Strings & paths are validated.** Both Rust `DocMap` APIs (including all `*_escaped` mutators) and the TS SDK validate canonical escaped paths, depth/length bounds, and UTF-8/UTF-16 well-formedness (rejecting lone surrogates on all keys, values, text, and path segments). Single-entry `DocMap` mutations satisfy `MAX_DOC_KEY_BYTES + MAX_DOC_VALUE_BYTES < 1 MiB`; overwriting a large observed subtree may emit a retirement delta above `1 MiB`, which travels cleanly via `deltaSinceChunk` / `SyncSession`.

## Measured Verification & Benchmarks

All measurements below are **CPU-only** on one Linux `x86_64` host (`AMD Ryzen 7 9700X 8-Core Processor`, Rust `1.100.1` `--release` and MSRV `1.85.0`, Node.js `v24.8.0`; **GPU: not measured**; recorded under host 1-min load `31.2`–`38.3`). Convergence SHA-256 digests, packet/fault counts, and binary sizes are 100% deterministic.

### 1. Split WebAssembly Binary Sizes

| Artifact | Toolchain | Raw `.wasm` (`wasm-opt -Oz`) | Gzipped (`gzip -9`) | Gate |
|---|---|---:|---:|---|
| Compact (`delta_crdt_wasm.opt.wasm`) | Rust `1.100.1` (`stable`) | **`57,620` B** (`56.27 KiB`) | `27,529` B (`26.88 KiB`) | PASS (`< 61,440 B`, `3,820 B` left) |
| Compact (`delta_crdt_wasm.msrv.opt.wasm`) | Rust `1.85.0` (MSRV) | **`60,320` B** (`58.91 KiB`) | `28,576` B (`27.91 KiB`) | PASS (`< 61,440 B`, `1,120 B` left) |
| Full (`delta_crdt_wasm_full.opt.wasm`) | Rust `1.100.1` (`stable`) | **`92,043` B** (`89.89 KiB`) | `42,809` B (`41.81 KiB`) | PASS (`<= 92,160 B`, `117 B` left) |
| Full (`delta_crdt_wasm_full.msrv.opt.wasm`) | Rust `1.85.0` (MSRV) | **`95,016` B** (`92.79 KiB`) | `43,916` B (`42.89 KiB`) | PASS (`<= 98,304 B`, `3,288 B` left) |

### 2. `O(n log n)` Scaling Throughput (`N ∈ {1k, 10k, 50k}`)

![delta-crdt-prop v0.2.0 scaling throughput](assets/scaling-throughput-v02.svg)

Command: `./target/release/delta-crdt-sim bench-report --samples 1000 --scaling` (CPU-only; GPU: not measured):

| Operation | `N = 1,000` | `N = 10,000` (`10×` per-item ratio) | `N = 50,000` (`5×` per-item ratio) |
|---|---:|---:|---:|
| `DocMap put_lww + decode` | `0.506 ms` (`1,975,114/s`) | `4.852 ms` (`2,061,075/s`, `0.96×`) | `30.093 ms` (`1,661,506/s`, `1.24×`) |
| `Fugue insert_slice + decode` | `0.278 ms` (`3,596,760/s`) | `2.873 ms` (`3,480,608/s`, `1.03×`) | `25.411 ms` (`1,967,616/s`, `1.77×`) |
| `ContextMerkle build (d=6)` | `0.181 ms` (`5,531,188/s`) | `0.946 ms` (`10,571,104/s`, `0.52×`) | `4.351 ms` (`11,490,911/s`, `0.92×`) |
| `DeltaLog encode + verify` | `2.646 ms` (`377,972/s`) | `27.909 ms` (`358,306/s`, `1.05×`) | `117.291 ms` (`426,291/s`, `0.84×`) |

### 3. Deterministic 8-Peer Byzantine & Chaos Proofs

- **8-Peer 500,000-Op Chaos Proof:** `delta-crdt-sim chaos-proof --peers 8 --ops 500000 --seed 202612230030` (`1.971 s`, `253,617 ops/s`, `all_converged: true`, `fugue_drain_to_empty: tombstones=0 nodes=0`, deterministic digests identical to v0.1).
- **8-Peer 200,000-Op Byzantine & Partition-Heal Proof:** `delta-crdt-sim byzantine-proof --peers 8 --byzantine 2 --ops 200000 --seed 202612300020` (`2.349 s`, `85,127 ops/s`, `6` honest + `2` Byzantine peers, `honest_all_converged: true` verified via full canonical `encode_to_vec()` bytes + `PartialEq` across all 5 CRDTs):
  - **Injected fault & convergence counters:** `686` injected malformed payloads rejected across all 14 tags, `98` injected forged stability reports rejected with unchanged honest tracker rows, `61` premature-GC stranded nodes observed and `0` remaining stranded after full-mesh `SyncSession` repair (`honest_all_converged: true` across all 5 CRDTs), `49` post-join `right_origin` cycle pairs joined cleanly, `147` injected spoofed `SyncFrame` packets rejected, `147` tampered storage-restore faults rejected (including external anchor mismatch and corrupted length fields in tolerant mode), `49` genuine torn-tail recoveries.
  - **Post-drain GC:** `Fugue` `0` tombstones / `0` nodes; `DocMap` `0` tombstones / `0` text nodes.
- **Non-Vacuous 14-Tag Wire & Property Fuzzer:** `delta-crdt-sim lattice-fuzz --trials 250 --wire-cases 20000 --seed 202612300021` (`0.067 s`): `250` 5-CRDT + `SyncSession` + `Snapshot`/`DeltaLog` property trials; `20,000` wire cases across all 14 tags (`0x01..=0x0E`) yielding `18,479` clean errors and `1,521` valid byte-canonical roundtrips (`reencoded == payload` and `redecoded == val`, `100%` verified, `tag_accepted[i] >= 72` and `tag_rejected[i] >= 1,146` for every tag, `0` panics). Passing `--wire-cases 0` fails closed with exit code `1`.

### 4. Adversarial CPU Cost (Single Valid Messages)

Command: `./target/release/delta-crdt-sim adversarial-report` (CPU-only; GPU: not measured):

| Scenario | Payload | Time |
|---|---:|---:|
| `AwOrSet` decode, 1M split replicas | 9.97 MB | **71.2 ms** |
| `AwOrSet` digest of that state | — | **37.2 ms** |
| `Fugue` decode, 300k chain + 100k `right_origin` siblings | 5.35 MB | **195.6 ms** |
| `Fugue` decode, 100k mutually referencing `right_origin` pairs | 4.57 MB | **78.4 ms** |
| `Fugue` decode, 40k zigzag-sequence chain | 487 KB | **6.4 ms** |
| Remote single-character delta, 80k-char doc | — | **0.010 ms** |
| Local 100k-char paste into 100k-char doc (`insert_slice`) | — | **5.9 ms** |
| Remote join of that paste | — | **58.0 ms** |
| GC of a fully deleted 100k-char run | — | **17.9 ms** |
| `DocMap` decode, 100k nested keys | 2.77 MB | **10.5 ms** |
| `ContextMerkle` build, 200k replicas (`depth = 8`) | — | **12.5 ms** |
| `DeltaLog` decode + verify, 10k records | 690 KB | **11.2 ms** |

### 5. CPU Microbenchmarks & Delta Wire Compression

Command: `./target/release/delta-crdt-sim bench-report --samples 1000` (CPU-only; GPU: not measured; `ns/op`):

| Operation (seeded state `N`) | p50 (ns/op) | p95 (ns/op) | p99 (ns/op) | mean (ns/op) |
|---|---:|---:|---:|---:|
| `AW-ORSet` insert (`N = 1,000`) | 317.2 | 431.8 | 1,260.2 | 507.8 |
| `AW-ORSet` delta join (`N = 1,000`) | 10,248.5 | 11,422.9 | 13,840.0 | 9,498.7 |
| `MV-Register` write | 132.9 | 231.7 | 260.6 | 146.8 |
| `MV-Register` delta join | 37.3 | 52.9 | 87.7 | 50.4 |
| `LWW-Map` put (`N = 1,000`) | 245.4 | 302.4 | 338.8 | 266.4 |
| `LWW-Map` delta join (`N = 1,000`) | 6,394.0 | 7,021.5 | 8,756.6 | 6,438.6 |
| `Fugue` insert (`N = 500`) | 318.2 | 643.8 | 987.0 | 419.0 |
| `Fugue` delta join (`N = 500`) | 240.0 | 511.0 | 1,312.0 | 305.2 |
| `DocMap` `put_lww` (`N = 1,000`) | 781.5 | 950.5 | 1,055.8 | 807.5 |
| `DocMap` delta join (`N = 1,000`) | 9,885.0 | 11,690.9 | 12,198.1 | 9,149.7 |
| `ContextMerkle` build (`1k` replicas, `d = 4`) | 37,451.0 | 43,543.0 | 51,518.0 | 38,536.0 |
| `Snapshot` capture + verify (`100` keys) | 17,283.0 | 17,424.0 | 19,527.0 | 17,367.7 |
| `DeltaLog` `encode_next_frame` | 911.8 | 1,159.8 | 1,300.0 | 941.5 |

At `N = 10,000` live items, single-op delta compression ratios reach **5,168.5×** (`AW-ORSet`, 29 B vs 149,887 B), **6,494.0×** (`LWW-Map`, 40 B vs 259,760 B), **3,920.0×** (`Fugue`, 28 B vs 109,760 B), and **6,661.4×** (`DocMap`, 45 B vs 299,761 B).

## Local Verification & Security Scripts

```bash
# Full local verification: bash -n, rustfmt, MSRV 1.85.0 + stable clippy/tests/doctests/no_std,
# split compact (< 60 KiB) + full WASM build gates on both toolchains, and 52 TypeScript SDK tests
./scripts/verify.sh

# Fully offline verification (zero network, RUSTUP_AUTO_INSTALL=0, cached hash-verified tools)
DELTA_CRDT_OFFLINE=1 ./scripts/verify.sh

# Opt-in scaling & adversarial benchmarks
DELTA_CRDT_RUN_BENCH=1 DELTA_CRDT_OFFLINE=1 ./scripts/verify.sh

# Security & zero-dependency gate (supports DELTA_CRDT_OFFLINE=1 and DELTA_CRDT_STRICT_TREE=1)
DELTA_CRDT_OFFLINE=1 DELTA_CRDT_STRICT_TREE=1 ./scripts/security.sh

# External CARGO_TARGET_DIR isolation test (absolute + relative)
DELTA_CRDT_OFFLINE=1 ./scripts/test_verify_target_dir.sh
```

## License

MIT — see [`LICENSE`](LICENSE).
