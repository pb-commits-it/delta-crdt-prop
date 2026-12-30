# `delta-crdt-prop`

Zero-dependency causal delta-state CRDT library (`AW-ORSet`, `MV-Register`, `LWW-Map`, and `Fugue` maximal-non-interleaving sequence/text) with a `#![no_std]` + `alloc` safe Rust core (`crates/delta-crdt` and `crates/delta-crdt-sim` enforce `#![forbid(unsafe_code)]`, MSRV `1.85.0`), compiled to both native Rust and a `< 60 KiB` raw WebAssembly module (`53,544` B ≈ `52.3 KiB` raw / `24.2 KiB` gzipped on stable; `56,312` B ≈ `55.0 KiB` on MSRV; `unsafe` is confined to `crates/delta-crdt-wasm`'s `wasm32` allocator and C-ABI boundary) with a zero-runtime-dependency TypeScript SDK, a deterministic 8-peer 500,000-operation network-chaos proof suite, and an adversarial CPU-cost suite (`O(n log n)` core merge, decode, rebuild, and GC algorithms — with amortized `O(log n)` order-maintenance list insertion and a heap-capped linear-scan WASM freelist; see [Security model](#security-model--resource-limits)).

## Why Delta-State Causal CRDTs

Full-document CRDT frameworks carry large dependency graphs and multi-hundred-kilobyte WASM bundles when an application only needs embeddable replicated data structures. Lightweight hand-rolled CRDTs, meanwhile, commonly break under real networks in four ways:

1. **Full-state sync overhead:** Naive state-based CRDTs transmit the entire replica on every sync ($O(|S|)$ instead of $O(|\delta|)$).
2. **Out-of-order corruption:** Plain contiguous Version Vectors (`Map<ReplicaId, u64>`) lose or corrupt updates when deltas arrive out of order across lossy links.
3. **Concurrent sequence interleaving:** Classic sequence CRDTs (WOOT, LSEQ, Logoot, and backward-typing in RGA) interleave characters when peers concurrently type multi-character bursts at the same cursor.
4. **Unbounded tombstones:** Naive maps and text CRDTs accumulate permanent deletion metadata over long-lived workloads.

`delta-crdt-prop` addresses all four with zero external Rust crates and zero runtime JavaScript dependencies:

```text
                ┌───────────────────────────────────────────────────────┐
                │          crates/delta-crdt (#![no_std] + alloc)       │
                │              #![forbid(unsafe_code)], 0 deps          │
                ├───────────────────────────────────────────────────────┤
                │  Interval-Set DVV CausalContext  ·  Bounded DeltaBuf  │
                │  Bounded Canonical LEB128 Binary Wire Codec (DCRD v1) │
                ├───────────────┬──────────────┬────────────┬───────────┤
                │   AW-ORSet    │ MV-Register  │  LWW-Map   │   Fugue   │
                │  0 tombstones │ 0 tombstones │ 0 tombst.  │ FugueMax  │
                │  CausalDigest │ CausalDigest │ CausalDig. │ +2-Rnd GC │
                └───────┬───────┴──────┬───────┴─────┬──────┴─────┬─────┘
                        │              │             │            │
          ┌─────────────▼──────────────▼─────────────▼────────────▼─────────────┐
          │   crates/delta-crdt-wasm (no_std cdylib, 53,544 B raw .wasm)            │
          │   Owned I/O · Generational handles · Heap budget · 64 MiB freelist  │
          └─────────────────────────────┬───────────────────────────────────────┘
                                        ▼
          ┌─────────────────────────────────────────────────────────────────────┐
          │   ts/ (TypeScript SDK, 0 runtime deps, strict + erasableSyntaxOnly) │
          └─────────────────────────────────────────────────────────────────────┘
```

## Workspace Structure

- **`crates/delta-crdt`** — `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero-dependency core crate implementing:
  - `CausalContext`: flat sorted interval-set Dotted Version Vector (`(ReplicaId, lo, hi)`) with O(|intervals|) union/intersection/difference, automatic out-of-order interval coalescing, and checked `u64::MAX` overflow protection (`ContextError::SequenceOverflow`).
  - `DeltaBuffer<T>`: bounded anti-entropy outgoing delta buffer that coalesces oldest entries when full to cap memory under prolonged partitions.
  - `AwOrSet<T>`: Add-Wins Observed-Remove Set with dot compaction on re-insert and zero tombstones.
  - `MvRegister<T>`: Multi-Value Register preserving concurrent siblings until causally overwritten, zero tombstones.
  - `LwwMap<K, V>`: causal `DotMap<K, DotFun<LwwValue<V>>>` combining Causal-Overwrite, deterministic LWW tie-breaking `(timestamp, replica, seq, value)` for concurrent writes, associative Observed-Remove deletes, and zero tombstones.
  - `Fugue<T>` + `StabilityTracker`: `FugueMax` maximal-non-interleaving sequence/text CRDT (Weidner & Kleppmann, 2023) with linear Kahn combined-DAG causal readiness (handling out-of-order orphans, delete-before-insert deltas, and adversarial post-join cycles without panics), tombstone-avoiding `insert`, atomic bulk `insert_slice`, and decentralized 2-round causal-stability GC (`compact_tombstones`) that prunes leaves, collapses zero-sibling degree-1 chains, clears dead `right_origin` anchors, and prunes `cleared_ro` entries to keep metadata strictly $O(\text{live\_len})$ (`0` nodes when drained empty).
    - Full rebuilds place nodes into an order-maintenance list (Bender et al. range relabeling) through per-sibling-group AA-trees, so ordering costs `O(n log n)` regardless of tree depth, sibling fan-out or `right_origin` layout.
    - A remote single insert whose `(parent, side)` slot is empty is spliced into the visible order without any rebuild; local inserts and deletes never rebuild.
    - GC is one worklist pass with live reference counts (`O(n log n)`), not one rescan per pruned leaf.
    - `delta_since` re-sends re-parented nodes the peer has not yet seen re-parented, so a replica holding an orphan (for example after premature GC) is repaired by ordinary anti-entropy.
  - `CausalDigest` / `FugueDigest`: exact peer-digest anti-entropy (`delta_since`) transmitting deletions of already-observed dots without full-state shipping (`FugueDigest` also carries `orphans`, the nodes stranded by premature GC, so peers can re-send them).
  - `WireEncode` / `WireDecode`: canonical `DCRD` v1 unsigned LEB128 binary codec enforcing pre-allocation bounds (`MAX_WIRE_BYTES = 16 MiB`, `MAX_COLLECTION_LEN = 1,000,000`, `MAX_STRING_BYTES = 1 MiB`), minimal varints, UTF-8 validity, and full causal/dot-store invariants.
- **`crates/delta-crdt-wasm`** — `#![no_std]` `cdylib` (`wasm32-unknown-unknown`) with a `64 MiB`-capped coalescing freelist allocator, Rust-owned input/result staging buffers (no raw JS-driven `dealloc`), generational handle slab (`MAX_HANDLES = 4096`, 19-bit generations; exhausted slots are retired, never reused), a `1 MiB` input cap plus a heap-headroom check before every state-touching call, and a poisoned-instance guard (see [Security model](#security-model--resource-limits)).
- **`ts/`** — Strict TypeScript SDK (`dependencies: {}`) wrapping `delta_crdt_wasm.opt.wasm` for Node.js and browsers.
- **`crates/delta-crdt-sim`** — Zero-dependency deterministic multi-peer network-chaos simulator, FIPS 180-4 SHA-256 state digester, semilattice + adversarial wire fuzzer, and CPU benchmark runner.

## Quickstart (Rust)

```rust
use delta_crdt::{AwOrSet, DeltaCrdt, Fugue, JoinSemilattice, WireDecode, WireEncode};

// 1. Add-Wins OR-Set with exact digest-based delta sync (zero tombstones)
let mut a = AwOrSet::<String>::new();
let mut b = AwOrSet::<String>::new();

let d1 = a.insert(1, "local-first".to_string()).unwrap();
let wire = d1.encode_to_vec().unwrap();
b.join(&AwOrSet::<String>::decode_from_slice(&wire).unwrap());

// Delete on A, then sync to B using only B's compact CausalDigest:
let _ = a.remove("local-first");
let sync_delta = a.delta_since(&b.digest());
b.join(&sync_delta);
assert_eq!(a, b);
assert!(b.is_empty());

// 2. Fugue maximal-non-interleaving concurrent backward typing
let mut f1 = Fugue::<char>::new();
let mut f2 = Fugue::<char>::new();
for ch in "hello".chars().rev() {
    let _ = f1.insert(1, 0, ch).unwrap();
}
for ch in "world".chars().rev() {
    let _ = f2.insert(2, 0, ch).unwrap();
}
let merged = f1.merged(&f2);
assert!(merged.to_text() == "helloworld" || merged.to_text() == "worldhello");
```

## Quickstart (TypeScript / WebAssembly)

```ts
import { readFile } from "node:fs/promises";
import { DeltaCrdtRuntime } from "./ts/dist/src/index.js";

const wasmBytes = await readFile(
  "target/wasm32-unknown-unknown/wasm-release/delta_crdt_wasm.opt.wasm",
);
const rt = await DeltaCrdtRuntime.instantiate(wasmBytes);

const p1 = rt.createFugueText();
const p2 = rt.createFugueText();
try {
  const d1 = p1.insertText(1n, 0, "hello");
  const d2 = p2.insertText(2n, 0, "world");
  p1.applyDelta(d2);
  p2.applyDelta(d1);
  // 100% bit-identical convergence with zero character interleaving:
  console.log(p1.toText(), p2.toText());
} finally {
  p1.free();
  p2.free();
}
```

## Security Model & Resource Limits

- **Untrusted input is bounded in time.** Every decode, join, digest, rebuild and GC algorithm is `O(n log n)` in the message or state size (worst case, except the order-maintenance list, whose `O(log n)` insertion is amortized) (per remote message, the incremental paths add at most a linear scan or memmove). The adversarial report below replays single valid messages that used to cost seconds to minutes. One accepted residual: the WASM freelist allocator scans its free blocks on each allocation and free, which is bounded by the 1 MiB input cap and 64 MiB heap rather than by an `O(log n)` structure.
- **Stability reports must be authenticated.** Tombstone GC is only safe if every member's report is genuine. `StabilityTracker::observe_from(sender, &report)` (TS: `tracker.observe(sender, wire)`) accepts a report only when its embedded replica ID equals the `sender` your transport authenticated, so a peer cannot fill in other peers' rows. Membership is closed: drop operations from replicas outside the tracker before joining them; as a backstop, nothing is considered stable while the local state holds dots from a non-member. A member lying about its *own* row can still cause premature GC; the replica that pruned too early then lists the stranded children in its `FugueDigest.orphans`, and any peer still holding a resolvable copy re-sends it through ordinary anti-entropy (`delta_since`).
- **WASM memory is budgeted.** Deltas and values above `1 MiB` (digests and stability reports: `8 MiB`) are refused with `ResourceLimit (-10)`, as is a text insert whose input could expand past the heap (`384 ×` its UTF-8 bytes), as is any merge (apply, unbounded `deltaSince`) when `3 × heap_in_use + 48 × input_bytes` would exceed the `64 MiB` heap, and any local insert when `4 × heap_in_use + 48 × input_bytes` would. Local growth therefore stops at about 16 MiB of live state (roughly 200k characters of text), a level a fresh peer can still receive. Reads, exports, deletions and bounded sync (`deltaSinceChunk`) only need `1.5 × heap_in_use`, so a document that hit the limit can still be read, encoded, synced out in chunks, edited down and freed (decode-and-join peaks measured at up to ~30× the wire size; 48× leaves margin for minimal-size entries). Larger syncs must be split: `deltaSinceChunk(peerDigest, maxBytes)` (Rust: `delta_since_bounded` with a weight function) returns a delta of at most about `maxBytes` (clamped to 960 KiB, always at least one item) plus a `complete` flag, and is budgeted by its chunk size. Local inserts / puts accept at most 960 KiB of input so every single-value delta fits a peer's cap; a large `insertText` paste should be sent with `deltaSinceChunk` rather than as its own delta. Likewise, an edit that retires very many concurrent dots (re-inserting, overwriting or removing an element that accumulated hundreds of thousands of concurrent writes) returns a delta whose context can exceed `MAX_INPUT_BYTES`; check `delta.byteLength` and ship such a change with `deltaSinceChunk`, which splits removal facts across chunks.
- **Convergence assumes library-produced dots.** Replicas converge for any delivery order, duplication, loss, and GC timing of states produced by this library's operations. A peer that fabricates a second, different structure for an already existing dot can make replicas diverge; accept each dot only from its authenticated author.
- **Wire compatibility.** `FugueDigest` carries an optional trailing `orphans` context, written only after premature GC stranded nodes; builds without that field reject such digests (and only those).
- **A trap is fatal for the instance.** If the module ever traps anyway, its memory may hold a half-applied update; every later call returns `InstancePoisoned (-3)`, and the TS SDK throws `DeltaCrdtInstanceDeadError` (`runtime.isDead === true`). Re-instantiate and resync from peers.
- **Strings are validated.** The TS SDK rejects lone UTF-16 surrogates instead of letting `TextEncoder` map them to U+FFFD (which made distinct keys collide); `insertText` is one atomic call.

## Measured Verification & Benchmarks

Measurements below are **CPU-only** on one Linux `x86_64` host (AMD Ryzen 7 9700X, Rust `1.100.1` `--release` and MSRV `1.85.0`, Node.js `v24.8.0`; **GPU: not measured**). The 8-peer chaos proof (§2) and CPU microbenchmarks (§5) were recorded under quiet host load (1-min load average `1.93`) at commit `8f64a2fe1890e40b408354ed8b9127491e109d22`; the property fuzzer (§3) and single-message adversarial suite (§4), along with the `< 60 KiB` WebAssembly size table (§1), retain figures from the earlier busy-host run (1-min load `19.6`–`19.8`, noted per block) at commit `b23b4e20686af9783750dd42536402694c7eeee3` (`b23b4e20686a..8f64a2fe1890` modifies `README.md` only, so product source is identical; lower wall times in §§2 and 5 reflect reduced host contention, not an algorithm change). Convergence digests, packet counts, and wire sizes are deterministic.

### 1. WebAssembly Binary Size (`< 60 KiB` Raw Gate)

| Toolchain | Raw `.wasm` (`wasm-opt -Oz`) | Gzipped (`gzip -9`) | Gate (`< 61,440 B` = 60 KiB) |
|---|---:|---:|---|
| Rust `1.100.1` (`stable`) | **`53,544` B** (`52.29 KiB`) | `24,783` B (`24.20 KiB`) | PASS (`7,896` B headroom) |
| Rust `1.85.0` (MSRV) | **`56,312` B** (`54.99 KiB`) | `25,871` B (`25.26 KiB`) | PASS (`5,128` B headroom) |

The worst-case-bounded algorithms (order-maintenance rebuild, worklist GC, memoized pruned-parent resolution, incremental placement, bounded sync, resource budgeting) cost about 20 KiB over the earlier 35 KiB build.

### 2. Deterministic 8-Peer 500,000-Op Network-Chaos Proof

Command: `./target/release/delta-crdt-sim chaos-proof --peers 8 --ops 500000 --seed 202612230030` (seed `0x2f2ca1478e`, 1-min load `1.93`, elapsed `1.624 s`, `307,926 ops/s`, `all_converged: true`):

- **Chaos injected:** `567,662` canonical wire packets sent (`39,287,468 B` / `39.3 MB` decimal total), `268,051` delivered, `334,696` dropped (rotating 2-way, 3-way, and asymmetric-ring partitions across `200` epochs + `20%` probabilistic loss), `35,085` duplicated (`15%`), `223,571` out-of-order delayed (`0..=24` ticks), `335` decentralized `delta_since` rounds, `2,696` `compact_tombstones` GC runs. Stability reports are accepted only from their own sender (`observe_from`).
- **Post-heal convergence:** `100%` bit-identical across all 8 peers and all 4 CRDTs (`converged=true` each, `all_converged: true`; `PartialEq`, canonical wire bytes, and FIPS 180-4 SHA-256 digest); the digests are identical to the pre-hardening build:

| CRDT | Ops | Final Live | Peak Tombstones | Final Tombstones | Max Context Intervals | Converged Wire Size | Converged SHA-256 (prefix) |
|---|---:|---:|---:|---:|---:|---:|---|
| `AW-ORSet` | 125,000 | 48 | 0 | **0** | 8 | 366 B | `92a837647a03754d` |
| `MV-Register` | 125,000 | 4 | 0 | **0** | 8 | 72 B | `dac3cb82bca31c2c` |
| `LWW-Map` | 125,000 | 53 | 0 | **0** | 8 | 936 B | `457979c2aa6bd0a6` |
| `Fugue` | 125,000 | 125 | 1,191 | **65** (`0.52× live`) | 8 | 3,540 B | `f78d447b59cc23d3` |
| `Fugue` (post-drain GC) | — | 0 | — | **0** (`0` nodes) | 8 | — | `100%` reclaimed |

### 3. Adversarial Property & Wire Parser Fuzzing

Command: `./target/release/delta-crdt-sim lattice-fuzz --trials 250 --wire-cases 15000 --seed 202612230031` (`0.017 s`, 1-min load `19.8`):

- **Semilattice laws:** `250` randomized 3-way trials across `CausalContext`, `AW-ORSet`, `MV-Register`, `LWW-Map`, and `Fugue` (commutativity, associativity, idempotence, bottom identity, $\delta \sqsubseteq S$, and wire-roundtripped `delta_since` equivalence including asymmetric GC and out-of-order deletes) — `100%` PASS.
- **Wire parser fuzzing:** `15,000` adversarial inputs across all 8 wire tags — `14,790` clean `Err(WireError)`, `210` structurally valid mutations `100%` canonical roundtrip verified, **`0` panics**.
- **Chunked sync:** bounded `delta_since` chunks of 1–7 items (and byte-bounded chunks over fragmented contexts) converge to exactly the unbounded result.
- **Order differential test:** `3,000` random `Fugue` structures (orphans, unknown `right_origin`s, cycles, crowded sibling groups) produce exactly the visible order of the original depth-walking `FugueMax` comparator; random 3-peer editing with reordered/duplicated delivery and GC keeps the incremental order identical to a full rebuild after every join.

### 4. Adversarial CPU Cost (Single Valid Messages)

Command: `./target/release/delta-crdt-sim adversarial-report` (1-min load `19.6`). "Before" figures were measured on the pre-hardening build on the same kind of host:

| Scenario | Payload | Before | Now |
|---|---:|---:|---:|
| `AwOrSet` decode, 1M split replicas | 9.97 MB | 110.4 s | **120 ms** |
| `AwOrSet` digest of that state | — | (same cost again) | **45 ms** |
| `Fugue` decode, 300k-deep chain + 100k `right_origin` siblings | 5.35 MB | 26.6 s | **219 ms** |
| `Fugue` decode, 100k mutually referencing `right_origin` pairs | 4.57 MB | quadratic | **142 ms** |
| `Fugue` decode, 40k zigzag-sequence chain (WASM) | 487 KB | 41.8 s | **10 ms** native / < 0.3 s WASM |
| Remote single-character delta, 80k-char doc | — | 4.8 ms | **0.014 ms** |
| Local 100k-char paste into a 100k-char doc (`insert_slice`) | — | quadratic | **10 ms** |
| Remote join of that paste | — | — | **85 ms** |
| GC of a fully deleted 100k-char run | — | quadratic (613 s for 40k, debug) | **25 ms** |

WASM: a 9.97 MB message is refused with `ResourceLimit` instead of trapping, and the instance stays usable; a document grown to the local limit reaches a fresh peer through `deltaSinceChunk`.

### 5. CPU Microbenchmarks & Delta Wire Compression

Command: `./target/release/delta-crdt-sim bench-report --samples 1000` (CPU-only; GPU: not measured; 1-min load `1.93`; $n = 1{,}000$ timed samples per operation in `ns/op` — batch size $B = 32$ ops/sample for `AW-ORSet`/`LWW-Map` seeded at $N = 1{,}000$, $B = 64$ for `MV-Register`, $B = 4$ for `Fugue` insert seeded at $N = 500$, $B = 1$ for `Fugue` delta join seeded at $N = 500$):

| Operation (seeded state $N$) | p50 (ns/op) | p95 (ns/op) | p99 (ns/op) | mean (ns/op) |
|---|---:|---:|---:|---:|
| `AW-ORSet` insert ($N = 1{,}000$) | 144.3 | 184.7 | 306.2 | 161.2 |
| `AW-ORSet` delta join ($N = 1{,}000$) | 5,642.0 | 5,724.6 | 5,972.9 | 5,569.7 |
| `MV-Register` write | 70.4 | 138.1 | 152.2 | 75.2 |
| `MV-Register` delta join | 18.8 | 30.2 | 35.2 | 20.3 |
| `LWW-Map` put ($N = 1{,}000$) | 148.1 | 216.3 | 273.6 | 166.0 |
| `LWW-Map` delta join ($N = 1{,}000$) | 3,455.6 | 3,561.8 | 3,933.7 | 3,477.9 |
| `Fugue` insert ($N = 500$) | 200.5 | 405.8 | 563.5 | 262.5 |
| `Fugue` delta join ($N = 500$) | 151.0 | 211.0 | 762.0 | 176.7 |

`Fugue` delta join no longer rebuilds the document (previously ~24 µs p50 at `N = 500`).

| CRDT | Live Items ($N$) | Single-Op Delta | Full State | Compression Ratio |
|---|---:|---:|---:|---:|
| `AW-ORSet` | 100 | 26 B | 1,412 B | **54.3×** |
| `LWW-Map` | 100 | 36 B | 2,412 B | **67.0×** |
| `Fugue` | 100 | 24 B | 913 B | **38.0×** |
| `AW-ORSet` | 1,000 | 29 B | 14,887 B | **513.3×** |
| `LWW-Map` | 1,000 | 40 B | 25,760 B | **644.0×** |
| `Fugue` | 1,000 | 28 B | 10,760 B | **384.3×** |
| `AW-ORSet` | 10,000 | 29 B | 149,887 B | **5,168.5×** |
| `LWW-Map` | 10,000 | 40 B | 259,760 B | **6,494.0×** |
| `Fugue` | 10,000 | 28 B | 109,760 B | **3,920.0×** |

## Local Verification & Security Scripts

```bash
# Full local CI: rustfmt, MSRV 1.85.0 + stable clippy/tests/doctests/no_std,
# < 60 KiB WASM build + optimization gate on both toolchains, and TypeScript SDK tests
./scripts/verify.sh

# Security & zero-dependency gate: gitleaks (git + working tree), cargo-audit,
# npm audit --omit=dev --audit-level=high, and zero-dependency / hygiene checks
./scripts/security.sh
```

## License

MIT — see [`LICENSE`](LICENSE).
