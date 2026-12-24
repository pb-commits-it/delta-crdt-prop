# `delta-crdt-prop`

Zero-dependency causal delta-state CRDT library (`AW-ORSet`, `MV-Register`, `LWW-Map`, and `Fugue` maximal-non-interleaving sequence/text) in `#![no_std]` + `alloc` safe Rust (`#![forbid(unsafe_code)]`, MSRV `1.85.0`), compiled to both native Rust and a `< 35 KB` raw WebAssembly module (`33.7 KB` raw / `15.8 KB` gzipped) with a zero-runtime-dependency TypeScript SDK and a deterministic 8-peer 500,000-operation network-chaos proof suite.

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
          │   crates/delta-crdt-wasm (no_std cdylib, 33,672 B raw .wasm)        │
          │   Owned I/O buffers · Generational handles · 64 MiB capped freelist │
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
  - `Fugue<T>` + `StabilityTracker`: `FugueMax` maximal-non-interleaving sequence/text CRDT (Weidner & Kleppmann, 2023) with iterative Kahn combined-DAG causal readiness (handling out-of-order orphans, delete-before-insert deltas, and adversarial post-join cycles without panics), tombstone-avoiding `insert`, and decentralized 2-round causal-stability GC (`compact_tombstones`) that prunes leaves, collapses zero-sibling degree-1 chains, clears dead `right_origin` anchors, and prunes `cleared_ro` entries to keep metadata strictly $O(\text{live\_len})$ (`0` nodes when drained empty).
  - `CausalDigest` / `FugueDigest`: exact peer-digest anti-entropy (`delta_since`) transmitting deletions of already-observed dots without full-state shipping.
  - `WireEncode` / `WireDecode`: canonical `DCRD` v1 unsigned LEB128 binary codec enforcing pre-allocation bounds (`MAX_WIRE_BYTES = 16 MiB`, `MAX_COLLECTION_LEN = 1,000,000`, `MAX_STRING_BYTES = 1 MiB`), minimal varints, UTF-8 validity, and full causal/dot-store invariants.
- **`crates/delta-crdt-wasm`** — `#![no_std]` `cdylib` (`wasm32-unknown-unknown`) with an audited `64 MiB`-capped coalescing freelist allocator, Rust-owned input/result staging buffers (no raw JS-driven `dealloc`), generational handle slab (`MAX_HANDLES = 4096`), and single-threaded re-entrancy guard.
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

## Measured Verification & Benchmarks

All measurements below are **CPU-only** (`AMD Ryzen 7 9700X`, Linux `x86_64`, Rust `1.100.1` `--release` and MSRV `1.85.0`, Node.js `v24.8.0`). **GPU: not measured.**

### 1. WebAssembly Binary Size (`< 35 KB` Raw Target)

| Toolchain | Raw `.wasm` (`wasm-opt -Oz`) | Gzipped (`.wasm.gz`) | Gate (`< 35,840 B`) |
|---|---:|---:|---|
| Rust `1.100.1` (`stable`) | **`33,672` B** (`32.88 KiB`) | `15,849` B (`15.48 KiB`) | PASS |
| Rust `1.85.0` (MSRV) | **`35,813` B** (`34.97 KiB`) | `16,604` B (`16.21 KiB`) | PASS |

### 2. Deterministic 8-Peer 500,000-Op Network-Chaos Proof

Command: `./target/release/delta-crdt-sim chaos-proof --peers 8 --ops 500000 --seed 202612230030` (1-min host load `12.50`, elapsed `1.330 s`, `375,802 ops/s`):

- **Chaos injected:** `567,662` canonical wire packets sent (`39.2 MB` total), `268,051` delivered, `334,696` dropped (rotating 2-way, 3-way, and asymmetric-ring partitions across `200` epochs + `20%` probabilistic loss), `35,085` duplicated (`15%`), `223,571` out-of-order delayed (`0..=24` ticks), `335` decentralized `delta_since` rounds, `2,696` `compact_tombstones` GC runs.
- **Post-heal convergence:** `100%` bit-identical across all 8 peers (`PartialEq`, canonical wire bytes, and FIPS 180-4 SHA-256 digest):

| CRDT | Ops | Final Live | Peak Tombstones | Final Tombstones | Max Context Intervals | Converged Wire Size | Converged SHA-256 (prefix) |
|---|---:|---:|---:|---:|---:|---:|---|
| `AW-ORSet` | 125,000 | 48 | 0 | **0** | 8 | 366 B | `92a837647a03754d` |
| `MV-Register` | 125,000 | 4 | 0 | **0** | 8 | 72 B | `dac3cb82bca31c2c` |
| `LWW-Map` | 125,000 | 53 | 0 | **0** | 8 | 936 B | `457979c2aa6bd0a6` |
| `Fugue` | 125,000 | 125 | 1,191 | **65** (`0.52× live`) | 8 | 3,540 B | `f78d447b59cc23d3` |
| `Fugue` (post-drain GC) | — | 0 | — | **0** (`0` nodes) | 8 | — | `100%` reclaimed |

### 3. Adversarial Property & Wire Parser Fuzzing

Command: `./target/release/delta-crdt-sim lattice-fuzz --trials 250 --wire-cases 15000 --seed 202612230031` (`0.008 s`):

- **Semilattice laws:** `250` randomized 3-way trials across `CausalContext`, `AW-ORSet`, `MV-Register`, `LWW-Map`, and `Fugue` (commutativity, associativity, idempotence, bottom identity, $\delta \sqsubseteq S$, and wire-roundtripped `delta_since` equivalence including asymmetric GC and out-of-order deletes) — `100%` PASS.
- **Wire parser fuzzing:** `15,000` adversarial inputs across all 8 wire tags — `14,790` clean `Err(WireError)`, `210` structurally valid mutations `100%` canonical roundtrip verified, **`0` panics**.

### 4. CPU Microbenchmarks & Delta Wire Compression

Command: `./target/release/delta-crdt-sim bench-report --samples 1000` (CPU-only; GPU: not measured; 1-min host load `12.50`):

| Operation | p50 (ns) | p95 (ns) | p99 (ns) | mean (ns) |
|---|---:|---:|---:|---:|
| `AW-ORSet` insert ($N = 1{,}000$) | 136.8 | 177.2 | 200.1 | 156.8 |
| `AW-ORSet` delta join ($N = 1{,}000$) | 5,634.4 | 5,854.9 | 6,242.8 | 5,587.8 |
| `MV-Register` write | 34.0 | 47.7 | 52.8 | 34.1 |
| `MV-Register` delta join | 18.3 | 20.4 | 22.5 | 18.6 |
| `LWW-Map` put ($N = 1{,}000$) | 153.7 | 187.8 | 200.4 | 169.5 |
| `LWW-Map` delta join ($N = 1{,}000$) | 3,402.1 | 3,549.8 | 3,770.9 | 3,416.6 |
| `Fugue` insert ($N = 500$) | 207.8 | 408.5 | 531.0 | 213.4 |
| `Fugue` delta join ($N = 500$) | 23,785.0 | 36,669.0 | 37,692.0 | 24,725.9 |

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
# <35 KB WASM build + optimization gate on both toolchains, and TypeScript SDK tests
./scripts/verify.sh

# Security & zero-dependency gate: gitleaks (git + working tree), cargo-audit,
# npm audit --omit=dev --audit-level=high, and zero-dependency / hygiene checks
./scripts/security.sh
```

## License

MIT — see [`LICENSE`](LICENSE).
