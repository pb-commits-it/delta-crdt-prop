import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import {
  DeltaCrdtError,
  DeltaCrdtInstanceDeadError,
  DeltaCrdtRuntime,
  DeltaLogPartialReplayError,
  MAX_DELTALOG_RECORD_BYTES,
  MAX_DOC_PATH_BYTES,
  MAX_DOC_SET_ELEM_BYTES,
  MAX_DOC_VALUE_BYTES,
  MAX_INPUT_BYTES,
  WasmErrorCode,
  WireTag,
} from "../src/index.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const WASM_PATH =
  process.env["DELTA_CRDT_WASM_PATH"] ||
  resolve(
    __dirname,
    "../../..",
    process.env["CARGO_TARGET_DIR"] || "target",
    "wasm32-unknown-unknown/wasm-release/delta_crdt_wasm.opt.wasm",
  );
const WASM_FULL_PATH =
  process.env["DELTA_CRDT_WASM_FULL_PATH"] ||
  resolve(
    __dirname,
    "../../..",
    process.env["CARGO_TARGET_DIR"] || "target",
    "wasm32-unknown-unknown/wasm-release/delta_crdt_wasm_full.opt.wasm",
  );

/** Generous per-payload budget; the pre-fix module took 3.5 s to 348 s. */
const BUDGET_MS = 5_000;

async function loadRuntime(): Promise<DeltaCrdtRuntime> {
  return DeltaCrdtRuntime.instantiate(await readFile(WASM_PATH));
}

async function loadFullRuntime(): Promise<DeltaCrdtRuntime> {
  return DeltaCrdtRuntime.instantiate(await readFile(WASM_FULL_PATH));
}

function toHex(bytes: Uint8Array): string {
  return Buffer.from(bytes).toString("hex");
}

/** Minimal `DCRD` v1 wire builder (canonical LEB128). */
class Wire {
  readonly bytes: number[] = [];

  constructor(tag: number) {
    this.bytes.push(0x44, 0x43, 0x52, 0x44, 0x01, tag);
  }

  u8(v: number): this {
    this.bytes.push(v);
    return this;
  }

  uleb(v: number): this {
    let x = v;
    do {
      let b = x % 128;
      x = Math.floor(x / 128);
      if (x > 0) b |= 0x80;
      this.bytes.push(b);
    } while (x > 0);
    return this;
  }

  dot(r: number, s: number): this {
    return this.uleb(r).uleb(s);
  }

  optDot(d: [number, number] | null): this {
    return d === null ? this.u8(0) : this.u8(1).dot(d[0], d[1]);
  }

  /** Context of single-dot `(r, 1)` ranges for `replicas` (ascending). */
  ctxSingles(replicas: number[]): this {
    this.uleb(replicas.length);
    for (const r of replicas) this.uleb(r).uleb(1).uleb(1).uleb(1);
    return this;
  }

  /** Context `{(r, lo..=hi)}` for the listed per-replica sorted seqs. */
  ctxRuns(runs: Map<number, number[]>): this {
    const replicas = [...runs.keys()].sort((a, b) => a - b);
    this.uleb(replicas.length);
    for (const r of replicas) {
      const seqs = runs.get(r)!.slice().sort((a, b) => a - b);
      const ivs: Array<[number, number]> = [];
      for (const s of seqs) {
        const last = ivs[ivs.length - 1];
        if (last !== undefined && last[1] + 1 === s) last[1] = s;
        else ivs.push([s, s]);
      }
      this.uleb(r).uleb(ivs.length);
      for (const [lo, hi] of ivs) this.uleb(lo).uleb(hi);
    }
    return this;
  }

  done(): Uint8Array {
    return Uint8Array.from(this.bytes);
  }
}

type RawNode = {
  dot: [number, number];
  parent: [number, number] | null;
  right: boolean;
  ro: [number, number] | null;
};

function fugueMessage(nodes: RawNode[]): Uint8Array {
  nodes.sort((a, b) => a.dot[0] - b.dot[0] || a.dot[1] - b.dot[1]);
  const runs = new Map<number, number[]>();
  for (const n of nodes) {
    const list = runs.get(n.dot[0]) ?? [];
    list.push(n.dot[1]);
    runs.set(n.dot[0], list);
  }
  const w = new Wire(0x05).ctxRuns(runs).uleb(0).uleb(0).uleb(0);
  w.uleb(nodes.length);
  for (const n of nodes) {
    w.dot(n.dot[0], n.dot[1]).optDot(n.parent).u8(n.right ? 1 : 0);
    w.optDot(n.ro).u8(1).uleb(0x78);
  }
  return w.done();
}

function timed(label: string, f: () => void): void {
  const t0 = performance.now();
  f();
  const ms = performance.now() - t0;
  assert.ok(ms < BUDGET_MS, `${label} took ${ms.toFixed(0)} ms`);
}

test("zigzag-sequence chain resolves in linear time", async () => {
  const rt = await loadRuntime();
  const f = rt.createFugueText();
  const n = 40_000;
  const m = n / 2 + 1;
  const seq = (k: number) => (k % 2 === 0 ? m + k / 2 : m - (k + 1) / 2);
  const nodes: RawNode[] = [];
  for (let k = 0; k < n; k++) {
    nodes.push({
      dot: [1, seq(k)],
      parent: k === 0 ? null : [1, seq(k - 1)],
      right: true,
      ro: null,
    });
  }
  const msg = fugueMessage(nodes);
  timed("zigzag applyDelta", () => f.applyDelta(msg));
  assert.equal(f.len(), n);
  // Local edits no longer rebuild the whole document either.
  timed("200 local inserts", () => {
    for (let i = 0; i < 200; i++) f.insertChar(2n, n / 2 + i, "y");
  });
  f.free();
});

test("deep chain with a wide right-origin sibling group", async () => {
  const rt = await loadRuntime();
  const f = rt.createFugueText();
  const d = 30_000;
  const k = 30_000;
  const nodes: RawNode[] = [];
  for (let i = 1; i <= d; i++) {
    nodes.push({ dot: [1, i], parent: i === 1 ? null : [1, i - 1], right: true, ro: null });
  }
  nodes.push({ dot: [2, 1], parent: [1, d], right: true, ro: null });
  for (let j = 1; j <= k; j++) {
    nodes.push({ dot: [3, j], parent: [2, 1], right: true, ro: [1, 1 + ((j * 7919) % d)] });
  }
  const msg = fugueMessage(nodes);
  assert.ok(msg.byteLength < MAX_INPUT_BYTES);
  timed("sibling-bomb applyDelta", () => f.applyDelta(msg));
  assert.equal(f.len(), d + 1 + k);
  f.free();
});

test("split-replica dot store decodes in linear time", async () => {
  const rt = await loadRuntime();
  const s = rt.createAwOrSet();
  const n = 90_000;
  const all = Array.from({ length: n }, (_, i) => i + 1);
  const w = new Wire(0x02).ctxSingles(all).uleb(2);
  for (const [elem, lo, hi] of [
    [0x61, n / 2 + 1, n],
    [0x62, 1, n / 2],
  ] as const) {
    w.uleb(1).u8(elem).uleb(hi - lo + 1);
    for (let r = lo; r <= hi; r++) w.dot(r, 1);
  }
  const msg = w.done();
  timed("split-replica applyDelta", () => s.applyDelta(msg));
  assert.deepEqual(s.elements(), ["a", "b"]);
  timed("digest", () => s.digest());
  s.free();
});

test("oversized and heap-exhausting inputs are refused, never trap", async () => {
  const rt = await loadRuntime();
  const s = rt.createAwOrSet();
  // ~10 MB message that used to trap the module for good.
  const big = new Uint8Array(10_000_000);
  assert.throws(
    () => s.applyDelta(big),
    (err: unknown) =>
      err instanceof DeltaCrdtError && err.code === WasmErrorCode.ResourceLimit,
  );
  // Dense valid entries near the size cap: decoded size is ~30x the wire size.
  const fill = (handle: typeof s, base: number) => {
    const count = 60_000;
    const w = new Wire(0x02);
    w.ctxSingles(Array.from({ length: count }, (_, i) => base + i));
    w.uleb(count);
    for (let i = 0; i < count; i++) {
      const key = (base + i).toString(36).padStart(4, "0");
      w.uleb(key.length);
      for (const ch of key) w.u8(ch.charCodeAt(0));
      w.uleb(1).dot(base + i, 1);
    }
    const msg = w.done();
    assert.ok(msg.byteLength <= MAX_INPUT_BYTES, `${msg.byteLength}`);
    handle.applyDelta(msg);
  };
  let refused = 0;
  const handles = [s];
  for (let round = 0; round < 8; round++) {
    const h = round === 0 ? s : rt.createAwOrSet();
    if (round > 0) handles.push(h);
    try {
      fill(h, 1 + round * 200_000);
    } catch (err) {
      assert.ok(
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.ResourceLimit,
        `unexpected ${String(err)}`,
      );
      refused++;
    }
    assert.equal(rt.isDead, false);
  }
  assert.ok(refused > 0, "heap budget never engaged");
  // The instance stays fully usable: free state, then keep working.
  for (const h of handles) h.free();
  const after = rt.createFugueText();
  after.insertText(1n, 0, "still alive");
  assert.equal(after.toText(), "still alive");
  after.free();
});

test("growing one document until the heap budget engages never traps", async () => {
  const rt = await loadRuntime();
  const f = rt.createFugueText();
  const chunk = "x".repeat(20_000);
  let refused = false;
  for (let i = 0; i < 40 && !refused; i++) {
    try {
      f.insertText(1n, f.len(), chunk);
    } catch (err) {
      assert.ok(
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.ResourceLimit,
        `unexpected ${String(err)}`,
      );
      refused = true;
    }
    assert.equal(rt.isDead, false);
  }
  assert.ok(refused, "budget never engaged");
  // The refused document stays readable, exportable and editable down.
  const n = f.len();
  assert.equal(f.toText().length, n);
  assert.ok(f.encode().byteLength > 0);
  assert.ok(f.digest().byteLength > 0);
  for (let i = n - 1; i >= 0; i--) f.deleteAt(i);
  assert.equal(f.len(), 0);
  // GC reclaims the tombstones and the document can grow again.
  const t = rt.createStabilityTracker([1n]);
  assert.equal(t.observe(1n, f.stabilityReport(1n)), true);
  f.compactTombstones(t);
  assert.equal(f.nodeCount(), 0);
  f.insertText(1n, 0, chunk);
  assert.equal(f.len(), 20_000);
  t.free();
  f.free();
  const g = rt.createFugueText();
  g.insertText(1n, 0, chunk);
  assert.equal(g.len(), 20_000);
  g.free();
});

test("a document grown to the local limit syncs to a fresh peer in chunks", async () => {
  const rt = await loadRuntime();
  const peerRt = await loadRuntime();
  const a = rt.createFugueText();
  const b = peerRt.createFugueText();
  try {
    // Grow until the local-edit budget refuses.
    for (let i = 0; i < 40; i++) {
      try {
        a.insertText(1n, a.len(), "x".repeat(20_000));
      } catch (err) {
        assert.ok(
          err instanceof DeltaCrdtError && err.code === WasmErrorCode.ResourceLimit,
          `unexpected ${String(err)}`,
        );
        break;
      }
    }
    assert.ok(a.len() >= 100_000, `grew only to ${a.len()}`);
    assert.ok(a.encode().byteLength > MAX_INPUT_BYTES, "full state must exceed one message");
    let rounds = 0;
    for (;;) {
      const { delta, complete } = a.deltaSinceChunk(b.digest(), 512 * 1024);
      assert.ok(delta.byteLength <= MAX_INPUT_BYTES);
      b.applyDelta(delta);
      rounds++;
      if (complete) break;
      assert.ok(rounds < 1_000);
    }
    assert.ok(rounds >= 2);
    assert.equal(b.len(), a.len());
    assert.deepEqual(b.encode(), a.encode());
    assert.equal(rt.isDead || peerRt.isDead, false);
  } finally {
    a.free();
    b.free();
  }
});

test("near-cap values stay syncable; oversized local values are refused", async () => {
  const rt = await loadRuntime();
  const peerRt = await loadRuntime();
  const s = rt.createAwOrSet();
  const peer = peerRt.createAwOrSet();
  try {
    assert.throws(
      () => s.insert(1n, "v".repeat(MAX_INPUT_BYTES)),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.ResourceLimit,
    );
    const big = "v".repeat(MAX_INPUT_BYTES - 64 * 1024);
    const delta = s.insert(1n, big);
    assert.ok(delta.byteLength <= MAX_INPUT_BYTES);
    s.insert(1n, "w".repeat(MAX_INPUT_BYTES - 64 * 1024));
    // Two near-cap values never share one chunk.
    let rounds = 0;
    for (;;) {
      const { delta: d, complete } = s.deltaSinceChunk(peer.digest(), 0xffff_ffff);
      assert.ok(d.byteLength <= MAX_INPUT_BYTES, `${d.byteLength}`);
      peer.applyDelta(d);
      rounds++;
      if (complete) break;
    }
    assert.equal(rounds, 2);
    assert.equal(peer.len(), 2);
  } finally {
    s.free();
    peer.free();
  }
});

test("a huge chunk request on a full document is bounded, never traps", async () => {
  const rt = await loadRuntime();
  const f = rt.createFugueText();
  try {
    for (let i = 0; i < 40; i++) {
      try {
        f.insertText(1n, f.len(), "x".repeat(20_000));
      } catch {
        break;
      }
    }
    const empty = (await loadRuntime()).createFugueText().digest();
    const { delta, complete } = f.deltaSinceChunk(empty, 0xffff_ffff);
    assert.ok(delta.byteLength <= MAX_INPUT_BYTES);
    assert.equal(complete, false);
    assert.equal(rt.isDead, false);
  } finally {
    f.free();
  }
});

test("a bulk paste larger than the heap can absorb is refused up front", async () => {
  const rt = await loadRuntime();
  const f = rt.createFugueText();
  try {
    assert.throws(
      () => f.insertText(1n, 0, "a".repeat(300_000)),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.ResourceLimit,
    );
    assert.equal(rt.isDead, false);
    f.insertText(1n, 0, "a".repeat(100_000));
    assert.equal(f.len(), 100_000);
  } finally {
    f.free();
  }
});

test("digests above 1 MiB are accepted for (chunked) sync", async () => {
  const rt = await loadRuntime();
  const peerRt = await loadRuntime();
  const s = rt.createAwOrSet();
  const peer = peerRt.createAwOrSet();
  try {
    // 91k single-dot replicas: the peer's digest exceeds 1 MiB.
    const n = 91_000;
    const w = new Wire(0x02).ctxSingles(Array.from({ length: n }, (_, i) => i + 1)).uleb(1);
    w.uleb(1).u8(0x61).uleb(n);
    for (let r = 1; r <= n; r++) w.dot(r, 1);
    peer.applyDelta(w.done());
    const digest = peer.digest();
    assert.ok(digest.byteLength > MAX_INPUT_BYTES, `${digest.byteLength}`);
    s.insert(500_000n, "b");
    const { delta, complete } = s.deltaSinceChunk(digest, 64 * 1024);
    assert.equal(complete, true);
    peer.applyDelta(delta);
    assert.deepEqual(peer.elements(), ["a", "b"]);
    assert.ok(s.deltaSince(digest).byteLength > 0);
  } finally {
    s.free();
    peer.free();
  }
});

test("chunks with wide dot encodings still fit the input cap", async () => {
  const rt = await loadRuntime();
  const peerRt = await loadRuntime();
  const a = rt.createFugueText();
  const b = peerRt.createFugueText();
  try {
    // 24k nodes, each from its own 52-bit replica with a 52-bit sequence
    // number, chained: every node and its context interval encode wide.
    const big = 2 ** 52;
    const total = 24_000;
    for (const [lo, hi] of [
      [0, 12_000],
      [12_000, total],
    ] as const) {
      const nodes: RawNode[] = [];
      for (let i = lo; i < hi; i++) {
        nodes.push({
          dot: [big + i, big + 1],
          parent: i === 0 ? null : [big + i - 1, big + 1],
          right: true,
          ro: null,
        });
      }
      const msg = fugueMessage(nodes);
      assert.ok(msg.byteLength <= MAX_INPUT_BYTES, `${msg.byteLength}`);
      a.applyDelta(msg);
    }
    assert.equal(a.len(), total);
    let rounds = 0;
    for (;;) {
      const { delta, complete } = a.deltaSinceChunk(b.digest(), 0xffff_ffff);
      assert.ok(delta.byteLength <= MAX_INPUT_BYTES, `chunk ${delta.byteLength}`);
      b.applyDelta(delta);
      rounds++;
      if (complete) break;
      assert.ok(rounds < 100);
    }
    assert.equal(b.len(), total);
  } finally {
    a.free();
    b.free();
  }
});

test("an edit retiring many concurrent dots ships via chunked sync", async () => {
  const rt = await loadRuntime();
  const peerRt = await loadRuntime();
  const a = rt.createAwOrSet();
  const b = peerRt.createAwOrSet();
  try {
    // 122.5k concurrent dots (40-bit replica IDs) for one element, delivered
    // in individually valid messages.
    const base = 2 ** 40;
    for (let part = 0; part < 7; part++) {
      const reps = Array.from({ length: 17_500 }, (_, i) => base + part * 17_500 + i);
      const w = new Wire(0x02).ctxSingles(reps).uleb(1).uleb(1).u8(0x61).uleb(reps.length);
      for (const r of reps) w.dot(r, 1);
      const msg = w.done();
      assert.ok(msg.byteLength <= MAX_INPUT_BYTES, `${msg.byteLength}`);
      a.applyDelta(msg);
      b.applyDelta(msg);
    }
    const delta = a.insert(7n, "a");
    assert.ok(delta.byteLength > MAX_INPUT_BYTES, "local delta too large to ship directly");
    let rounds = 0;
    for (;;) {
      const { delta: d, complete } = a.deltaSinceChunk(b.digest(), 128 * 1024);
      assert.ok(d.byteLength <= MAX_INPUT_BYTES);
      b.applyDelta(d);
      rounds++;
      if (complete) break;
      assert.ok(rounds < 100);
    }
    assert.deepEqual(b.encode(), a.encode());
  } finally {
    a.free();
    b.free();
  }
});

test("a near-cap remote value and a removal never share an oversized chunk", async () => {
  const rt = await loadRuntime();
  const peerRt = await loadRuntime();
  const a = rt.createAwOrSet();
  const b = peerRt.createAwOrSet();
  try {
    b.applyDelta(a.insert(1n, "old"));
    a.remove("old");
    // A remote value whose message is exactly at the 1 MiB cap.
    const build = (len: number) => {
      const w = new Wire(0x02).ctxSingles([9]).uleb(1).uleb(len);
      for (let i = 0; i < len; i++) w.u8(0x62);
      return w.uleb(1).dot(9, 1).done();
    };
    let len = MAX_INPUT_BYTES - 32;
    while (build(len + 1).byteLength <= MAX_INPUT_BYTES) len++;
    const msg = build(len);
    assert.equal(msg.byteLength, MAX_INPUT_BYTES);
    a.applyDelta(msg);
    let rounds = 0;
    for (;;) {
      const { delta, complete } = a.deltaSinceChunk(b.digest(), 0xffff_ffff);
      assert.ok(delta.byteLength <= MAX_INPUT_BYTES, `chunk ${delta.byteLength}`);
      b.applyDelta(delta);
      rounds++;
      if (complete) break;
      assert.ok(rounds < 10);
    }
    assert.deepEqual(b.encode(), a.encode());
    assert.equal(b.contains("old"), false);
  } finally {
    a.free();
    b.free();
  }
});

test("a trapped instance is reported dead instead of failing silently", async () => {
  const bytes = await readFile(WASM_PATH);
  const original = WebAssembly.instantiate;
  let trapNext = false;
  // Wrap the real exports so the next crdt_call traps like an OOM would.
  (WebAssembly as { instantiate: unknown }).instantiate = async (
    src: BufferSource,
    imports: WebAssembly.Imports,
  ) => {
    const result = (await original(src, imports)) as WebAssembly.WebAssemblyInstantiatedSource;
    const raw = result.instance.exports as Record<string, unknown>;
    const crdtCall = raw["crdt_call"] as (...a: unknown[]) => number;
    const exports = {
      ...raw,
      crdt_call: (...a: unknown[]) => {
        if (trapNext) throw new WebAssembly.RuntimeError("unreachable");
        return crdtCall(...a);
      },
    };
    return { module: result.module, instance: { exports } };
  };
  let rt: DeltaCrdtRuntime;
  try {
    rt = await DeltaCrdtRuntime.instantiate(bytes);
  } finally {
    (WebAssembly as { instantiate: unknown }).instantiate = original;
  }
  const f = rt.createFugueText();
  f.insertText(1n, 0, "ok");
  trapNext = true;
  assert.throws(() => f.insertText(1n, 0, "x"), DeltaCrdtInstanceDeadError);
  trapNext = false;
  assert.equal(rt.isDead, true);
  assert.throws(() => f.toText(), DeltaCrdtInstanceDeadError);
  assert.throws(() => rt.createAwOrSet(), DeltaCrdtInstanceDeadError);
});

test("insertText is atomic, linear, and matches per-character inserts", async () => {
  const rt = await loadRuntime();
  const a = rt.createFugueText();
  const b = rt.createFugueText();
  try {
    const d1 = a.insertText(1n, 0, "hello world");
    b.applyDelta(d1);
    assert.equal(b.toText(), "hello world");
    // Out of bounds: nothing is applied.
    assert.throws(
      () => a.insertText(1n, 99, "zz"),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.IndexOutOfBounds,
    );
    assert.equal(a.toText(), "hello world");
    // Lone surrogates are rejected before anything is applied.
    assert.throws(() => a.insertText(1n, 0, "a\uD800b"), RangeError);
    assert.equal(a.toText(), "hello world");
    const d2 = a.insertText(1n, 5, ", 🌍 big");
    b.applyDelta(d2);
    assert.equal(a.toText(), "hello, 🌍 big world");
    assert.deepEqual(a.encode(), b.encode());
    // A large paste is one call and one delta (kept under the 1 MiB input cap).
    const paste = "p".repeat(50_000);
    let delta: Uint8Array = new Uint8Array(0);
    timed("50k-char paste", () => {
      delta = a.insertText(1n, 3, paste);
    });
    timed("remote join of paste", () => b.applyDelta(delta));
    assert.equal(b.len(), a.len());
  } finally {
    a.free();
    b.free();
  }
});

test("pasting below many higher-ID nodes splices once (no per-character memmove)", async () => {
  const rt = await loadRuntime();
  const f = rt.createFugueText();
  try {
    // Existing text from a high replica ID; the paste comes from a lower ID,
    // so the new dots sort before every existing node.
    f.insertText(9n, 0, "h".repeat(40_000));
    timed("40k-char low-ID paste into 40k-char doc", () => {
      f.insertText(1n, 20_000, "l".repeat(40_000));
    });
    assert.equal(f.len(), 80_000);
  } finally {
    f.free();
  }
});

test("local edits stay linear when the writer's own context is fragmented", async () => {
  const rt = await loadRuntime();
  const f = rt.createFugueText();
  try {
    // Replica 1's own dots arrive as 60k separate intervals (seq 2, 4, ...).
    const nodes: RawNode[] = [];
    for (let i = 1; i <= 60_000; i++) {
      nodes.push({ dot: [1, 2 * i], parent: null, right: true, ro: null });
    }
    const msg = fugueMessage(nodes);
    assert.ok(msg.byteLength < MAX_INPUT_BYTES);
    f.applyDelta(msg);
    timed("20k-char paste with a fragmented own context", () => {
      f.insertText(1n, 0, "y".repeat(20_000));
    });
    timed("2k single inserts with a fragmented own context", () => {
      for (let i = 0; i < 2_000; i++) f.insertChar(1n, i, "z");
    });
    assert.equal(f.len(), 82_000);
  } finally {
    f.free();
  }
});

test("lone-surrogate keys are rejected instead of colliding with U+FFFD", async () => {
  const rt = await loadRuntime();
  const s = rt.createAwOrSet();
  const m = rt.createLwwMap();
  try {
    s.insert(1n, "\uFFFD");
    assert.throws(() => s.insert(1n, "\uD800"), RangeError);
    assert.throws(() => s.contains("\uDC00"), RangeError);
    assert.throws(() => m.put(1n, "\uD800", "v", 1n), RangeError);
    assert.throws(() => m.put(1n, "k", "\uDBFF", 1n), RangeError);
    assert.deepEqual(s.elements(), ["\uFFFD"]);
    s.insert(1n, "😀");
    assert.equal(s.contains("😀"), true);
  } finally {
    s.free();
    m.free();
  }
});

test("stability reports are bound to the authenticated sender", async () => {
  const rt = await loadRuntime();
  const f = rt.createFugueText();
  const t = rt.createStabilityTracker([1n, 2n, 3n]);
  try {
    f.insertText(1n, 0, "x");
    const report1 = f.stabilityReport(1n);
    assert.equal(t.observe(3n, report1), false, "sender 3 cannot speak for 1");
    assert.equal(t.observe(1n, report1), true);
  } finally {
    f.free();
    t.free();
  }
});

test("native-vs-WASM same-dot adversarial collision parity across all 5 CRDTs", async () => {
  const compactRt = await loadRuntime();
  const fullRt = await loadFullRuntime();

  // 1. AwOrSet: conflicting same-dot (1,1) for "alpha" vs "beta" -> pinned native merged hex
  {
    const a = compactRt.createAwOrSet();
    const b = compactRt.createAwOrSet();
    const ab = compactRt.createAwOrSet();
    const ba = compactRt.createAwOrSet();
    try {
      const da = a.insert(1n, "alpha");
      const db = b.insert(1n, "beta");
      ab.applyDelta(da);
      ab.applyDelta(db);
      ba.applyDelta(db);
      ba.applyDelta(da);
      assert.deepEqual(ab.encode(), ba.encode());
      assert.equal(toHex(ab.encode()), "444352440102010101010100");
    } finally {
      a.free();
      b.free();
      ab.free();
      ba.free();
    }
  }

  // 2. MvRegister: conflicting same-dot (1,1) for "alpha" vs "beta" -> max wins ("beta")
  {
    const a = compactRt.createMvRegister();
    const b = compactRt.createMvRegister();
    const ab = compactRt.createMvRegister();
    const ba = compactRt.createMvRegister();
    try {
      const da = a.write(1n, "alpha");
      const db = b.write(1n, "beta");
      ab.applyDelta(da);
      ab.applyDelta(db);
      ba.applyDelta(db);
      ba.applyDelta(da);
      assert.deepEqual(ab.encode(), ba.encode());
      assert.equal(toHex(ab.encode()), "44435244010301010101010101010462657461");
    } finally {
      a.free();
      b.free();
      ab.free();
      ba.free();
    }
  }

  // 3. LwwMap: conflicting same-dot (1,1) on key "k" ts=10 -> max wins ("beta")
  {
    const a = compactRt.createLwwMap();
    const b = compactRt.createLwwMap();
    const ab = compactRt.createLwwMap();
    const ba = compactRt.createLwwMap();
    try {
      const da = a.put(1n, "k", "alpha", 10n);
      const db = b.put(1n, "k", "beta", 10n);
      ab.applyDelta(da);
      ab.applyDelta(db);
      ba.applyDelta(db);
      ba.applyDelta(da);
      assert.deepEqual(ab.encode(), ba.encode());
      assert.equal(
        toHex(ab.encode()),
        "444352440104010101010101016b0101010a0462657461",
      );
    } finally {
      a.free();
      b.free();
      ab.free();
      ba.free();
    }
  }

  // 4. FugueText: conflicting same-dot (1,1) 'A' vs 'B' -> max wins ('B')
  {
    const a = compactRt.createFugueText();
    const b = compactRt.createFugueText();
    const ab = compactRt.createFugueText();
    const ba = compactRt.createFugueText();
    try {
      const da = a.insertChar(1n, 0, "A");
      const db = b.insertChar(1n, 0, "B");
      ab.applyDelta(da);
      ab.applyDelta(db);
      ba.applyDelta(db);
      ba.applyDelta(da);
      assert.deepEqual(ab.encode(), ba.encode());
      assert.equal(
        toHex(ab.encode()),
        "44435244010501010101010000000101010001000142",
      );
    } finally {
      a.free();
      b.free();
      ab.free();
      ba.free();
    }
  }

  // 5. DocMap: conflicting same-dot (1,1) LWW + FugueText -> pinned native merged hex
  {
    const a = fullRt.createDocMap();
    const b = fullRt.createDocMap();
    const ab = fullRt.createDocMap();
    const ba = fullRt.createDocMap();
    try {
      a.putLww(1n, ["k"], "alpha", 10n);
      a.textInsert(1n, ["t"], 0, "A");
      b.putLww(1n, ["k"], "beta", 10n);
      b.textInsert(1n, ["t"], 0, "B");
      const encA = a.encode();
      const encB = b.encode();
      ab.applyDelta(encA);
      ab.applyDelta(encB);
      ba.applyDelta(encB);
      ba.applyDelta(encA);
      assert.deepEqual(ab.encode(), ba.encode());
      assert.equal(
        toHex(ab.encode()),
        "44435244010a010101010101046b0000010101010a04626574610101017401010101010000000101010001000142",
      );
    } finally {
      a.free();
      b.free();
      ab.free();
      ba.free();
    }
  }
});

test("DocMap rejects lone surrogates, invalid depth, and key/value caps without poisoning runtime", async () => {
  const rt = await loadFullRuntime();
  const doc = rt.createDocMap();
  try {
    // Lone surrogates rejected across paths, LWW string values, set elements, and text
    assert.throws(() => doc.putLww(1n, ["a\uD800"], "v", 1n), RangeError);
    assert.throws(() => doc.putLww(1n, ["a"], "bad\uDC00", 1n), RangeError);
    assert.throws(() => doc.setInsert(1n, ["s"], "\uDBFF"), RangeError);
    assert.throws(() => doc.textInsert(1n, ["t"], 0, "x\uD800y"), RangeError);

    // Empty path and depth > 16 rejected cleanly with InvalidInput
    assert.throws(
      () => doc.putLww(1n, [], "v", 1n),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.InvalidInput,
    );
    const tooDeep = Array.from({ length: 17 }, (_, i) => `p${i}`);
    assert.throws(
      () => doc.putLww(1n, tooDeep, "v", 1n),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.InvalidInput,
    );

    // Oversized escaped path, set element, and LWW value refused with ResourceLimit
    assert.throws(
      () => doc.putLww(1n, ["x".repeat(MAX_DOC_PATH_BYTES + 1)], "v", 1n),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.ResourceLimit,
    );
    assert.throws(
      () => doc.setInsert(1n, ["tags"], "e".repeat(MAX_DOC_SET_ELEM_BYTES + 1)),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.ResourceLimit,
    );
    assert.throws(
      () =>
        doc.putLww(
          1n,
          ["blob"],
          new Uint8Array(MAX_DOC_VALUE_BYTES + 1),
          1n,
        ),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.ResourceLimit,
    );

    assert.equal(rt.isDead, false);
    assert.equal(doc.len(), 0);
  } finally {
    doc.free();
  }
});

test("in-place snapshot encode near the local heap limit never traps", async () => {
  const rt = await loadFullRuntime();
  const f = rt.createFugueText();
  try {
    let lastValidSnap: Uint8Array | null = null;
    for (let i = 0; i < 40; i++) {
      try {
        f.insertText(1n, f.len(), "s".repeat(15_000));
      } catch (err) {
        assert.ok(
          err instanceof DeltaCrdtError &&
            err.code === WasmErrorCode.ResourceLimit,
        );
        break;
      }
      if (i % 4 === 0) {
        try {
          lastValidSnap = f.snapshot(BigInt(i + 1));
        } catch (err) {
          assert.ok(
            err instanceof DeltaCrdtError &&
              err.code === WasmErrorCode.ResourceLimit,
          );
        }
      }
    }
    // Exercise snapshot right at the saturated heap limit — must succeed or return ResourceLimit, never trap!
    try {
      const snap = f.snapshot(99n);
      assert.ok(snap.byteLength > 51);
      lastValidSnap = snap;
    } catch (err) {
      assert.ok(
        err instanceof DeltaCrdtError &&
          err.code === WasmErrorCode.ResourceLimit,
      );
    }
    assert.equal(rt.isDead, false);
    assert.ok(lastValidSnap !== null && lastValidSnap.byteLength > 51);

    // Verify the captured snapshot restores cleanly when <= 1 MiB.
    if (lastValidSnap.byteLength <= MAX_INPUT_BYTES) {
      const peerRt = await loadFullRuntime();
      const restored = peerRt.createFugueText();
      try {
        restored.restoreSnapshot(lastValidSnap);
        assert.ok(restored.len() > 0);
      } finally {
        restored.free();
      }
    }
  } finally {
    f.free();
  }
});

test("deltaSinceBuckets heap-budget parity, wrong-tag append rejection, and atomic DeltaLog replay", async () => {
  const rt = await loadFullRuntime();
  const storageRt = await loadFullRuntime();
  const f = rt.createFugueText();
  const s = storageRt.createAwOrSet();
  const atomicDst = storageRt.createAwOrSet();
  try {
    // Fill heap near limit, verify deltaSinceBuckets stays bounded and never traps.
    for (let i = 0; i < 40; i++) {
      try {
        f.insertText(1n, f.len(), "z".repeat(20_000));
      } catch {
        break;
      }
    }
    const emptyPeer = storageRt.createFugueText();
    const emptySlice = emptyPeer.digestBuckets(4, [0, 1, 2, 3]);
    emptyPeer.free();
    try {
      const { delta } = f.deltaSinceBuckets(4, [0, 1, 2, 3], emptySlice, 0xffff_ffff);
      assert.ok(delta.byteLength <= MAX_INPUT_BYTES);
    } catch (err) {
      assert.ok(
        err instanceof DeltaCrdtError &&
          err.code === WasmErrorCode.ResourceLimit,
      );
    }
    assert.equal(rt.isDead, false);

    // DeltaLogAppender rejects a delta whose wire tag disagrees with payloadTag.
    const appender = storageRt.createDeltaLogAppender(WireTag.AwOrSet, 0n);
    const badTagDelta = new Uint8Array([
      0x44, 0x43, 0x52, 0x44, 0x01, WireTag.DocMap, 0x00,
    ]);
    assert.throws(
      () => appender.append(badTagDelta),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.WireDecode,
    );

    // Atomic replay: record 1 valid, record 2 has valid header tag + valid chain hash
    // but malformed inner body -> replay fails closed without applying record 1!
    const goodDelta = s.insert(1n, "must-not-leak");
    appender.append(goodDelta);
    const corruptBody = new Uint8Array([
      0x44, 0x43, 0x52, 0x44, 0x01, WireTag.AwOrSet, 0xff, 0xff,
    ]);
    appender.append(corruptBody);
    assert.throws(
      () => atomicDst.replayDeltaLog(appender.toBytes()),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.WireDecode,
    );
    assert.equal(atomicDst.len(), 0);
  } finally {
    f.free();
    s.free();
    atomicDst.free();
  }
});

test("capabilities query stays exempt from heap-budget limits on a saturated runtime", async () => {
  const rt = await loadFullRuntime();
  const f = rt.createFugueText();
  try {
    for (let i = 0; i < 40; i++) {
      try {
        f.insertText(1n, f.len(), "c".repeat(20_000));
      } catch {
        break;
      }
    }
    assert.equal(rt.isDead, false);
    assert.equal(rt.capabilities.merkle, true);
    assert.equal(rt.capabilities.doc, true);
    assert.equal(rt.capabilities.storage, true);
  } finally {
    f.free();
  }
});

function buildExactAwOrSetDelta(rt: DeltaCrdtRuntime, targetBytes: number): Uint8Array {
  const s = rt.createAwOrSet();
  try {
    // Two large elements exceed MAX_LOCAL_INPUT_BYTES individually if combined, so split evenly.
    const half = Math.floor((targetBytes - 80) / 2);
    s.insert(1n, "a".repeat(half));
    s.insert(2n, "b".repeat(half));
    const baseLen = s.encode().byteLength;
    const rem = targetBytes - baseLen;
    assert.ok(rem >= 10, `unexpected baseLen=${baseLen} for target=${targetBytes}`);
    // Adding a single short element from replica 3 adds predictable bytes; refine with exact padding.
    const probe = rt.createAwOrSet();
    probe.applyDelta(s.encode());
    probe.insert(3n, "c");
    const overhead = probe.encode().byteLength - baseLen - 1;
    probe.free();
    let padLen = rem - overhead;
    // Account for ULEB128 length varint growth when padLen >= 128.
    s.insert(3n, "c".repeat(padLen));
    let enc = s.encode();
    if (enc.byteLength !== targetBytes) {
      const diff = targetBytes - enc.byteLength;
      const s2 = rt.createAwOrSet();
      try {
        s2.insert(1n, "a".repeat(half));
        s2.insert(2n, "b".repeat(half));
        s2.insert(3n, "c".repeat(padLen + diff));
        enc = s2.encode();
      } finally {
        s2.free();
      }
    }
    assert.equal(enc.byteLength, targetBytes);
    return enc;
  } finally {
    s.free();
  }
}

function buildManualDeltaLogFrame(
  payloadTag: number,
  prevHash: Uint8Array,
  seq: bigint,
  deltaBytes: Uint8Array,
): { frame: Uint8Array; chainHash: Uint8Array } {
  const seqBuf = Buffer.alloc(8);
  seqBuf.writeBigUInt64LE(seq, 0);
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32LE(deltaBytes.byteLength, 0);

  const hdrCheck = createHash("sha256")
    .update(Buffer.from("DCRD-LOG-V1-HDR", "ascii"))
    .update(Buffer.from([0xd1, payloadTag]))
    .update(prevHash)
    .update(seqBuf)
    .update(lenBuf)
    .digest()
    .subarray(0, 8);

  const chainHash = new Uint8Array(
    createHash("sha256")
      .update(Buffer.from("DCRD-LOG-V1-REC", "ascii"))
      .update(prevHash)
      .update(seqBuf)
      .update(Buffer.from([payloadTag]))
      .update(lenBuf)
      .update(deltaBytes)
      .digest(),
  );

  const frame = new Uint8Array(21 + deltaBytes.byteLength + 32);
  frame[0] = 0xd1;
  frame.set(seqBuf, 1);
  frame.set(lenBuf, 9);
  frame.set(hdrCheck, 13);
  frame.set(deltaBytes, 21);
  frame.set(chainHash, 21 + deltaBytes.byteLength);
  return { frame, chainHash };
}

test("replayDeltaLog verifies expectedHead and expectedBase before joining forged records", async () => {
  const rt = await loadFullRuntime();
  const honestSrc = rt.createAwOrSet();
  const attackerSrc = rt.createAwOrSet();
  const victim = rt.createAwOrSet();
  try {
    // Establish honest anchor + snapshot base.
    const honestApp = rt.createDeltaLogAppender(
      WireTag.AwOrSet,
      7n,
      new Uint8Array(32).fill(0x42),
    );
    honestApp.append(honestSrc.insert(1n, "honest-item"));
    const honestHead = honestApp.head;
    victim.insert(1n, "honest-item");

    // 1. Small valid forged log replayed in tolerant mode with honest expectedHead.
    const smallForged = rt.createDeltaLogAppender(WireTag.AwOrSet, 0n);
    smallForged.append(attackerSrc.insert(9n, "forged-small"));
    assert.throws(
      () =>
        victim.replayDeltaLog(smallForged.toBytes(), {
          tolerant: true,
          expectedHead: honestHead,
        }),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.WireDecode,
    );
    assert.deepEqual(victim.elements(), ["honest-item"]);

    // 2. Large (> 1 MiB) valid forged log with honest anchor hash appended at EOF
    //    to defeat naive trailing-32-byte checks, tested in both strict & tolerant modes.
    const bigForged = rt.createDeltaLogAppender(WireTag.AwOrSet, 0n);
    for (let i = 0; i < 3; i++) {
      bigForged.append(
        attackerSrc.insert(10n + BigInt(i), `evil-${i}-` + "x".repeat(400 * 1024)),
      );
    }
    const rawBig = bigForged.toBytes();
    assert.ok(rawBig.byteLength > 1_200_000);
    // Append honestHead.chainHash as trailing 32 bytes (corrupt tail) AND test raw chain-valid >1 MiB.
    const tricked = new Uint8Array(rawBig.byteLength + 32);
    tricked.set(rawBig, 0);
    tricked.set(honestHead.chainHash, rawBig.byteLength);

    for (const payload of [rawBig, tricked]) {
      for (const tolerant of [false, true]) {
        assert.throws(
          () =>
            victim.replayDeltaLog(payload, {
              tolerant,
              expectedHead: honestHead,
            }),
          (err: unknown) =>
            err instanceof DeltaCrdtError && err.code === WasmErrorCode.WireDecode,
        );
        assert.deepEqual(victim.elements(), ["honest-item"]);
      }
    }

    // 3. expectedBase mismatch rejects before joining any record.
    const dstBase = rt.createAwOrSet();
    try {
      assert.throws(
        () =>
          dstBase.replayDeltaLog(honestApp.toBytes(), {
            expectedBase: { epoch: 8n, digest: new Uint8Array(32).fill(0x42) },
            expectedHead: honestHead,
          }),
        (err: unknown) =>
          err instanceof DeltaCrdtError && err.code === WasmErrorCode.WireDecode,
      );
      assert.equal(dstBase.len(), 0);

      assert.throws(
        () =>
          dstBase.replayDeltaLog(honestApp.toBytes(), {
            expectedBase: { epoch: 7n, digest: new Uint8Array(32).fill(0x43) },
            expectedHead: honestHead,
          }),
        (err: unknown) =>
          err instanceof DeltaCrdtError && err.code === WasmErrorCode.WireDecode,
      );
      assert.equal(dstBase.len(), 0);

      // Matching expectedBase + expectedHead succeeds cleanly.
      const okRep = dstBase.replayDeltaLog(honestApp.toBytes(), {
        expectedBase: { epoch: 7n, digest: new Uint8Array(32).fill(0x42) },
        expectedHead: honestHead,
      });
      assert.equal(okRep.appliedRecords, 1);
      assert.deepEqual(dstBase.elements(), ["honest-item"]);
    } finally {
      dstBase.free();
    }
  } finally {
    honestSrc.free();
    attackerSrc.free();
    victim.free();
  }
});

test("DeltaLogAppender cap parity, exact 1,048,491 B roundtrip, and fail-closed oversized frame rejection", async () => {
  assert.equal(MAX_DELTALOG_RECORD_BYTES, 1_048_491);
  const buildRt = await loadFullRuntime();
  const maxDelta = buildExactAwOrSetDelta(buildRt, MAX_DELTALOG_RECORD_BYTES);
  const overDelta = buildExactAwOrSetDelta(buildRt, MAX_DELTALOG_RECORD_BYTES + 1);
  const smallSrc = buildRt.createAwOrSet();
  const smallDelta = smallSrc.insert(4n, "committed-after-max");
  smallSrc.free();

  // 1. Appender rejects MAX_DELTALOG_RECORD_BYTES + 1 with ResourceLimit.
  const app = buildRt.createDeltaLogAppender(WireTag.AwOrSet, 0n);
  assert.throws(
    () => app.append(overDelta),
    (err: unknown) =>
      err instanceof DeltaCrdtError && err.code === WasmErrorCode.ResourceLimit,
  );
  assert.equal(app.head.seq, 0n);

  // 2. Exact MAX_DELTALOG_RECORD_BYTES + second record roundtrips cleanly in strict & tolerant modes.
  app.append(maxDelta);
  app.append(smallDelta);
  const logBytes = app.toBytes();
  assert.ok(logBytes.byteLength > MAX_INPUT_BYTES);

  for (const tolerant of [false, true]) {
    const freshRt = await loadFullRuntime();
    const dst = freshRt.createAwOrSet();
    try {
      const rep = dst.replayDeltaLog(logBytes, {
        tolerant,
        expectedHead: app.head,
      });
      assert.equal(rep.appliedRecords, 2);
      assert.equal(rep.discardedTailBytes, 0);
      assert.equal(dst.len(), 4);
      assert.equal(dst.contains("committed-after-max"), true);
    } finally {
      dst.free();
    }
  }

  // 3. Intact oversized frame (1,048,500 B) followed by a second valid frame
  //    MUST fail closed with ResourceLimit even in tolerant mode — NEVER silently discarded as torn!
  const synthApp = buildRt.createDeltaLogAppender(WireTag.AwOrSet, 0n);
  const header = synthApp.headerBytes;
  const h0 = synthApp.head.chainHash;
  const oversizedDelta = buildExactAwOrSetDelta(buildRt, 1_048_500);
  const f1 = buildManualDeltaLogFrame(WireTag.AwOrSet, h0, 1n, oversizedDelta);
  const f2 = buildManualDeltaLogFrame(WireTag.AwOrSet, f1.chainHash, 2n, smallDelta);
  const oversizedLog = new Uint8Array(
    header.byteLength + f1.frame.byteLength + f2.frame.byteLength,
  );
  oversizedLog.set(header, 0);
  oversizedLog.set(f1.frame, header.byteLength);
  oversizedLog.set(f2.frame, header.byteLength + f1.frame.byteLength);

  for (const tolerant of [false, true]) {
    const freshRt = await loadFullRuntime();
    const dst = freshRt.createAwOrSet();
    try {
      assert.throws(
        () => dst.replayDeltaLog(oversizedLog, { tolerant }),
        (err: unknown) =>
          err instanceof DeltaCrdtError &&
          err.code === WasmErrorCode.ResourceLimit,
        `oversized intact frame must fail closed with ResourceLimit (tolerant=${tolerant})`,
      );
      assert.equal(dst.len(), 0);
    } finally {
      dst.free();
    }
  }
});

test("DeltaLog >= 8 MiB of 200 KiB LwwMap records replays into a fresh runtime via adaptive halving", async () => {
  const srcRt = await loadFullRuntime();
  const app = srcRt.createDeltaLogAppender(WireTag.LwwMap, 1n);
  const count = 42;
  for (let i = 0; i < count; i++) {
    // Distinct replica per record so every key carries a distinct live dot.
    const tmp = srcRt.createLwwMap();
    const key = `k${String(i).padStart(2, "0")}`;
    const val = String.fromCharCode(65 + (i % 26)).repeat(200 * 1024);
    const delta = tmp.put(BigInt(i + 1), key, val, BigInt(i + 1));
    tmp.free();
    app.append(delta);
  }
  const bigLog = app.toBytes();
  assert.ok(
    bigLog.byteLength > 8 * 1024 * 1024,
    `expected log > 8 MiB, got ${bigLog.byteLength} B`,
  );

  const dstRt = await loadFullRuntime();
  const dst = dstRt.createLwwMap();
  try {
    const rep = dst.replayDeltaLog(bigLog, { expectedHead: app.head });
    assert.equal(rep.appliedRecords, count);
    assert.equal(rep.discardedTailBytes, 0);
    assert.equal(rep.head.seq, BigInt(count));
    assert.deepEqual(rep.head.chainHash, app.head.chainHash);
    assert.equal(dst.len(), count);
    assert.equal(dst.get("k00")?.length, 200 * 1024);
    assert.equal(dst.get("k41")?.length, 200 * 1024);
  } finally {
    dst.free();
  }
});

test("DocMap WASM text join and deltaSinceBuckets reconstruct stay linear on front-sorting paths", async () => {
  const rt = await loadFullRuntime();
  const base = rt.createDocMap();
  const frontDoc = rt.createDocMap();
  const backDoc = rt.createDocMap();
  try {
    const n = 2_000;
    for (let i = 0; i < n; i++) {
      base.textInsert(1n, [`m_${String(i).padStart(4, "0")}`], 0, "m");
      frontDoc.textInsert(2n, [`a_${String(i).padStart(4, "0")}`], 0, "a");
      backDoc.textInsert(3n, [`z_${String(i).padStart(4, "0")}`], 0, "z");
    }
    const frontDelta = frontDoc.encode();
    const backDelta = backDoc.encode();

    const t0 = performance.now();
    timed("WASM DocMap join 2k front-sorting texts into 2k", () => {
      base.applyDelta(frontDelta);
    });
    const tFront = performance.now() - t0;
    assert.equal(base.len(), 2 * n);
    assert.equal(base.textString(["a_0000"]), "a");
    assert.equal(base.textString(["m_1999"]), "m");

    const base2 = rt.createDocMap();
    for (let i = 0; i < n; i++) {
      base2.textInsert(1n, [`m_${String(i).padStart(4, "0")}`], 0, "m");
    }
    const t1 = performance.now();
    timed("WASM DocMap join 2k back-sorting texts into 2k", () => {
      base2.applyDelta(backDelta);
    });
    const tBack = performance.now() - t1;
    assert.equal(base2.len(), 2 * n);
    assert.ok(
      tFront < 1_000 && tBack < 1_000,
      `front=${tFront.toFixed(1)}ms back=${tBack.toFixed(1)}ms`,
    );

    // Exercise WASM reconstruct_peer_digest via deltaSinceBuckets with front-sorting peer slice.
    const frontSlice = frontDoc.digestBuckets(4, [0, 1, 2, 3, 4, 5, 6, 7]);
    timed("WASM DocMap deltaSinceBuckets reconstruct with front-sorting slice", () => {
      const chunk = base2.deltaSinceBuckets(4, [0, 1, 2, 3, 4, 5, 6, 7], frontSlice, 64 * 1024);
      assert.ok(chunk.delta.byteLength > 0);
    });
    base2.free();
  } finally {
    base.free();
    frontDoc.free();
    backDoc.free();
  }
});

test("DocMap WASM 1-char remote text delta into 5,000-text doc does not deep-clone existing texts", async () => {
  const n = 5_000;
  const smallRt = await loadFullRuntime();
  const buildRt = await loadFullRuntime();
  const cleanRt = await loadFullRuntime();
  const smallDoc = smallRt.createDocMap();
  const largeLocal = buildRt.createDocMap();
  const largeClean = cleanRt.createDocMap();
  const peer = buildRt.createDocMap();
  try {
    smallDoc.textInsert(1n, ["t_00000"], 0, "0123456789");
    for (let i = 0; i < n; i++) {
      largeLocal.textInsert(
        1n,
        [`t_${String(i).padStart(5, "0")}`],
        0,
        "0123456789",
      );
    }
    const bulkState = largeLocal.encode();
    largeClean.applyDelta(bulkState);
    assert.equal(largeClean.len(), n);

    const existingDeltas: Uint8Array[] = [];
    const newFrontDeltas: Uint8Array[] = [];
    const multiTextDeltas: Uint8Array[] = [];
    for (let k = 0; k < 5; k++) {
      existingDeltas.push(peer.textInsert(2n, ["t_00000"], 0, String(k)));
      newFrontDeltas.push(
        peer.textInsert(3n, [`a_new_${String(k)}`], 0, String(k)),
      );
      const tmpPeer = buildRt.createDocMap();
      tmpPeer.textInsert(BigInt(4 + k), ["t_00001"], 0, String(k));
      tmpPeer.textInsert(BigInt(4 + k), ["t_00002"], 0, String(k));
      multiTextDeltas.push(tmpPeer.encode());
      tmpPeer.free();
    }

    const measureMedianMs = (
      target: typeof smallDoc,
      deltas: readonly Uint8Array[],
    ): number => {
      const times: number[] = [];
      for (const d of deltas) {
        const t0 = performance.now();
        target.applyDelta(d);
        times.push(performance.now() - t0);
      }
      times.sort((a, b) => a - b);
      return times[Math.floor(times.length / 2)]!;
    };

    const smallMedian = measureMedianMs(smallDoc, existingDeltas);
    const largeLocalMedian = measureMedianMs(largeLocal, existingDeltas);
    const largeCleanMedian = measureMedianMs(largeClean, existingDeltas);
    const largeNewFrontMedian = measureMedianMs(largeClean, newFrontDeltas);
    const largeMultiMedian = measureMedianMs(largeClean, multiTextDeltas);

    // Every 1-char existing-path edit must remain sub-5ms (no full-document clone).
    assert.ok(
      largeCleanMedian < 5 && largeLocalMedian < 5,
      `1-char existing-path edit too slow on ${n}-text doc: clean=${largeCleanMedian.toFixed(3)}ms local=${largeLocalMedian.toFixed(3)}ms small=${smallMedian.toFixed(3)}ms`,
    );
    // Full move-based merge (brand-new front-sorting path & multi-text delta) must also avoid deep-cloning.
    assert.ok(
      largeNewFrontMedian < 15 && largeMultiMedian < 15,
      `move-based merge too slow on ${n}-text doc: newFront=${largeNewFrontMedian.toFixed(3)}ms multi=${largeMultiMedian.toFixed(3)}ms`,
    );

    // Verify exact merged state matches the 1-text baseline.
    assert.equal(largeClean.len(), n + 5);
    assert.equal(smallDoc.textString(["t_00000"]), "012345678943210");
    assert.equal(largeClean.textString(["t_00000"]), smallDoc.textString(["t_00000"]));
    assert.equal(largeLocal.textString(["t_00000"]), smallDoc.textString(["t_00000"]));
    assert.equal(largeClean.textString(["a_new_0"]), "0");
    assert.equal(largeClean.textString(["t_00001"])?.length, 15);
    assert.equal(largeClean.textString(["t_00002"])?.length, 15);
  } finally {
    smallDoc.free();
    largeLocal.free();
    largeClean.free();
    peer.free();
  }
});

function buildDocMapTextBatch(
  prefix: string,
  startIdx: number,
  count: number,
  replica: number,
): Uint8Array {
  const w = new Wire(WireTag.DocMap).u8(0).u8(0).uleb(count);
  for (let i = 0; i < count; i++) {
    const seg = `${prefix}${String(startIdx + i).padStart(5, "0")}`;
    w.uleb(1).uleb(seg.length);
    for (let j = 0; j < seg.length; j++) {
      w.u8(seg.charCodeAt(j));
    }
    w.u8(1).uleb(replica).u8(1).u8(1).u8(1); // ctx: [(replica, 1..=1)]
    w.u8(0).u8(0).u8(0); // deleted, pruned, cleared_ro
    w.u8(1).dot(replica, 1).optDot(null).u8(1).optDot(null).u8(1).uleb(0x78);
  }
  return w.done();
}

test("DocMap WASM 50,000-text join never traps on consecutive single-text, multi-text, or alternating additions", async () => {
  const victimRt = await loadFullRuntime();
  const peerRt = await loadFullRuntime();
  const victim = victimRt.createDocMap();
  const peer = peerRt.createDocMap();
  try {
    // Grow victim to 50,000 peer-added texts via two ordinary <= 1 MiB deltas.
    const batch1 = buildDocMapTextBatch("m", 0, 34_000, 1);
    const batch2 = buildDocMapTextBatch("m", 34_000, 16_000, 1);
    assert.ok(batch1.byteLength < MAX_INPUT_BYTES);
    assert.ok(batch2.byteLength < MAX_INPUT_BYTES);
    victim.applyDelta(batch1);
    victim.applyDelta(batch2);
    assert.equal(victim.len(), 50_000);

    // 1. Apply 20 consecutive small single-text deltas adding new paths (front, middle, back).
    const singlePaths: string[] = [];
    for (let i = 0; i < 20; i++) {
      const tag = i % 3 === 0 ? "a" : i % 3 === 1 ? "m25000_" : "z";
      const seg = `${tag}s${String(i).padStart(2, "0")}`;
      singlePaths.push(seg);
      const d = peer.textInsert(2n, [seg], 0, "S");
      assert.ok(d.byteLength <= 64, `unexpected single-text delta size ${d.byteLength}`);
      victim.applyDelta(d);
    }
    assert.equal(victimRt.isDead, false);

    // 2. Alternate 20 rounds of (1-text new, 2-text new) exercising both the in-place
    //    fast path and the full two-pointer merge at >= 50,000 texts without trapping.
    const altPaths: string[] = [];
    for (let i = 0; i < 20; i++) {
      const s0 = `a_alt1_${String(i).padStart(2, "0")}`;
      altPaths.push(s0);
      const d1 = peer.textInsert(2n, [s0], 0, "A");
      assert.ok(d1.byteLength <= 64, `unexpected 1-text delta size ${d1.byteLength}`);
      victim.applyDelta(d1);

      const tmp = peerRt.createDocMap();
      const s1 = `a_alt2_${String(i).padStart(2, "0")}`;
      const s2 = `z_alt2_${String(i).padStart(2, "0")}`;
      altPaths.push(s1, s2);
      tmp.textInsert(3n, [s1], 0, "P");
      tmp.textInsert(3n, [s2], 0, "Q");
      const d2 = tmp.encode();
      tmp.free();
      assert.ok(d2.byteLength <= 96, `unexpected 2-text delta size ${d2.byteLength}`);
      victim.applyDelta(d2);
    }

    assert.equal(victimRt.isDead, false);
    assert.equal(victim.len(), 50_000 + singlePaths.length + altPaths.length);
    assert.equal(victim.textString(["m00000"]), "x");
    assert.equal(victim.textString(["m49999"]), "x");
    assert.equal(victim.textString([singlePaths[0]!]), "S");
    assert.equal(victim.textString([singlePaths[singlePaths.length - 1]!]), "S");
    assert.equal(victim.textString([altPaths[0]!]), "A");
    assert.equal(victim.textString([altPaths[altPaths.length - 1]!]), "Q");
  } finally {
    if (!victimRt.isDead) {
      victim.free();
    }
    peer.free();
  }
});

test("DeltaLogPartialReplayError exposes exact reached head when single-frame apply exhausts heap", async () => {
  const srcRt = await loadFullRuntime();
  const app = srcRt.createDeltaLogAppender(WireTag.LwwMap, 0n);
  // Build 45 x 400 KiB distinct-replica records (~18 MiB live state) so single-frame
  // apply eventually exhausts the 64 MiB WASM heap budget after partial progress.
  const total = 45;
  for (let i = 0; i < total; i++) {
    const tmp = srcRt.createLwwMap();
    const d = tmp.put(
      BigInt(i + 1),
      `big_${String(i).padStart(2, "0")}`,
      "Q".repeat(400 * 1024),
      BigInt(i + 1),
    );
    tmp.free();
    app.append(d);
  }
  const hugeLog = app.toBytes();

  const dstRt = await loadFullRuntime();
  const dst = dstRt.createLwwMap();
  try {
    let caught: unknown = null;
    try {
      dst.replayDeltaLog(hugeLog, { expectedHead: app.head });
    } catch (err) {
      caught = err;
    }
    assert.ok(
      caught instanceof DeltaLogPartialReplayError,
      `expected DeltaLogPartialReplayError, got ${String(caught)}`,
    );
    assert.ok(caught instanceof DeltaCrdtError);
    assert.equal(caught.code, WasmErrorCode.ResourceLimit);
    assert.ok(caught.appliedRecords > 0 && caught.appliedRecords < total);
    assert.equal(caught.head.seq, BigInt(caught.appliedRecords));
    assert.equal(caught.head.chainHash.byteLength, 32);
    assert.equal(dst.len(), caught.appliedRecords);
    assert.equal(dstRt.isDead, false);
  } finally {
    dst.free();
  }
});
