import assert from "node:assert/strict";
import { readFile, stat } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import {
  DeltaCrdtError,
  DeltaCrdtRuntime,
  WasmErrorCode,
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
const MAX_RAW_WASM_BYTES = 60 * 1024; // 61,440 bytes (< 60 KiB raw uncompressed)

async function loadRuntime(): Promise<DeltaCrdtRuntime> {
  const bytes = await readFile(WASM_PATH);
  return DeltaCrdtRuntime.instantiate(bytes);
}

test("raw uncompressed WASM binary fits strictly under 60 KiB", async () => {
  const info = await stat(WASM_PATH);
  assert.ok(
    info.size > 0 && info.size < MAX_RAW_WASM_BYTES,
    `expected raw .wasm < ${MAX_RAW_WASM_BYTES} bytes, got ${info.size} bytes`,
  );
});

test("AW-ORSet add-wins, delta_since deletion soundness, and wire roundtrip", async () => {
  const rt = await loadRuntime();
  const a = rt.createAwOrSet();
  const b = rt.createAwOrSet();
  try {
    const d1 = a.insert(1n, "alpha");
    b.applyDelta(d1);
    assert.equal(b.contains("alpha"), true);

    // Concurrent remove + insert -> Add wins
    const dRem = a.remove("alpha");
    const dReadd = b.insert(2n, "alpha");
    a.applyDelta(dReadd);
    b.applyDelta(dRem);
    assert.deepEqual(a.elements(), ["alpha"]);
    assert.deepEqual(b.elements(), ["alpha"]);
    assert.deepEqual(a.encode(), b.encode());

    // Delete on A -> sync to B strictly via digest + delta_since
    a.remove("alpha");
    const delta = a.deltaSince(b.digest());
    b.applyDelta(delta);
    assert.deepEqual(b.elements(), []);
    assert.equal(b.tombstoneCount(), 0);
    assert.deepEqual(a.encode(), b.encode());
  } finally {
    a.free();
    b.free();
  }
});

test("MV-Register concurrent siblings, causal overwrite, and clear", async () => {
  const rt = await loadRuntime();
  const r1 = rt.createMvRegister();
  const r2 = rt.createMvRegister();
  try {
    const d1 = r1.write(1n, "left");
    const d2 = r2.write(2n, "right");
    r1.applyDelta(d2);
    r2.applyDelta(d1);
    assert.deepEqual(r1.values(), ["left", "right"]);
    assert.deepEqual(r2.values(), ["left", "right"]);

    r1.write(1n, "merged");
    const syncDelta = r1.deltaSince(r2.digest());
    r2.applyDelta(syncDelta);
    assert.deepEqual(r2.values(), ["merged"]);

    const dClear = r1.clear();
    r2.applyDelta(dClear);
    assert.deepEqual(r2.values(), []);
    assert.equal(r2.len(), 0);
  } finally {
    r1.free();
    r2.free();
  }
});

test("LWW-Map concurrent timestamp tie-break, Observed-Remove associativity, and entries", async () => {
  const rt = await loadRuntime();
  const m1 = rt.createLwwMap();
  const m2 = rt.createLwwMap();
  const m3 = rt.createLwwMap();
  const left = rt.createLwwMap();
  const right = rt.createLwwMap();
  try {
    const d1 = m1.put(1n, "theme", "light", 100n);
    const d2 = m2.put(2n, "theme", "dark", 200n);
    // Replica 3 observes d2 only and removes "theme" concurrently with d1
    m3.applyDelta(d2);
    const d3Del = m3.remove("theme");

    // (d1 ⊔ d2) ⊔ d3Del === d1 ⊔ (d2 ⊔ d3Del) -> "light" survives!
    left.applyDelta(d1);
    left.applyDelta(d2);
    left.applyDelta(d3Del);
    right.applyDelta(d2);
    right.applyDelta(d3Del);
    right.applyDelta(d1);
    assert.deepEqual(left.encode(), right.encode());
    assert.equal(left.get("theme"), "light");

    m1.applyDelta(d2);
    m2.applyDelta(d1);
    assert.equal(m1.get("theme"), "dark");
    assert.equal(m2.get("theme"), "dark");
    assert.deepEqual(m1.entries(), [["theme", "dark"]]);

    const dDel = m1.remove("theme");
    m2.applyDelta(dDel);
    assert.equal(m2.get("theme"), undefined);
    assert.equal(m2.len(), 0);
    assert.equal(m2.tombstoneCount(), 0);
  } finally {
    m1.free();
    m2.free();
    m3.free();
    left.free();
    right.free();
  }
});

test("FugueText backward typing zero-interleaving, delete-before-insert, and 2-round GC", async () => {
  const rt = await loadRuntime();
  const f1 = rt.createFugueText();
  const f2 = rt.createFugueText();
  const f3 = rt.createFugueText();
  const t1 = rt.createStabilityTracker([1n, 2n]);
  const t2 = rt.createStabilityTracker([1n, 2n]);
  try {
    const d1 = f1.insertText(1n, 0, "hello");
    // Type "world" backwards at index 0 on peer 2 (classic RGA failure case)
    const deltas2: Uint8Array[] = [];
    for (const ch of [..."world"].reverse()) {
      deltas2.push(f2.insertChar(2n, 0, ch));
    }
    assert.equal(f2.toText(), "world");

    f2.applyDelta(d1);
    for (const d of deltas2) {
      f1.applyDelta(d);
    }
    assert.deepEqual(f1.encode(), f2.encode());
    const merged = f1.toText();
    assert.ok(
      merged === "helloworld" || merged === "worldhello",
      `unexpected interleaved text: ${merged}`,
    );

    // Out-of-order delete-before-insert on peer 3 still converges via deltaSince
    const delFirst = f1.deleteAt(0);
    f3.applyDelta(delFirst);
    assert.equal(f3.toText(), "");
    const catchup = f1.deltaSince(f3.digest());
    f3.applyDelta(catchup);
    assert.deepEqual(f3.encode(), f1.encode());
    f2.applyDelta(delFirst);

    // Delete remaining characters -> 2-round stability gossip -> GC reclaims 100%
    while (f1.len() > 0) {
      const del = f1.deleteAt(0);
      f2.applyDelta(del);
    }
    assert.equal(f1.toText(), "");
    assert.equal(f2.toText(), "");
    assert.equal(f1.tombstoneCount(), 10);

    const rep1 = f1.stabilityReport(1n);
    const rep2 = f2.stabilityReport(2n);
    t1.observe(1n, rep1);
    t1.observe(2n, rep2);
    t2.observe(1n, rep1);
    t2.observe(2n, rep2);

    const gcDelta = f1.compactTombstones(t1);
    f2.applyDelta(gcDelta);
    assert.equal(f1.tombstoneCount(), 0);
    assert.equal(f1.nodeCount(), 0);
    assert.equal(f2.tombstoneCount(), 0);
    assert.equal(f2.nodeCount(), 0);
    assert.deepEqual(f1.encode(), f2.encode());
  } finally {
    f1.free();
    f2.free();
    f3.free();
    t1.free();
    t2.free();
  }
});

test("Rust <-> TypeScript/WASM canonical binary wire interop across all 4 CRDTs", async () => {
  const rt = await loadRuntime();
  const s = rt.createAwOrSet();
  const r = rt.createMvRegister();
  const m = rt.createLwwMap();
  const f = rt.createFugueText();
  try {
    // 1. Canonical DCRD v1 AwOrSet: ctx=[(1,(1,1))], entries=[("rust", [(1,1)])]
    const awVector = new Uint8Array([
      0x44, 0x43, 0x52, 0x44, 0x01, 0x02,
      0x01, 0x01, 0x01, 0x01, 0x01,
      0x01, 0x04, 0x72, 0x75, 0x73, 0x74, 0x01, 0x01, 0x01,
    ]);
    s.applyDelta(awVector);
    assert.deepEqual(s.elements(), ["rust"]);
    assert.deepEqual(s.encode(), awVector);

    // 2. Canonical DCRD v1 MvRegister: ctx=[(2,(1,1))], entries=[((2,1), "ok")]
    const mvVector = new Uint8Array([
      0x44, 0x43, 0x52, 0x44, 0x01, 0x03,
      0x01, 0x02, 0x01, 0x01, 0x01,
      0x01, 0x02, 0x01, 0x02, 0x6f, 0x6b,
    ]);
    r.applyDelta(mvVector);
    assert.deepEqual(r.values(), ["ok"]);
    assert.deepEqual(r.encode(), mvVector);

    // 3. Canonical DCRD v1 LwwMap: ctx=[(3,(1,1))], entries=[("k", [((3,1), ts=7, "v")])]
    const lwwVector = new Uint8Array([
      0x44, 0x43, 0x52, 0x44, 0x01, 0x04,
      0x01, 0x03, 0x01, 0x01, 0x01,
      0x01, 0x01, 0x6b, 0x01, 0x03, 0x01, 0x07, 0x01, 0x76,
    ]);
    m.applyDelta(lwwVector);
    assert.equal(m.get("k"), "v");
    assert.deepEqual(m.encode(), lwwVector);

    // 4. Canonical DCRD v1 Fugue: ctx=[(1,(1,1))], del=[], pruned=[], cleared=[], nodes=[((1,1), None, Right, None, Some('A'))]
    const fugueVector = new Uint8Array([
      0x44, 0x43, 0x52, 0x44, 0x01, 0x05,
      0x01, 0x01, 0x01, 0x01, 0x01,
      0x00, 0x00, 0x00,
      0x01, 0x01, 0x01, 0x00, 0x01, 0x00, 0x01, 0x41,
    ]);
    f.applyDelta(fugueVector);
    assert.equal(f.toText(), "A");
    assert.deepEqual(f.encode(), fugueVector);
  } finally {
    s.free();
    r.free();
    m.free();
    f.free();
  }
});

test("adversarial wire inputs, post-join cycles, handle UAF, and BigInt bounds fail closed", async () => {
  const rt = await loadRuntime();
  const s = rt.createAwOrSet();
  const f = rt.createFugueText();
  try {
    const malformed: Uint8Array[] = [
      new Uint8Array([]),
      new Uint8Array([0x00, 0x01, 0x02, 0x03, 0x01, 0x02]),
      new Uint8Array([0x44, 0x43, 0x52, 0x44, 0x01, 0x05, 0x00]),
      new Uint8Array([0x44, 0x43, 0x52, 0x44, 0x01, 0x02, 0x80, 0x00]),
      new Uint8Array([0x44, 0x43, 0x52, 0x44, 0x01, 0x02, 0xff, 0xff, 0xff, 0x7f]),
      // Invalid UTF-8 in AwOrSet element: 0xFF byte
      new Uint8Array([
        0x44, 0x43, 0x52, 0x44, 0x01, 0x02,
        0x01, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x01, 0xff, 0x01, 0x01, 0x01,
      ]),
    ];
    for (const payload of malformed) {
      assert.throws(
        () => s.applyDelta(payload),
        (err: unknown) =>
          err instanceof DeltaCrdtError && err.code === WasmErrorCode.WireDecode,
      );
    }

    // Two individually valid Fugue deltas whose join forms a mutual right_origin cycle
    // must be excluded cleanly by Kahn combined-DAG without trapping!
    f.insertChar(3n, 0, "Z");
    const cyc1 = new Uint8Array([
      0x44, 0x43, 0x52, 0x44, 0x01, 0x05,
      0x01, 0x01, 0x01, 0x01, 0x01,
      0x00, 0x00, 0x00,
      0x01, 0x01, 0x01, 0x00, 0x01, 0x01, 0x02, 0x01, 0x01, 0x41,
    ]);
    const cyc2 = new Uint8Array([
      0x44, 0x43, 0x52, 0x44, 0x01, 0x05,
      0x01, 0x02, 0x01, 0x01, 0x01,
      0x00, 0x00, 0x00,
      0x01, 0x02, 0x01, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x42,
    ]);
    f.applyDelta(cyc1);
    f.applyDelta(cyc2);
    assert.equal(f.toText(), "Z");

    // Out-of-bounds Fugue index
    assert.throws(
      () => f.deleteAt(5),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.IndexOutOfBounds,
    );

    // BigInt u64 range validation
    assert.throws(() => s.insert(-1n, "bad"), RangeError);
    assert.throws(() => s.insert(1n << 64n, "bad"), RangeError);

    // Use-after-free detection via generational handles
    s.free();
    assert.throws(
      () => s.elements(),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.InvalidHandle,
    );
  } finally {
    f.free();
  }
});
