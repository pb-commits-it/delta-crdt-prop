import assert from "node:assert/strict";
import { readFile, stat } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import {
  DeltaCrdtError,
  DeltaCrdtRuntime,
  DeltaLogAppender,
  MAX_INPUT_BYTES,
  SyncFrameCodec,
  WasmErrorCode,
  WireTag,
  inspectSnapshotHeader,
  syncHandles,
  type SyncFrame,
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
const MAX_RAW_WASM_BYTES = 60 * 1024; // 61,440 bytes (< 60 KiB raw uncompressed)
const MAX_FULL_WASM_BYTES = 96 * 1024; // 98,304 bytes (<= 96 KiB full ceiling)

async function loadRuntime(): Promise<DeltaCrdtRuntime> {
  const bytes = await readFile(WASM_PATH);
  return DeltaCrdtRuntime.instantiate(bytes);
}

async function loadFullRuntime(): Promise<DeltaCrdtRuntime> {
  const bytes = await readFile(WASM_FULL_PATH);
  return DeltaCrdtRuntime.instantiate(bytes);
}

function toHex(bytes: Uint8Array): string {
  return Buffer.from(bytes).toString("hex");
}

function fromHex(hex: string): Uint8Array {
  return new Uint8Array(Buffer.from(hex, "hex"));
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

test("full WASM binary fits within the 96 KiB ceiling and exposes all v0.2 capabilities", async () => {
  const info = await stat(WASM_FULL_PATH);
  assert.ok(
    info.size > 0 && info.size <= MAX_FULL_WASM_BYTES,
    `expected full .wasm <= ${MAX_FULL_WASM_BYTES} bytes, got ${info.size} bytes`,
  );

  const compactRt = await loadRuntime();
  assert.equal(compactRt.capabilities.merkle, true);
  assert.equal(compactRt.capabilities.doc, false);
  assert.equal(compactRt.capabilities.storage, false);

  const fullRt = await loadFullRuntime();
  assert.equal(fullRt.capabilities.merkle, true);
  assert.equal(fullRt.capabilities.syncSlice, true);
  assert.equal(fullRt.capabilities.doc, true);
  assert.equal(fullRt.capabilities.storage, true);
});

test("compact build fails closed with UnsupportedFeature (-11) on disabled opcodes and syncHandles falls back cleanly", async () => {
  const rt = await loadRuntime();
  const a = rt.createAwOrSet();
  const b = rt.createAwOrSet();
  try {
    const isUnsupported = (err: unknown): boolean =>
      err instanceof DeltaCrdtError &&
      err.code === WasmErrorCode.UnsupportedFeature;

    assert.throws(() => rt.createDocMap(), isUnsupported);
    assert.throws(() => rt.createDocStabilityTracker([1n]), isUnsupported);
    assert.throws(() => a.snapshot(1n), isUnsupported);
    assert.throws(() => a.restoreSnapshot(new Uint8Array(64)), isUnsupported);
    assert.throws(() => a.replayDeltaLog(new Uint8Array(64)), isUnsupported);
    assert.throws(
      () => rt.createDeltaLogAppender(WireTag.AwOrSet, 0n),
      isUnsupported,
    );
    if (!rt.capabilities.syncSlice) {
      assert.throws(() => a.digestBuckets(4, [0]), isUnsupported);
      assert.throws(
        () => a.deltaSinceBuckets(4, [0], a.digest(), 4096),
        isUnsupported,
      );
    }
    assert.equal(rt.isDead, false);

    // Compact artifact still supports full Merkle trees and syncHandles fallback.
    a.insert(1n, "one");
    a.insert(2n, "two");
    const treeA = a.merkleDigest(4);
    assert.equal(treeA.depth, 4);
    assert.equal(treeA.nodes.length, 31);
    assert.equal(treeA.leafHashes.length, 16);

    const res = syncHandles(a, b, { depth: 4, maxChunkBytes: 4096 });
    assert.equal(res.inSync, false);
    assert.equal(res.usedBucketSlices, rt.capabilities.syncSlice);
    assert.deepEqual(b.encode(), a.encode());

    const fast = syncHandles(a, b, { depth: 4, maxChunkBytes: 4096 });
    assert.equal(fast.inSync, true);
    assert.equal(fast.frames, 2);
  } finally {
    a.free();
    b.free();
  }
});

test("DocMap nested CRUD, causal overwrite, concurrent kind conflict, and observed-remove subtree", async () => {
  const rt = await loadFullRuntime();
  const d1 = rt.createDocMap();
  const d2 = rt.createDocMap();
  try {
    // Nested LWW, Set, and FugueText fields including special NUL/empty segments
    const delta1 = d1.putLww(1n, ["meta", "title"], "v0.2", 10n);
    const delta2 = d1.setInsert(1n, ["tags"], "rust");
    const delta3 = d1.setInsert(1n, ["tags"], "wasm");
    const delta4 = d1.textInsert(1n, ["body"], 0, "hello");
    const delta5 = d1.putLww(1n, ["edge", "", "a\u0000b"], new Uint8Array([1, 2, 3]), 5n);

    for (const d of [delta1, delta2, delta3, delta4, delta5]) {
      d2.applyDelta(d);
    }
    assert.equal(d2.getLwwText(["meta", "title"]), "v0.2");
    assert.deepEqual(d2.setElements(["tags"]), ["rust", "wasm"]);
    assert.equal(d2.textString(["body"]), "hello");
    assert.deepEqual(d2.getLww(["edge", "", "a\u0000b"]), new Uint8Array([1, 2, 3]));
    assert.deepEqual(d1.encode(), d2.encode());

    // Sequential causal overwrite: writing LWW at ["body"] retires the observed Text
    const overwrite = d1.putLww(1n, ["body"], "scalar-now", 20n);
    d2.applyDelta(overwrite);
    assert.equal(d2.getLwwText(["body"]), "scalar-now");
    assert.equal(d2.textString(["body"]), undefined);

    // Ancestor causal overwrite: writing LWW at ["a"] then ["a", "b"] retires ["a"]
    d2.applyDelta(d1.putLww(1n, ["a"], "parent", 1n));
    d2.applyDelta(d1.putLww(1n, ["a", "b"], "child", 2n));
    assert.equal(d1.getLww(["a"]), undefined);
    assert.equal(d1.getLwwText(["a", "b"]), "child");
    assert.equal(d2.getLww(["a"]), undefined);
    assert.equal(d2.getLwwText(["a", "b"]), "child");

    // Concurrent kind conflict: d1 writes LWW while d2 concurrently inserts Text at ["slot"]
    const cLww = d1.putLww(1n, ["slot"], "from-1", 10n);
    const cTxt = d2.textInsert(2n, ["slot"], 0, "from-2");
    d1.applyDelta(cTxt);
    d2.applyDelta(cLww);
    assert.equal(d1.getLwwText(["slot"]), "from-1");
    assert.equal(d1.textString(["slot"]), "from-2");
    assert.deepEqual(d1.encode(), d2.encode());

    // Observed-remove subtree leaves sibling untouched and hides empty text shells
    const remDelta = d1.removePath(["meta"]);
    d2.applyDelta(remDelta);
    assert.equal(d2.getLww(["meta", "title"]), undefined);
    assert.deepEqual(d2.setElements(["tags"]), ["rust", "wasm"]);
    const keys = d2.liveKeys();
    assert.equal(
      keys.some((p) => p[0] === "meta"),
      false,
    );
    assert.equal(
      keys.some((p) => p.length === 1 && p[0] === "tags"),
      true,
    );
  } finally {
    d1.free();
    d2.free();
  }
});

test("DocMap 2-round GC and junk-path anti-starvation with DocStabilityTracker", async () => {
  const rt = await loadFullRuntime();
  const d1 = rt.createDocMap();
  const d2 = rt.createDocMap();
  const junk = rt.createDocMap();
  const t1 = rt.createDocStabilityTracker([1n, 2n]);
  const t2 = rt.createDocStabilityTracker([1n, 2n]);
  try {
    const ins1 = d1.textInsert(1n, ["notes", "a"], 0, "hello");
    const ins2 = d2.textInsert(2n, ["notes", "b"], 0, "world");
    d2.applyDelta(ins1);
    d1.applyDelta(ins2);

    while (d1.textString(["notes", "a"]) !== undefined) {
      d2.applyDelta(d1.textDelete(["notes", "a"], 0));
    }
    while (d2.textString(["notes", "b"]) !== undefined) {
      d1.applyDelta(d2.textDelete(["notes", "b"], 0));
    }
    assert.equal(d1.tombstoneCount(), 10);
    assert.equal(d2.tombstoneCount(), 10);

    // Absent junk paths from a lying peer are ignored and cannot starve GC.
    junk.textInsert(2n, ["absent-junk-path"], 0, "x");
    const junkRep = junk.stabilityReport(2n);
    assert.equal(t1.observe(2n, junkRep, d1), false);

    // Forged sender identity is rejected.
    const r1 = d1.stabilityReport(1n);
    const r2 = d2.stabilityReport(2n);
    assert.equal(t1.observe(2n, r1, d1), false);

    assert.equal(t1.observe(1n, r1, d1), true);
    assert.equal(t1.observe(2n, r2, d1), true);
    assert.equal(t2.observe(1n, r1, d2), true);
    assert.equal(t2.observe(2n, r2, d2), true);

    const gcDelta = d1.compactTombstones(t1);
    d2.applyDelta(gcDelta);
    assert.equal(d1.tombstoneCount(), 0);
    assert.equal(d1.textNodeCount(), 0);
    assert.equal(d2.tombstoneCount(), 0);
    assert.equal(d2.textNodeCount(), 0);
    assert.deepEqual(d1.liveKeys(), []);
    assert.deepEqual(d1.encode(), d2.encode());
  } finally {
    d1.free();
    d2.free();
    junk.free();
    t1.free();
    t2.free();
  }
});

test("Rust <-> TypeScript canonical v0.2 wire hex interop (DocMap, DocStabilityReport, SyncFrame, Snapshot, DeltaLog)", async () => {
  const rt = await loadFullRuntime();
  const doc = rt.createDocMap();
  const docFromRust = rt.createDocMap();
  const snapTarget = rt.createDocMap();
  const logTarget = rt.createDocMap();
  try {
    // 1. Canonical DocMap vector pinned in Rust host unit tests.
    const expectedDocHex =
      "44435244010a0101010102020a6d65746100016b00000101010107017609746167730000026f6b0101020000010104626f647901010101010000000101010001000141";
    doc.putLww(1n, ["meta", "k"], "v", 7n);
    doc.setInsert(1n, ["tags"], "ok");
    doc.textInsert(1n, ["body"], 0, "A");
    assert.equal(toHex(doc.encode()), expectedDocHex);

    docFromRust.applyDelta(fromHex(expectedDocHex));
    assert.equal(docFromRust.getLwwText(["meta", "k"]), "v");
    assert.deepEqual(docFromRust.setElements(["tags"]), ["ok"]);
    assert.equal(docFromRust.textString(["body"]), "A");

    // 2. Canonical DocStabilityReport vector pinned in Rust host unit tests.
    const expectedReportHex = "44435244010c01010104626f6479010101010100";
    assert.equal(toHex(doc.stabilityReport(1n)), expectedReportHex);

    // 3. Canonical SyncFrame Hello (44 B) & InSync (40 B) vectors pinned in Rust.
    const helloWire = SyncFrameCodec.encode({
      kind: "hello",
      target: WireTag.DocMap,
      depth: 4,
      rootHash: new Uint8Array(32).fill(0x11),
      maxChunkBytes: 512 * 1024,
    });
    assert.equal(helloWire.byteLength, 44);
    assert.equal(
      toHex(helloWire),
      "444352440109010a041111111111111111111111111111111111111111111111111111111111111111808020",
    );

    const insyncWire = SyncFrameCodec.encode({
      kind: "inSync",
      target: WireTag.DocMap,
      rootHash: new Uint8Array(32).fill(0x22),
    });
    assert.equal(insyncWire.byteLength, 40);
    assert.equal(
      toHex(insyncWire),
      "444352440109020a2222222222222222222222222222222222222222222222222222222222222222",
    );

    // 4. Canonical Snapshot + DeltaLog roundtrip anchored to Snapshot digest.
    const snapBytes = doc.snapshot(1n);
    const snapInfo = inspectSnapshotHeader(snapBytes);
    assert.equal(snapInfo.payloadTag, WireTag.DocMap);
    assert.equal(snapInfo.epoch, 1n);
    snapTarget.restoreSnapshot(snapBytes, snapInfo.digest);
    assert.deepEqual(snapTarget.encode(), doc.encode());

    const appender = DeltaLogAppender.fromSnapshot(rt, snapBytes);
    const dNext = doc.textInsert(1n, ["body"], 1, "B");
    appender.append(dNext);
    const logBytes = appender.toBytes();
    logTarget.restoreSnapshot(snapBytes, snapInfo.digest);
    const rep = logTarget.replayDeltaLog(logBytes, {
      expectedHead: appender.head,
    });
    assert.equal(rep.appliedRecords, 1);
    assert.equal(rep.baseEpoch, 1n);
    assert.deepEqual(rep.baseDigest, snapInfo.digest);
    assert.deepEqual(logTarget.encode(), doc.encode());
  } finally {
    doc.free();
    docFromRust.free();
    snapTarget.free();
    logTarget.free();
  }
});

test("SyncFrameCodec roundtrips all 8 frame variants and fails closed on malformed frames", () => {
  const h1 = new Uint8Array(32).fill(0xaa);
  const h2 = new Uint8Array(32).fill(0xbb);
  const cases: SyncFrame[] = [
    {
      kind: "hello",
      target: WireTag.AwOrSet,
      depth: 6,
      rootHash: h1,
      maxChunkBytes: 4096,
    },
    { kind: "inSync", target: WireTag.MvRegister, rootHash: h2 },
    {
      kind: "probe",
      target: WireTag.LwwMap,
      level: 2,
      entries: [
        [0, h1],
        [3, h2],
      ],
    },
    {
      kind: "requestSlice",
      target: WireTag.Fugue,
      depth: 4,
      buckets: [1, 4, 15],
    },
    {
      kind: "digestSlice",
      target: WireTag.DocMap,
      depth: 4,
      rootHash: h1,
      moreBatches: true,
      moreParts: true,
      part: 2n,
      buckets: [7],
      digestBytes: new Uint8Array([1, 2, 3, 4]),
    },
    {
      kind: "deltaChunk",
      target: WireTag.Fugue,
      seq: 3n,
      complete: false,
      deltaBytes: new Uint8Array([9, 8, 7]),
    },
    {
      kind: "ack",
      target: WireTag.DocMap,
      seq: 3n,
      rootHash: h2,
      slice: {
        depth: 4,
        moreBatches: false,
        moreParts: true,
        buckets: [2],
        digestBytes: new Uint8Array([5, 6]),
      },
    },
    { kind: "ack", target: WireTag.AwOrSet, seq: 1n, rootHash: h1, slice: null },
    {
      kind: "pullSlice",
      target: WireTag.DocMap,
      nextPart: 1n,
      rootHash: h1,
    },
  ];
  for (const frame of cases) {
    const wire = SyncFrameCodec.encode(frame);
    const decoded = SyncFrameCodec.decode(wire);
    assert.deepEqual(decoded, frame);
    // Trailing garbage rejected
    const withTrail = new Uint8Array(wire.byteLength + 1);
    withTrail.set(wire, 0);
    assert.throws(
      () => SyncFrameCodec.decode(withTrail),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.WireDecode,
    );
  }
  // Invalid variant byte, non-state target tag, and overlong varint rejected
  const badFrames: Uint8Array[] = [
    new Uint8Array([0x44, 0x43, 0x52, 0x44, 0x01, 0x09, 0x99, 0x02]),
    new Uint8Array([0x44, 0x43, 0x52, 0x44, 0x01, 0x09, 0x02, 0x01, ...h1]),
    new Uint8Array([
      0x44, 0x43, 0x52, 0x44, 0x01, 0x09, 0x01, 0x02, 0x04, ...h1, 0x80, 0x00,
    ]),
  ];
  for (const bad of badFrames) {
    assert.throws(
      () => SyncFrameCodec.decode(bad),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.WireDecode,
    );
  }
});

test("syncHandles runs 4-ary Probe descent, bucket slices, and Ack-slice multi-chunk continuation across all 5 CRDTs", async () => {
  const rt = await loadFullRuntime();
  const s1 = rt.createAwOrSet();
  const s2 = rt.createAwOrSet();
  const r1 = rt.createMvRegister();
  const r2 = rt.createMvRegister();
  const m1 = rt.createLwwMap();
  const m2 = rt.createLwwMap();
  const f1 = rt.createFugueText();
  const f2 = rt.createFugueText();
  const d1 = rt.createDocMap();
  const d2 = rt.createDocMap();
  try {
    for (let i = 1; i <= 40; i++) {
      s1.insert(BigInt(i), `elem-${i}`);
      m1.put(BigInt(i), `k-${i}`, `val-${i}`, BigInt(i));
    }
    r1.write(1n, "reg-a");
    r2.write(2n, "reg-b");
    f1.insertText(1n, 0, "a".repeat(300));
    f1.insertText(2n, 150, "b".repeat(300));
    for (let i = 1; i <= 30; i++) {
      d1.putLww(BigInt(i), ["items", `n${i}`], "v".repeat(200), BigInt(i));
    }
    d1.textInsert(1n, ["story"], 0, "once upon a time ".repeat(30));

    // Exercise 4-ary Probe descent (depth = 6 -> levels [2, 4, 6]) + multi-chunk Ack continuation
    const seenKinds: string[] = [];
    const docRes = syncHandles(d1, d2, {
      depth: 6,
      maxChunkBytes: 4096,
      onFrame: (_dir, bytes) => {
        seenKinds.push(SyncFrameCodec.decode(bytes).kind);
      },
    });
    assert.equal(docRes.usedBucketSlices, true);
    assert.deepEqual(docRes.probeLevels, [2, 4, 6]);
    assert.ok(docRes.deltaChunks >= 2, `expected multi-chunk sync, got ${docRes.deltaChunks}`);
    assert.ok(seenKinds.includes("probe"));
    assert.ok(seenKinds.includes("digestSlice"));
    assert.ok(seenKinds.includes("ack"));
    assert.deepEqual(d2.encode(), d1.encode());

    // Fast path InSync: Hello (44 B) + InSync (40 B) = 84 B
    const fast = syncHandles(d1, d2, { depth: 6, maxChunkBytes: 512 * 1024 });
    assert.equal(fast.inSync, true);
    assert.equal(fast.frames, 2);
    assert.equal(fast.wireBytes, 84);

    // Sync the remaining 4 CRDTs (including bidirectional MvRegister)
    syncHandles(s1, s2, { depth: 4, maxChunkBytes: 2048 });
    assert.deepEqual(s2.encode(), s1.encode());

    syncHandles(r1, r2, { depth: 4, maxChunkBytes: 2048 });
    syncHandles(r2, r1, { depth: 4, maxChunkBytes: 2048 });
    assert.deepEqual(r1.encode(), r2.encode());
    assert.deepEqual(r1.values(), ["reg-a", "reg-b"]);

    const fugueRes = syncHandles(f1, f2, { depth: 4, maxChunkBytes: 4096 });
    assert.ok(fugueRes.deltaChunks >= 2);
    assert.deepEqual(f2.encode(), f1.encode());

    syncHandles(m1, m2, { depth: 4, maxChunkBytes: 2048 });
    assert.deepEqual(m2.encode(), m1.encode());
  } finally {
    s1.free();
    s2.free();
    r1.free();
    r2.free();
    m1.free();
    m2.free();
    f1.free();
    f2.free();
    d1.free();
    d2.free();
  }
});

test("Snapshot header-bound integrity rejects bit flips and out-of-band anchor mismatches", async () => {
  const rt = await loadFullRuntime();
  const src = rt.createDocMap();
  const dst = rt.createDocMap();
  const wrongKind = rt.createAwOrSet();
  try {
    src.putLww(1n, ["cfg", "mode"], "strict", 9n);
    src.textInsert(1n, ["log"], 0, "snapshot-check");
    const snap = src.snapshot(42n);
    const info = inspectSnapshotHeader(snap);
    assert.equal(info.epoch, 42n);

    // Wrong external digest anchor fails closed without mutating dst.
    const badAnchor = info.digest.slice();
    badAnchor[0] = (badAnchor[0]! ^ 0x01) & 0xff;
    assert.throws(
      () => dst.restoreSnapshot(snap, badAnchor),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.WireDecode,
    );
    assert.equal(dst.len(), 0);

    // Wrong CRDT handle kind fails closed.
    assert.throws(
      () => wrongKind.restoreSnapshot(snap),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.WireDecode,
    );

    // Bit flips in header (epoch, payload_tag, digest) and payload fail closed.
    for (const bytePos of [0, 5, 6, 7, 14, 15, 47, snap.byteLength - 1]) {
      const tampered = snap.slice();
      tampered[bytePos] = (tampered[bytePos]! ^ 0x01) & 0xff;
      assert.throws(
        () => dst.restoreSnapshot(tampered),
        (err: unknown) =>
          err instanceof DeltaCrdtError && err.code === WasmErrorCode.WireDecode,
        `expected bit flip at offset ${bytePos} to fail closed`,
      );
    }

    dst.restoreSnapshot(snap, info.digest);
    assert.deepEqual(dst.encode(), src.encode());
  } finally {
    src.free();
    dst.free();
    wrongKind.free();
  }
});

test("O(1) DeltaLogAppender verifies out-of-band anchors, recovers torn tails, and rejects corrupted frame lengths", async () => {
  const rt = await loadFullRuntime();
  const src = rt.createAwOrSet();
  const dst1 = rt.createAwOrSet();
  const dst2 = rt.createAwOrSet();
  const dst3 = rt.createAwOrSet();
  try {
    const appender = rt.createDeltaLogAppender(WireTag.AwOrSet, 0n);
    const f1 = appender.append(src.insert(1n, "first"));
    const head1 = appender.head;
    const f2 = appender.append(src.insert(2n, "second"));
    const head2 = appender.head;
    assert.equal(appender.verifyAgainst(head2), true);
    assert.equal(appender.verifyAgainst(head1), false);

    const fullLog = appender.toBytes();
    assert.equal(fullLog.byteLength, 55 + f1.byteLength + f2.byteLength);

    // Tail truncation at frame boundary succeeds without an anchor, FAILS with expectedHead!
    const truncatedAtBoundary = fullLog.slice(0, 55 + f1.byteLength);
    assert.throws(
      () => dst1.replayDeltaLog(truncatedAtBoundary, { expectedHead: head2 }),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.WireDecode,
    );
    assert.equal(dst1.len(), 0, "anchor mismatch must fail before mutating handle");

    const truncRes = dst1.replayDeltaLog(truncatedAtBoundary);
    assert.equal(truncRes.appliedRecords, 1);
    assert.deepEqual(dst1.elements(), ["first"]);

    // Genuine torn tail mid-frame 2 fails strict mode and recovers frame 1 in tolerant mode.
    const tornLog = fullLog.slice(0, fullLog.byteLength - 5);
    assert.throws(
      () => dst2.replayDeltaLog(tornLog),
      (err: unknown) =>
        err instanceof DeltaCrdtError && err.code === WasmErrorCode.WireDecode,
    );
    const tolRes = dst2.replayDeltaLog(tornLog, { tolerant: true });
    assert.equal(tolRes.appliedRecords, 1);
    assert.equal(tolRes.head.seq, 1n);
    assert.deepEqual(tolRes.head.chainHash, head1.chainHash);
    assert.equal(tolRes.discardedTailBytes, f2.byteLength - 5);
    assert.deepEqual(dst2.elements(), ["first"]);

    // Every single bit flip in frame 1's 4-byte delta_len field MUST fail even in tolerant mode!
    const deltaLenOffset = 55 + 9;
    for (let byteIdx = 0; byteIdx < 4; byteIdx++) {
      for (let bit = 0; bit < 8; bit++) {
        const corrupted = fullLog.slice();
        corrupted[deltaLenOffset + byteIdx] =
          (corrupted[deltaLenOffset + byteIdx]! ^ (1 << bit)) & 0xff;
        assert.throws(
          () => dst3.replayDeltaLog(corrupted, { tolerant: true }),
          (err: unknown) =>
            err instanceof DeltaCrdtError &&
            err.code === WasmErrorCode.WireDecode,
          `length bit flip (${byteIdx}:${bit}) must fail closed in tolerant mode`,
        );
      }
    }
    assert.equal(dst3.len(), 0);
  } finally {
    src.free();
    dst1.free();
    dst2.free();
    dst3.free();
  }
});

test("DeltaLog larger than 1 MiB replays cleanly in bounded segments (strict and tolerant torn tail)", async () => {
  const rt = await loadFullRuntime();
  const src = rt.createDocMap();
  const dst = rt.createDocMap();
  const dstTolerant = rt.createDocMap();
  try {
    const appender = rt.createDeltaLogAppender(WireTag.DocMap, 0n);
    const chunkPayload = new Uint8Array(200 * 1024).fill(0x5a);
    let expectedCount = 0;
    while (appender.byteLength <= MAX_INPUT_BYTES + 128 * 1024) {
      expectedCount++;
      const d = src.putLww(
        1n,
        ["blobs", `b${expectedCount}`],
        chunkPayload,
        BigInt(expectedCount),
      );
      appender.append(d);
    }
    const bigLog = appender.toBytes();
    assert.ok(
      bigLog.byteLength > MAX_INPUT_BYTES,
      `expected log > 1 MiB, got ${bigLog.byteLength} B`,
    );

    const rep = dst.replayDeltaLog(bigLog, { expectedHead: appender.head });
    assert.equal(rep.appliedRecords, expectedCount);
    assert.equal(rep.discardedTailBytes, 0);
    assert.equal(rep.head.seq, BigInt(expectedCount));
    assert.deepEqual(rep.head.chainHash, appender.head.chainHash);
    assert.deepEqual(dst.encode(), src.encode());

    // Add one more record and tear its final 19 bytes -> tolerant multi-segment replay recovers prefix.
    const headBefore = appender.head;
    const extraFrame = appender.append(
      src.putLww(1n, ["blobs", "tail"], "tail-val", 999n),
    );
    const bigTorn = appender.toBytes().slice(0, appender.byteLength - 19);
    const tol = dstTolerant.replayDeltaLog(bigTorn, {
      tolerant: true,
      expectedHead: headBefore,
    });
    assert.equal(tol.appliedRecords, expectedCount);
    assert.equal(tol.discardedTailBytes, extraFrame.byteLength - 19);
    assert.deepEqual(dstTolerant.encode(), dst.encode());
  } finally {
    src.free();
    dst.free();
    dstTolerant.free();
  }
});

test("syncHandles negotiates asymmetric maxChunkBytes in both directions with every frame bounded", async () => {
  const rt = await loadFullRuntime();
  const a = rt.createAwOrSet();
  const b = rt.createAwOrSet();
  try {
    for (let i = 1; i <= 120; i++) {
      const val = `item-${i}-${"v".repeat(32)}`;
      a.insert(BigInt(i), val);
      if (i <= 80) {
        b.insert(BigInt(i), val);
      }
    }
    for (let i = 200; i <= 230; i++) {
      b.insert(BigInt(i), `peer-b-${i}-${"w".repeat(32)}`);
    }

    // Direction 1: 512 KiB initiator -> 1 KiB responder
    const sizes1: number[] = [];
    const probeChunkFields1: Array<number | undefined> = [];
    const r1 = syncHandles(a, b, {
      depth: 6,
      maxChunkBytes: 512 * 1024,
      targetMaxChunkBytes: 1024,
      onFrame(_dir, bytes) {
        sizes1.push(bytes.byteLength);
        const f = SyncFrameCodec.decode(bytes);
        if (f.kind === "probe") {
          probeChunkFields1.push(f.maxChunkBytes);
        }
      },
    });
    assert.equal(r1.agreedMaxChunkBytes, 1024);
    assert.ok(sizes1.length > 2);
    assert.ok(sizes1.every((n) => n <= 1024));
    assert.equal(probeChunkFields1[0], 1024);
    for (let i = 1; i < probeChunkFields1.length; i++) {
      assert.equal(probeChunkFields1[i], undefined);
    }

    // Direction 2: 1 KiB initiator -> 512 KiB responder
    const sizes2: number[] = [];
    const r2 = syncHandles(b, a, {
      depth: 6,
      maxChunkBytes: 1024,
      targetMaxChunkBytes: 512 * 1024,
      onFrame(_dir, bytes) {
        sizes2.push(bytes.byteLength);
      },
    });
    assert.equal(r2.agreedMaxChunkBytes, 1024);
    assert.ok(sizes2.every((n) => n <= 1024));
    assert.deepEqual(a.encode(), b.encode());
  } finally {
    a.free();
    b.free();
  }
});
