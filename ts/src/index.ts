const MAX_U64 = 0xffff_ffff_ffff_ffffn;
const MAX_U32 = 0xffff_ffff;
const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder("utf-8", { fatal: true });

const OP = {
  Create: 1,
  Free: 2,
  Encode: 3,
  ApplyDelta: 4,
  Digest: 5,
  DeltaSince: 6,
  Len: 7,
  TombstoneCount: 8,
  AwOrSetInsert: 10,
  AwOrSetRemove: 11,
  AwOrSetContains: 12,
  AwOrSetElements: 13,
  MvRegWrite: 20,
  MvRegClear: 21,
  MvRegValues: 22,
  LwwMapPut: 30,
  LwwMapRemove: 31,
  LwwMapGet: 32,
  LwwMapEntries: 33,
  FugueInsertChar: 40,
  FugueDelete: 41,
  FugueToText: 42,
  FugueNodeCount: 43,
  FugueStabilityReport: 44,
  FugueCompactTombstones: 45,
  FugueInsertText: 46,
  StabilityCreate: 50,
  StabilityObserve: 51,
} as const;

export const WasmErrorCode = {
  InvalidHandle: -1,
  HandleLimit: -2,
  /** A previous call trapped; the instance is dead and must be re-created. */
  InstancePoisoned: -3,
  InvalidInput: -4,
  WireDecode: -5,
  WireEncode: -6,
  SequenceOverflow: -7,
  IndexOutOfBounds: -8,
  AllocFailed: -9,
  /** Input above the 1 MiB cap, or not enough heap headroom to process it. */
  ResourceLimit: -10,
} as const;

/** Largest delta or value (bytes) the WASM runtime accepts in a single call. */
export const MAX_INPUT_BYTES = 1024 * 1024;

/** Largest digest or stability report (bytes) the WASM runtime accepts. */
export const MAX_DIGEST_BYTES = 8 * 1024 * 1024;

export type WasmErrorCodeValue =
  (typeof WasmErrorCode)[keyof typeof WasmErrorCode];

export class DeltaCrdtError extends Error {
  readonly code: number;

  constructor(code: number, operation: string) {
    super(`delta-crdt WASM error (${code}) during ${operation}`);
    this.name = "DeltaCrdtError";
    this.code = code;
  }
}

/**
 * Thrown once the WASM instance has trapped (for example on an allocation
 * failure). A trap is fatal for the instance: its linear memory may hold a
 * half-applied update, so every later call on this runtime throws this error.
 * Create a fresh runtime with `DeltaCrdtRuntime.instantiate` and resync state.
 */
export class DeltaCrdtInstanceDeadError extends Error {
  readonly cause: unknown;

  constructor(operation: string, cause: unknown) {
    super(
      `delta-crdt WASM instance is dead (trapped during ${operation}); re-instantiate the runtime`,
    );
    this.name = "DeltaCrdtInstanceDeadError";
    this.cause = cause;
  }
}

const LONE_SURROGATE =
  /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;

/**
 * Encodes `value` as UTF-8, rejecting lone UTF-16 surrogates. `TextEncoder`
 * would silently map them to U+FFFD, making distinct keys such as `"\uD800"`
 * and `"\uFFFD"` collide.
 */
function encodeUtf8Strict(value: string, name: string): Uint8Array {
  if (typeof value !== "string" || LONE_SURROGATE.test(value)) {
    throw new RangeError(`${name} must be a well-formed UTF-16 string`);
  }
  return TEXT_ENCODER.encode(value);
}

interface RawWasmExports {
  readonly memory: WebAssembly.Memory;
  wasm_input_prepare(len: number): number;
  wasm_result_ptr(): number;
  wasm_result_len(): number;
  wasm_last_error(): number;
  crdt_call(
    op: number,
    handle: number,
    a: number,
    b: number,
    x: bigint,
    y: bigint,
  ): number;
}

function assertU64(value: bigint, name: string): bigint {
  if (typeof value !== "bigint" || value < 0n || value > MAX_U64) {
    throw new RangeError(`${name} must be a bigint in [0, 2^64 - 1]`);
  }
  return value;
}

function assertU32(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 0 || value > MAX_U32) {
    throw new RangeError(`${name} must be an integer in [0, 2^32 - 1]`);
  }
  return value;
}

function decodeStringList(bytes: Uint8Array): string[] {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.byteLength < 4) {
    throw new DeltaCrdtError(WasmErrorCode.WireDecode, "decodeStringList");
  }
  const count = view.getUint32(0, true);
  const out: string[] = [];
  let offset = 4;
  for (let i = 0; i < count; i++) {
    if (offset + 4 > bytes.byteLength) {
      throw new DeltaCrdtError(WasmErrorCode.WireDecode, "decodeStringList");
    }
    const len = view.getUint32(offset, true);
    offset += 4;
    if (offset + len > bytes.byteLength) {
      throw new DeltaCrdtError(WasmErrorCode.WireDecode, "decodeStringList");
    }
    out.push(TEXT_DECODER.decode(bytes.subarray(offset, offset + len)));
    offset += len;
  }
  return out;
}

function decodePairList(bytes: Uint8Array): Array<[string, string]> {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.byteLength < 4) {
    throw new DeltaCrdtError(WasmErrorCode.WireDecode, "decodePairList");
  }
  const count = view.getUint32(0, true);
  const out: Array<[string, string]> = [];
  let offset = 4;
  for (let i = 0; i < count; i++) {
    if (offset + 4 > bytes.byteLength) {
      throw new DeltaCrdtError(WasmErrorCode.WireDecode, "decodePairList");
    }
    const klen = view.getUint32(offset, true);
    offset += 4;
    if (offset + klen + 4 > bytes.byteLength) {
      throw new DeltaCrdtError(WasmErrorCode.WireDecode, "decodePairList");
    }
    const key = TEXT_DECODER.decode(bytes.subarray(offset, offset + klen));
    offset += klen;
    const vlen = view.getUint32(offset, true);
    offset += 4;
    if (offset + vlen > bytes.byteLength) {
      throw new DeltaCrdtError(WasmErrorCode.WireDecode, "decodePairList");
    }
    const val = TEXT_DECODER.decode(bytes.subarray(offset, offset + vlen));
    offset += vlen;
    out.push([key, val]);
  }
  return out;
}

export class DeltaCrdtRuntime {
  readonly #wasm: RawWasmExports;
  #dead = false;

  private constructor(wasm: RawWasmExports) {
    this.#wasm = wasm;
  }

  /** `true` once the instance has trapped; every later call throws. */
  get isDead(): boolean {
    return this.#dead;
  }

  /** Runs one raw export call, converting traps into a dead instance. */
  #guard<R>(operation: string, f: () => R): R {
    if (this.#dead) {
      throw new DeltaCrdtInstanceDeadError(operation, undefined);
    }
    try {
      return f();
    } catch (err) {
      // A trap (RuntimeError) or a wasm stack overflow / out-of-range memory
      // view (RangeError) leaves the instance in an unknown state.
      if (err instanceof WebAssembly.RuntimeError || err instanceof RangeError) {
        this.#dead = true;
        throw new DeltaCrdtInstanceDeadError(operation, err);
      }
      throw err;
    }
  }

  #fail(code: number, operation: string): never {
    if (code === WasmErrorCode.InstancePoisoned) {
      this.#dead = true;
      throw new DeltaCrdtInstanceDeadError(operation, undefined);
    }
    throw new DeltaCrdtError(code, operation);
  }

  static async instantiate(
    wasmBytes: BufferSource,
  ): Promise<DeltaCrdtRuntime> {
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    return new DeltaCrdtRuntime(instance.exports as unknown as RawWasmExports);
  }

  createAwOrSet(): AwOrSetHandle {
    const h = this.call(OP.Create, 0, 1, 0, 0n, 0n, "createAwOrSet");
    return new AwOrSetHandle(this, h >>> 0);
  }

  createMvRegister(): MvRegisterHandle {
    const h = this.call(OP.Create, 0, 2, 0, 0n, 0n, "createMvRegister");
    return new MvRegisterHandle(this, h >>> 0);
  }

  createLwwMap(): LwwMapHandle {
    const h = this.call(OP.Create, 0, 3, 0, 0n, 0n, "createLwwMap");
    return new LwwMapHandle(this, h >>> 0);
  }

  createFugueText(): FugueTextHandle {
    const h = this.call(OP.Create, 0, 4, 0, 0n, 0n, "createFugueText");
    return new FugueTextHandle(this, h >>> 0);
  }

  createStabilityTracker(peers: readonly bigint[]): StabilityTrackerHandle {
    if (peers.length === 0) {
      throw new RangeError("peers must be non-empty");
    }
    const buf = new Uint8Array(peers.length * 8);
    const view = new DataView(buf.buffer);
    for (let i = 0; i < peers.length; i++) {
      const peer = peers[i];
      if (peer === undefined) {
        throw new RangeError("peer entry undefined");
      }
      view.setBigUint64(i * 8, assertU64(peer, "peer"), true);
    }
    this.stageInput(buf);
    const h = this.call(
      OP.StabilityCreate,
      0,
      peers.length,
      0,
      0n,
      0n,
      "createStabilityTracker",
    );
    return new StabilityTrackerHandle(this, h >>> 0);
  }

  /** @internal */
  call(
    op: number,
    handle: number,
    a: number,
    b: number,
    x: bigint,
    y: bigint,
    name: string,
  ): number {
    const rc = this.#guard(name, () =>
      this.#wasm.crdt_call(op, handle, a, b, x, y),
    );
    if (rc < 0) {
      this.#fail(rc, name);
    }
    return rc;
  }

  /** @internal */
  stageInput(bytes: Uint8Array, limit: number = MAX_INPUT_BYTES): number {
    if (bytes.byteLength > limit) {
      throw new DeltaCrdtError(WasmErrorCode.ResourceLimit, "stageInput");
    }
    return this.#guard("stageInput", () => {
      const ptr = this.#wasm.wasm_input_prepare(bytes.byteLength) >>> 0;
      if (bytes.byteLength > 0) {
        if (ptr === 0) {
          this.#fail(this.#wasm.wasm_last_error(), "wasm_input_prepare");
        }
        new Uint8Array(this.#wasm.memory.buffer, ptr, bytes.byteLength).set(
          bytes,
        );
      }
      return bytes.byteLength;
    });
  }

  /** @internal */
  copyResult(): Uint8Array {
    return this.#guard("copyResult", () => {
      const len = this.#wasm.wasm_result_len() >>> 0;
      if (len === 0) {
        return new Uint8Array(0);
      }
      const ptr = this.#wasm.wasm_result_ptr() >>> 0;
      return new Uint8Array(this.#wasm.memory.buffer, ptr, len).slice();
    });
  }
}

abstract class BaseCrdtHandle {
  protected readonly rt: DeltaCrdtRuntime;
  protected readonly handle: number;

  constructor(rt: DeltaCrdtRuntime, handle: number) {
    this.rt = rt;
    this.handle = handle;
  }

  free(): void {
    this.rt.call(OP.Free, this.handle, 0, 0, 0n, 0n, "free");
  }

  encode(): Uint8Array {
    this.rt.call(OP.Encode, this.handle, 0, 0, 0n, 0n, "encode");
    return this.rt.copyResult();
  }

  applyDelta(wireBytes: Uint8Array): void {
    const len = this.rt.stageInput(wireBytes);
    this.rt.call(OP.ApplyDelta, this.handle, len, 0, 0n, 0n, "applyDelta");
  }

  digest(): Uint8Array {
    this.rt.call(OP.Digest, this.handle, 0, 0, 0n, 0n, "digest");
    return this.rt.copyResult();
  }

  deltaSince(peerDigest: Uint8Array): Uint8Array {
    const len = this.rt.stageInput(peerDigest, MAX_DIGEST_BYTES);
    this.rt.call(OP.DeltaSince, this.handle, len, 0, 0n, 0n, "deltaSince");
    return this.rt.copyResult();
  }

  /**
   * Bounded anti-entropy: a delta of at most about `maxBytes` (clamped to
   * 960 KiB so it always fits a peer's 1 MiB input cap) holding nodes (text)
   * or values (sets / maps) the peer lacks; at least one item is always
   * included. Apply it on the peer, then call again with the peer's new
   * digest until `complete` is `true`. Use this for states whose full delta
   * would exceed the input cap, or when the heap budget refuses an unbounded
   * `deltaSince`.
   */
  deltaSinceChunk(
    peerDigest: Uint8Array,
    maxBytes: number = 512 * 1024,
  ): { delta: Uint8Array; complete: boolean } {
    const max = assertU32(maxBytes, "maxBytes");
    if (max === 0) {
      throw new RangeError("maxBytes must be at least 1");
    }
    const len = this.rt.stageInput(peerDigest, MAX_DIGEST_BYTES);
    const rc = this.rt.call(
      OP.DeltaSince,
      this.handle,
      len,
      max,
      0n,
      0n,
      "deltaSinceChunk",
    );
    return { delta: this.rt.copyResult(), complete: rc === 0 };
  }

  len(): number {
    return this.rt.call(OP.Len, this.handle, 0, 0, 0n, 0n, "len");
  }

  tombstoneCount(): number {
    return this.rt.call(
      OP.TombstoneCount,
      this.handle,
      0,
      0,
      0n,
      0n,
      "tombstoneCount",
    );
  }
}

/**
 * Local edits return their delta directly. If an edit retires very many
 * concurrent dots, that delta can exceed {@link MAX_INPUT_BYTES}; peers will
 * refuse it, so ship such a change with `deltaSinceChunk` instead.
 */
export class AwOrSetHandle extends BaseCrdtHandle {
  insert(replica: bigint, element: string): Uint8Array {
    const rep = assertU64(replica, "replica");
    const len = this.rt.stageInput(encodeUtf8Strict(element, "element"));
    this.rt.call(OP.AwOrSetInsert, this.handle, len, 0, rep, 0n, "insert");
    return this.rt.copyResult();
  }

  remove(element: string): Uint8Array {
    const len = this.rt.stageInput(encodeUtf8Strict(element, "element"));
    this.rt.call(OP.AwOrSetRemove, this.handle, len, 0, 0n, 0n, "remove");
    return this.rt.copyResult();
  }

  contains(element: string): boolean {
    const len = this.rt.stageInput(encodeUtf8Strict(element, "element"));
    return (
      this.rt.call(
        OP.AwOrSetContains,
        this.handle,
        len,
        0,
        0n,
        0n,
        "contains",
      ) === 1
    );
  }

  elements(): string[] {
    this.rt.call(OP.AwOrSetElements, this.handle, 0, 0, 0n, 0n, "elements");
    return decodeStringList(this.rt.copyResult());
  }
}

export class MvRegisterHandle extends BaseCrdtHandle {
  write(replica: bigint, value: string): Uint8Array {
    const rep = assertU64(replica, "replica");
    const len = this.rt.stageInput(encodeUtf8Strict(value, "value"));
    this.rt.call(OP.MvRegWrite, this.handle, len, 0, rep, 0n, "write");
    return this.rt.copyResult();
  }

  clear(): Uint8Array {
    this.rt.call(OP.MvRegClear, this.handle, 0, 0, 0n, 0n, "clear");
    return this.rt.copyResult();
  }

  values(): string[] {
    this.rt.call(OP.MvRegValues, this.handle, 0, 0, 0n, 0n, "values");
    return decodeStringList(this.rt.copyResult());
  }
}

export class LwwMapHandle extends BaseCrdtHandle {
  put(
    replica: bigint,
    key: string,
    value: string,
    timestamp: bigint,
  ): Uint8Array {
    const rep = assertU64(replica, "replica");
    const ts = assertU64(timestamp, "timestamp");
    const kb = encodeUtf8Strict(key, "key");
    const vb = encodeUtf8Strict(value, "value");
    const combined = new Uint8Array(kb.byteLength + vb.byteLength);
    combined.set(kb, 0);
    combined.set(vb, kb.byteLength);
    this.rt.stageInput(combined);
    this.rt.call(
      OP.LwwMapPut,
      this.handle,
      kb.byteLength,
      vb.byteLength,
      rep,
      ts,
      "put",
    );
    return this.rt.copyResult();
  }

  remove(key: string): Uint8Array {
    const len = this.rt.stageInput(encodeUtf8Strict(key, "key"));
    this.rt.call(OP.LwwMapRemove, this.handle, len, 0, 0n, 0n, "remove");
    return this.rt.copyResult();
  }

  get(key: string): string | undefined {
    const len = this.rt.stageInput(encodeUtf8Strict(key, "key"));
    const rc = this.rt.call(OP.LwwMapGet, this.handle, len, 0, 0n, 0n, "get");
    if (rc === 0) {
      return undefined;
    }
    return TEXT_DECODER.decode(this.rt.copyResult());
  }

  entries(): Array<[string, string]> {
    this.rt.call(OP.LwwMapEntries, this.handle, 0, 0, 0n, 0n, "entries");
    return decodePairList(this.rt.copyResult());
  }
}

export class StabilityTrackerHandle {
  readonly #rt: DeltaCrdtRuntime;
  readonly #handle: number;

  constructor(rt: DeltaCrdtRuntime, handle: number) {
    this.#rt = rt;
    this.#handle = handle;
  }

  /** @internal */
  get rawHandle(): number {
    return this.#handle;
  }

  /**
   * Records a stability report received from `sender`. `sender` must be the
   * replica ID your transport has authenticated for the connection the report
   * arrived on; a report whose embedded replica ID differs is rejected
   * (returns `false`), so one peer cannot speak for another.
   */
  observe(sender: bigint, reportWire: Uint8Array): boolean {
    const from = assertU64(sender, "sender");
    const len = this.#rt.stageInput(reportWire, MAX_DIGEST_BYTES);
    return (
      this.#rt.call(
        OP.StabilityObserve,
        this.#handle,
        len,
        0,
        from,
        0n,
        "observe",
      ) === 1
    );
  }

  free(): void {
    this.#rt.call(OP.Free, this.#handle, 0, 0, 0n, 0n, "free");
  }
}

export class FugueTextHandle extends BaseCrdtHandle {
  insertChar(replica: bigint, index: number, ch: string): Uint8Array {
    const rep = assertU64(replica, "replica");
    const idx = assertU32(index, "index");
    const chars = [...ch];
    if (chars.length !== 1) {
      throw new RangeError("insertChar expects a single Unicode scalar");
    }
    const cp = chars[0]?.codePointAt(0);
    if (cp === undefined) {
      throw new RangeError("invalid codepoint");
    }
    this.rt.call(
      OP.FugueInsertChar,
      this.handle,
      idx,
      cp,
      rep,
      0n,
      "insertChar",
    );
    return this.rt.copyResult();
  }

  /**
   * Inserts `text` at `index` as one atomic operation (all characters or
   * none) and returns a single combined delta.
   */
  insertText(replica: bigint, index: number, text: string): Uint8Array {
    const rep = assertU64(replica, "replica");
    const idx = assertU32(index, "index");
    const len = this.rt.stageInput(encodeUtf8Strict(text, "text"));
    this.rt.call(
      OP.FugueInsertText,
      this.handle,
      idx,
      len,
      rep,
      0n,
      "insertText",
    );
    return this.rt.copyResult();
  }

  deleteAt(index: number): Uint8Array {
    const idx = assertU32(index, "index");
    this.rt.call(OP.FugueDelete, this.handle, idx, 0, 0n, 0n, "deleteAt");
    return this.rt.copyResult();
  }

  toText(): string {
    this.rt.call(OP.FugueToText, this.handle, 0, 0, 0n, 0n, "toText");
    return TEXT_DECODER.decode(this.rt.copyResult());
  }

  nodeCount(): number {
    return this.rt.call(
      OP.FugueNodeCount,
      this.handle,
      0,
      0,
      0n,
      0n,
      "nodeCount",
    );
  }

  stabilityReport(replica: bigint): Uint8Array {
    const rep = assertU64(replica, "replica");
    this.rt.call(
      OP.FugueStabilityReport,
      this.handle,
      0,
      0,
      rep,
      0n,
      "stabilityReport",
    );
    return this.rt.copyResult();
  }

  compactTombstones(tracker: StabilityTrackerHandle): Uint8Array {
    this.rt.call(
      OP.FugueCompactTombstones,
      this.handle,
      tracker.rawHandle,
      0,
      0n,
      0n,
      "compactTombstones",
    );
    return this.rt.copyResult();
  }
}
