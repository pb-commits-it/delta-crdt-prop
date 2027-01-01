const MAX_U64 = 0xffff_ffff_ffff_ffffn;
const MAX_U32 = 0xffff_ffff;
const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder("utf-8", { fatal: true });

const WIRE_MAGIC = [0x44, 0x43, 0x52, 0x44] as const;
const WIRE_VERSION = 0x01;
const PROBE_STRIDE = 2;

const CAP = {
  Merkle: 1,
  SyncSlice: 2,
  Doc: 4,
  Storage: 8,
} as const;

const OP = {
  Capabilities: 0,
  Create: 1,
  Free: 2,
  Encode: 3,
  ApplyDelta: 4,
  Digest: 5,
  DeltaSince: 6,
  Len: 7,
  TombstoneCount: 8,
  MerkleDigest: 9,
  AwOrSetInsert: 10,
  AwOrSetRemove: 11,
  AwOrSetContains: 12,
  AwOrSetElements: 13,
  DigestBuckets: 14,
  DeltaSinceBuckets: 15,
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
  DocStabilityCreate: 52,
  DocStabilityObserve: 53,
  DocPutLww: 60,
  DocGetLww: 61,
  DocSetInsert: 62,
  DocSetRemove: 63,
  DocSetElements: 64,
  DocTextInsert: 65,
  DocTextDelete: 66,
  DocTextString: 67,
  DocRemovePath: 68,
  DocLiveKeys: 69,
  DocStabilityReport: 70,
  DocCompact: 71,
  SnapshotEncode: 80,
  SnapshotRestore: 81,
  DeltaLogInit: 82,
  DeltaLogAppend: 83,
  DeltaLogReplay: 84,
  DeltaLogReplaySegment: 85,
} as const;

const SYNC_VARIANT = {
  Hello: 0x01,
  InSync: 0x02,
  Probe: 0x03,
  RequestSlice: 0x04,
  DigestSlice: 0x05,
  DeltaChunk: 0x06,
  Ack: 0x07,
  PullSlice: 0x08,
} as const;

export const WireTag = {
  CausalContext: 0x01,
  AwOrSet: 0x02,
  MvRegister: 0x03,
  LwwMap: 0x04,
  Fugue: 0x05,
  CausalDigest: 0x06,
  FugueDigest: 0x07,
  StabilityReport: 0x08,
  SyncFrame: 0x09,
  DocMap: 0x0a,
  DocDigest: 0x0b,
  DocStabilityReport: 0x0c,
  Snapshot: 0x0d,
  DeltaLog: 0x0e,
} as const;

export type WireTagValue = (typeof WireTag)[keyof typeof WireTag];

export type CrdtWireTag =
  | typeof WireTag.AwOrSet
  | typeof WireTag.MvRegister
  | typeof WireTag.LwwMap
  | typeof WireTag.Fugue
  | typeof WireTag.DocMap;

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
  /** Opcode requires a feature not compiled into this WASM artifact. */
  UnsupportedFeature: -11,
} as const;

/** Largest delta or value (bytes) the WASM runtime accepts in a single call. */
export const MAX_INPUT_BYTES = 1024 * 1024;

/** Largest digest or stability report (bytes) the WASM runtime accepts. */
export const MAX_DIGEST_BYTES = 8 * 1024 * 1024;

/** Fixed byte length of a Snapshot header preceding the raw CRDT payload. */
export const SNAPSHOT_HEADER_LEN = 51;

/** Fixed byte length of a self-verifying DeltaLog file header. */
export const DELTA_LOG_HEADER_LEN = 55;

/** Fixed byte length of a self-verifying DeltaLog frame header. */
export const DELTA_LOG_FRAME_HEADER_LEN = 21;

/** Fixed byte length of a DeltaLog frame trailing SHA-256 chain hash. */
export const DELTA_LOG_FRAME_TRAILER_LEN = 32;

/**
 * Largest delta payload (1,048,491 B) accepted by `DeltaLogAppender.append`
 * and WASM `DeltaLog` replay, guaranteeing every appended frame fits inside a
 * single 1 MiB replay segment (`32 B prev_hash + 21 B frame header + delta +
 * 32 B chain hash <= 1 MiB`).
 */
export const MAX_DELTALOG_RECORD_BYTES =
  MAX_INPUT_BYTES -
  32 -
  DELTA_LOG_FRAME_HEADER_LEN -
  DELTA_LOG_FRAME_TRAILER_LEN;

/** Minimum allowed `SyncFrame.Hello.maxChunkBytes`. */
export const MIN_SYNC_CHUNK_BYTES = 1024;

/** Maximum allowed `SyncFrame.Hello.maxChunkBytes`. */
export const MAX_SYNC_CHUNK_BYTES = 1024 * 1024;

/** Maximum supported replica-bucket Merkle tree depth (`2^8 = 256` leaves). */
export const MAX_MERKLE_DEPTH = 8;

/** Default replica-bucket Merkle tree depth (`2^4 = 16` leaves). */
export const DEFAULT_MERKLE_DEPTH = 4;

/** Maximum path depth (segments) permitted in `DocMap`. */
export const MAX_DOC_DEPTH = 16;

/** Maximum escaped path byte length permitted in `DocMap`. */
export const MAX_DOC_PATH_BYTES = 4096;

/** Maximum UTF-8 byte length of a single `DocMap` set element. */
export const MAX_DOC_SET_ELEM_BYTES = 65_536;

/** Maximum encoded `DocMap` field key byte length. */
export const MAX_DOC_KEY_BYTES =
  MAX_DOC_PATH_BYTES + 1 + MAX_DOC_SET_ELEM_BYTES;

/** Maximum byte length of a single `DocMap` LWW scalar value. */
export const MAX_DOC_VALUE_BYTES = 768 * 1024;

export type WasmErrorCodeValue =
  (typeof WasmErrorCode)[keyof typeof WasmErrorCode];

export interface RuntimeCapabilities {
  readonly mask: number;
  readonly merkle: boolean;
  readonly syncSlice: boolean;
  readonly doc: boolean;
  readonly storage: boolean;
}

export interface MerkleTreeResult {
  readonly depth: number;
  readonly nodes: readonly Uint8Array[];
  readonly rootHash: Uint8Array;
  readonly leafHashes: readonly Uint8Array[];
}

export interface SnapshotInfo {
  readonly payloadTag: CrdtWireTag;
  readonly epoch: bigint;
  readonly digest: Uint8Array;
  readonly payloadLength: number;
}

export interface DeltaLogHead {
  readonly seq: bigint;
  readonly chainHash: Uint8Array;
}

export interface DeltaLogBase {
  readonly epoch: bigint;
  readonly digest: Uint8Array;
}

export interface DeltaLogReplayOptions {
  /** When `true`, recover a verified prefix before a torn tail frame. */
  readonly tolerant?: boolean;
  /** Out-of-band external head anchor verified before any record is joined. */
  readonly expectedHead?: DeltaLogHead;
  /** Expected base snapshot `(epoch, digest)` verified before any record is joined. */
  readonly expectedBase?: DeltaLogBase;
}

export interface DeltaLogSegmentResult {
  readonly appliedRecords: number;
  readonly head: DeltaLogHead;
  readonly discardedTailBytes: number;
}

export interface DeltaLogReplayResult extends DeltaLogSegmentResult {
  readonly baseEpoch: bigint;
  readonly baseDigest: Uint8Array;
}

export interface AckSlice {
  readonly depth: number;
  readonly moreBatches: boolean;
  readonly moreParts: boolean;
  readonly buckets: readonly number[];
  readonly digestBytes: Uint8Array;
}

export type SyncFrame =
  | {
      readonly kind: "hello";
      readonly target: CrdtWireTag;
      readonly depth: number;
      readonly rootHash: Uint8Array;
      readonly maxChunkBytes: number;
    }
  | {
      readonly kind: "inSync";
      readonly target: CrdtWireTag;
      readonly rootHash: Uint8Array;
    }
  | {
      readonly kind: "probe";
      readonly target: CrdtWireTag;
      readonly level: number;
      readonly entries: ReadonlyArray<readonly [number, Uint8Array]>;
      readonly maxChunkBytes?: number;
    }
  | {
      readonly kind: "requestSlice";
      readonly target: CrdtWireTag;
      readonly depth: number;
      readonly buckets: readonly number[];
    }
  | {
      readonly kind: "digestSlice";
      readonly target: CrdtWireTag;
      readonly depth: number;
      readonly rootHash: Uint8Array;
      readonly moreBatches: boolean;
      readonly moreParts: boolean;
      readonly part: bigint;
      readonly buckets: readonly number[];
      readonly digestBytes: Uint8Array;
    }
  | {
      readonly kind: "deltaChunk";
      readonly target: CrdtWireTag;
      readonly seq: bigint;
      readonly complete: boolean;
      readonly deltaBytes: Uint8Array;
    }
  | {
      readonly kind: "ack";
      readonly target: CrdtWireTag;
      readonly seq: bigint;
      readonly rootHash: Uint8Array;
      readonly slice: AckSlice | null;
    }
  | {
      readonly kind: "pullSlice";
      readonly target: CrdtWireTag;
      readonly nextPart: bigint;
      readonly rootHash: Uint8Array;
    };

export interface SyncOptions {
  readonly depth?: number;
  readonly maxChunkBytes?: number;
  /** Optional responder frame cap; session negotiates `min(maxChunkBytes, targetMaxChunkBytes)`. */
  readonly targetMaxChunkBytes?: number;
  readonly onFrame?: (
    direction: "source->target" | "target->source",
    frameBytes: Uint8Array,
  ) => void;
}

export interface SyncResult {
  readonly inSync: boolean;
  readonly usedBucketSlices: boolean;
  readonly agreedMaxChunkBytes: number;
  readonly frames: number;
  readonly wireBytes: number;
  readonly negotiationRounds: number;
  readonly sliceFrames: number;
  readonly deltaChunks: number;
  readonly probeLevels: readonly number[];
}

export class DeltaCrdtError extends Error {
  readonly code: number;

  constructor(code: number, operation: string) {
    super(`delta-crdt WASM error (${code}) during ${operation}`);
    this.name = "DeltaCrdtError";
    this.code = code;
  }
}

/**
 * Thrown when `replayDeltaLog` exhausts WASM heap headroom on a single-frame
 * apply after one or more verified prefix records have already been joined.
 * Carries the exact `(appliedRecords, head)` applied so callers can resume or
 * compact without guessing state.
 */
export class DeltaLogPartialReplayError extends DeltaCrdtError {
  readonly appliedRecords: number;
  readonly head: DeltaLogHead;
  readonly discardedTailBytes: number;
  readonly baseEpoch: bigint;
  readonly baseDigest: Uint8Array;

  constructor(
    operation: string,
    progress: DeltaLogReplayResult,
  ) {
    super(WasmErrorCode.ResourceLimit, operation);
    this.name = "DeltaLogPartialReplayError";
    this.appliedRecords = progress.appliedRecords;
    this.head = progress.head;
    this.discardedTailBytes = progress.discardedTailBytes;
    this.baseEpoch = progress.baseEpoch;
    this.baseDigest = progress.baseDigest;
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

function assertDepth(depth: number, name: string = "depth"): number {
  if (!Number.isInteger(depth) || depth < 1 || depth > MAX_MERKLE_DEPTH) {
    throw new RangeError(`${name} must be an integer in [1, ${MAX_MERKLE_DEPTH}]`);
  }
  return depth;
}

function isCrdtWireTag(tag: number): tag is CrdtWireTag {
  return (
    tag === WireTag.AwOrSet ||
    tag === WireTag.MvRegister ||
    tag === WireTag.LwwMap ||
    tag === WireTag.Fugue ||
    tag === WireTag.DocMap
  );
}

function assertCrdtWireTag(tag: number, name: string = "payloadTag"): CrdtWireTag {
  if (!isCrdtWireTag(tag)) {
    throw new RangeError(`${name} must be a valid CRDT state WireTag`);
  }
  return tag;
}

function assertHash32(bytes: Uint8Array, name: string): Uint8Array {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength !== 32) {
    throw new RangeError(`${name} must be a 32-byte Uint8Array`);
  }
  return bytes;
}

function assertStrictlyAscendingBuckets(
  depth: number,
  buckets: readonly number[],
  name: string = "buckets",
): void {
  const maxBuckets = 1 << depth;
  if (buckets.length === 0 || buckets.length > maxBuckets) {
    throw new RangeError(`${name} must contain 1..=${maxBuckets} bucket indices`);
  }
  let prev = -1;
  for (const b of buckets) {
    if (!Number.isInteger(b) || b < 0 || b >= maxBuckets || b <= prev) {
      throw new RangeError(
        `${name} must be strictly ascending integers in [0, ${maxBuckets - 1}]`,
      );
    }
    prev = b;
  }
}

function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.byteLength !== b.byteLength) {
    return false;
  }
  let diff = 0;
  for (let i = 0; i < a.byteLength; i++) {
    diff |= (a[i] ?? 0) ^ (b[i] ?? 0);
  }
  return diff === 0;
}

function concatBytes(parts: readonly Uint8Array[]): Uint8Array {
  let total = 0;
  for (const part of parts) {
    total += part.byteLength;
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.byteLength;
  }
  return out;
}

function ulebLen(value: bigint): number {
  let v = value;
  let n = 1;
  while (v >= 0x80n) {
    v >>= 7n;
    n++;
  }
  return n;
}

function encodeUleb(out: number[], value: bigint): void {
  let v = assertU64(value, "uleb");
  for (;;) {
    let byte = Number(v & 0x7fn);
    v >>= 7n;
    if (v !== 0n) {
      byte |= 0x80;
    }
    out.push(byte);
    if (v === 0n) {
      break;
    }
  }
}

function decodeUleb(
  bytes: Uint8Array,
  start: number,
  operation: string,
): { value: bigint; offset: number } {
  let result = 0n;
  let shift = 0n;
  let offset = start;
  for (let i = 0; i < 10; i++) {
    if (offset >= bytes.byteLength) {
      throw new DeltaCrdtError(WasmErrorCode.WireDecode, operation);
    }
    const byte = bytes[offset]!;
    offset++;
    if (i === 9 && byte > 1) {
      throw new DeltaCrdtError(WasmErrorCode.WireDecode, operation);
    }
    if (i > 0 && byte === 0) {
      throw new DeltaCrdtError(WasmErrorCode.WireDecode, operation);
    }
    result |= BigInt(byte & 0x7f) << shift;
    if ((byte & 0x80) === 0) {
      return { value: result, offset };
    }
    shift += 7n;
  }
  throw new DeltaCrdtError(WasmErrorCode.WireDecode, operation);
}

function encodePeerIds(peers: readonly bigint[]): Uint8Array {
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
  return buf;
}

function encodeStagedPath(
  path: readonly string[],
  trailingBytes?: Uint8Array,
): Uint8Array {
  if (path.length > 255) {
    throw new RangeError("path must contain at most 255 segments");
  }
  const encodedSegs: Uint8Array[] = [];
  let total = 1;
  for (let i = 0; i < path.length; i++) {
    const seg = path[i];
    if (seg === undefined) {
      throw new RangeError(`path[${i}] undefined`);
    }
    const segBytes = encodeUtf8Strict(seg, `path[${i}]`);
    encodedSegs.push(segBytes);
    total += 4 + segBytes.byteLength;
  }
  if (trailingBytes !== undefined) {
    total += 4 + trailingBytes.byteLength;
  }
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  out[0] = path.length;
  let offset = 1;
  for (const segBytes of encodedSegs) {
    view.setUint32(offset, segBytes.byteLength, true);
    offset += 4;
    out.set(segBytes, offset);
    offset += segBytes.byteLength;
  }
  if (trailingBytes !== undefined) {
    view.setUint32(offset, trailingBytes.byteLength, true);
    offset += 4;
    out.set(trailingBytes, offset);
  }
  return out;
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

function decodePathList(bytes: Uint8Array): string[][] {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.byteLength < 4) {
    throw new DeltaCrdtError(WasmErrorCode.WireDecode, "decodePathList");
  }
  const count = view.getUint32(0, true);
  const out: string[][] = [];
  let offset = 4;
  for (let i = 0; i < count; i++) {
    if (offset + 4 > bytes.byteLength) {
      throw new DeltaCrdtError(WasmErrorCode.WireDecode, "decodePathList");
    }
    const segCount = view.getUint32(offset, true);
    offset += 4;
    const path: string[] = [];
    for (let s = 0; s < segCount; s++) {
      if (offset + 4 > bytes.byteLength) {
        throw new DeltaCrdtError(WasmErrorCode.WireDecode, "decodePathList");
      }
      const slen = view.getUint32(offset, true);
      offset += 4;
      if (offset + slen > bytes.byteLength) {
        throw new DeltaCrdtError(WasmErrorCode.WireDecode, "decodePathList");
      }
      path.push(TEXT_DECODER.decode(bytes.subarray(offset, offset + slen)));
      offset += slen;
    }
    out.push(path);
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

function decodeMerkleResult(bytes: Uint8Array): MerkleTreeResult {
  if (bytes.byteLength < 3) {
    throw new DeltaCrdtError(WasmErrorCode.WireDecode, "merkleDigest");
  }
  const depth = bytes[0]!;
  if (depth < 1 || depth > MAX_MERKLE_DEPTH) {
    throw new DeltaCrdtError(WasmErrorCode.WireDecode, "merkleDigest");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const nodeCount = view.getUint16(1, true);
  const leafCount = 1 << depth;
  const expectedNodes = leafCount * 2 - 1;
  if (nodeCount !== expectedNodes || bytes.byteLength !== 3 + nodeCount * 32) {
    throw new DeltaCrdtError(WasmErrorCode.WireDecode, "merkleDigest");
  }
  const nodes: Uint8Array[] = [];
  for (let i = 0; i < nodeCount; i++) {
    const start = 3 + i * 32;
    nodes.push(bytes.slice(start, start + 32));
  }
  const leafOffset = leafCount - 1;
  return {
    depth,
    nodes,
    rootHash: nodes[0]!,
    leafHashes: nodes.slice(leafOffset),
  };
}

function nodeAtLevel(
  tree: MerkleTreeResult,
  level: number,
  pos: number,
): Uint8Array {
  const idx = (1 << level) - 1 + pos;
  const node = tree.nodes[idx];
  if (node === undefined) {
    throw new RangeError(`merkle node out of bounds: level=${level} pos=${pos}`);
  }
  return node;
}

function decodeReplayHeadResult(bytes: Uint8Array): {
  head: DeltaLogHead;
  discardedTailBytes: number;
} {
  if (bytes.byteLength !== 44) {
    throw new DeltaCrdtError(WasmErrorCode.WireDecode, "replayDeltaLog");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const seq = view.getBigUint64(0, true);
  const chainHash = bytes.slice(8, 40);
  const discardedTailBytes = view.getUint32(40, true);
  return {
    head: { seq, chainHash },
    discardedTailBytes,
  };
}

/**
 * Inspects the 51-byte header of an encoded `Snapshot` without verifying its
 * SHA-256 digest (cryptographic verification occurs in `restoreSnapshot`).
 */
export function inspectSnapshotHeader(snapshotBytes: Uint8Array): SnapshotInfo {
  if (snapshotBytes.byteLength < SNAPSHOT_HEADER_LEN) {
    throw new DeltaCrdtError(WasmErrorCode.WireDecode, "inspectSnapshotHeader");
  }
  if (
    snapshotBytes[0] !== WIRE_MAGIC[0] ||
    snapshotBytes[1] !== WIRE_MAGIC[1] ||
    snapshotBytes[2] !== WIRE_MAGIC[2] ||
    snapshotBytes[3] !== WIRE_MAGIC[3] ||
    snapshotBytes[4] !== WIRE_VERSION ||
    snapshotBytes[5] !== WireTag.Snapshot
  ) {
    throw new DeltaCrdtError(WasmErrorCode.WireDecode, "inspectSnapshotHeader");
  }
  const rawTag = snapshotBytes[6]!;
  if (!isCrdtWireTag(rawTag)) {
    throw new DeltaCrdtError(WasmErrorCode.WireDecode, "inspectSnapshotHeader");
  }
  const view = new DataView(
    snapshotBytes.buffer,
    snapshotBytes.byteOffset,
    snapshotBytes.byteLength,
  );
  const epoch = view.getBigUint64(7, true);
  const digest = snapshotBytes.slice(15, 47);
  const payloadLength = view.getUint32(47, true);
  return {
    payloadTag: rawTag,
    epoch,
    digest,
    payloadLength,
  };
}

function parseDeltaLogHeaderMeta(logBytes: Uint8Array): {
  payloadTag: CrdtWireTag;
  baseEpoch: bigint;
  baseDigest: Uint8Array;
} {
  if (logBytes.byteLength < DELTA_LOG_HEADER_LEN) {
    throw new DeltaCrdtError(WasmErrorCode.WireDecode, "replayDeltaLog");
  }
  const rawTag = logBytes[6]!;
  if (!isCrdtWireTag(rawTag)) {
    throw new DeltaCrdtError(WasmErrorCode.WireDecode, "replayDeltaLog");
  }
  const view = new DataView(
    logBytes.buffer,
    logBytes.byteOffset,
    logBytes.byteLength,
  );
  return {
    payloadTag: rawTag,
    baseEpoch: view.getBigUint64(7, true),
    baseDigest: logBytes.slice(15, 47),
  };
}

function buildCapabilities(mask: number): RuntimeCapabilities {
  return {
    mask,
    merkle: (mask & CAP.Merkle) !== 0,
    syncSlice: (mask & CAP.SyncSlice) !== 0,
    doc: (mask & CAP.Doc) !== 0,
    storage: (mask & CAP.Storage) !== 0,
  };
}

function writeBucketsSync(
  out: number[],
  depth: number,
  buckets: readonly number[],
): void {
  assertDepth(depth);
  assertStrictlyAscendingBuckets(depth, buckets);
  encodeUleb(out, BigInt(buckets.length));
  for (const b of buckets) {
    encodeUleb(out, BigInt(b));
  }
}

function readBucketsSync(
  bytes: Uint8Array,
  start: number,
  depth: number,
  op: string,
): { buckets: number[]; offset: number } {
  if (depth < 1 || depth > MAX_MERKLE_DEPTH) {
    throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
  }
  const maxBuckets = 1 << depth;
  const countDec = decodeUleb(bytes, start, op);
  if (countDec.value < 1n || countDec.value > BigInt(maxBuckets)) {
    throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
  }
  const count = Number(countDec.value);
  let offset = countDec.offset;
  const buckets: number[] = [];
  let prev = -1;
  for (let i = 0; i < count; i++) {
    const bDec = decodeUleb(bytes, offset, op);
    offset = bDec.offset;
    if (bDec.value >= BigInt(maxBuckets)) {
      throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
    }
    const b = Number(bDec.value);
    if (b <= prev) {
      throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
    }
    prev = b;
    buckets.push(b);
  }
  return { buckets, offset };
}

function writeLenBytesSync(out: number[], data: Uint8Array): void {
  if (data.byteLength > MAX_INPUT_BYTES) {
    throw new RangeError(
      `nested payload length ${data.byteLength} exceeds ${MAX_INPUT_BYTES}`,
    );
  }
  encodeUleb(out, BigInt(data.byteLength));
  for (let i = 0; i < data.byteLength; i++) {
    out.push(data[i]!);
  }
}

function readLenBytesSync(
  bytes: Uint8Array,
  start: number,
  op: string,
): { data: Uint8Array; offset: number } {
  const lenDec = decodeUleb(bytes, start, op);
  if (lenDec.value > BigInt(MAX_INPUT_BYTES)) {
    throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
  }
  const len = Number(lenDec.value);
  const end = lenDec.offset + len;
  if (end > bytes.byteLength) {
    throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
  }
  return { data: bytes.slice(lenDec.offset, end), offset: end };
}

/**
 * Canonical `DCRD` v1 `WireTag.SyncFrame` (`0x09`) encoder and strict decoder,
 * bit-for-bit compatible with native Rust `delta_crdt::SyncFrame`.
 */
export const SyncFrameCodec = {
  encode(frame: SyncFrame): Uint8Array {
    assertCrdtWireTag(frame.target, "target");
    const out: number[] = [...WIRE_MAGIC, WIRE_VERSION, WireTag.SyncFrame];
    switch (frame.kind) {
      case "hello": {
        assertDepth(frame.depth);
        assertHash32(frame.rootHash, "rootHash");
        const maxChunk = assertU32(frame.maxChunkBytes, "maxChunkBytes");
        if (maxChunk < MIN_SYNC_CHUNK_BYTES || maxChunk > MAX_SYNC_CHUNK_BYTES) {
          throw new RangeError(
            `maxChunkBytes must be in [${MIN_SYNC_CHUNK_BYTES}, ${MAX_SYNC_CHUNK_BYTES}]`,
          );
        }
        out.push(SYNC_VARIANT.Hello, frame.target, frame.depth);
        for (const b of frame.rootHash) out.push(b);
        encodeUleb(out, BigInt(maxChunk));
        break;
      }
      case "inSync": {
        assertHash32(frame.rootHash, "rootHash");
        out.push(SYNC_VARIANT.InSync, frame.target);
        for (const b of frame.rootHash) out.push(b);
        break;
      }
      case "probe": {
        assertDepth(frame.level, "level");
        const maxPos = 1 << frame.level;
        if (frame.entries.length === 0 || frame.entries.length > maxPos) {
          throw new RangeError(`probe entries must contain 1..=${maxPos} items`);
        }
        let encodedChunk: number | undefined;
        if (frame.maxChunkBytes !== undefined) {
          encodedChunk = assertU32(frame.maxChunkBytes, "maxChunkBytes");
          if (
            encodedChunk < MIN_SYNC_CHUNK_BYTES ||
            encodedChunk > MAX_SYNC_CHUNK_BYTES
          ) {
            throw new RangeError(
              `maxChunkBytes must be in [${MIN_SYNC_CHUNK_BYTES}, ${MAX_SYNC_CHUNK_BYTES}]`,
            );
          }
        }
        out.push(SYNC_VARIANT.Probe, frame.target, frame.level);
        encodeUleb(out, BigInt(frame.entries.length));
        let prev = -1;
        for (const [pos, hash] of frame.entries) {
          if (!Number.isInteger(pos) || pos < 0 || pos >= maxPos || pos <= prev) {
            throw new RangeError(
              `probe positions must be strictly ascending in [0, ${maxPos - 1}]`,
            );
          }
          assertHash32(hash, "probe entry hash");
          prev = pos;
          encodeUleb(out, BigInt(pos));
          for (const b of hash) out.push(b);
        }
        if (encodedChunk === undefined) {
          out.push(0);
        } else {
          out.push(1);
          encodeUleb(out, BigInt(encodedChunk));
        }
        break;
      }
      case "requestSlice": {
        out.push(SYNC_VARIANT.RequestSlice, frame.target, assertDepth(frame.depth));
        writeBucketsSync(out, frame.depth, frame.buckets);
        break;
      }
      case "digestSlice": {
        assertDepth(frame.depth);
        assertHash32(frame.rootHash, "rootHash");
        const part = assertU64(frame.part, "part");
        if ((frame.moreParts || part > 0n) && frame.buckets.length !== 1) {
          throw new RangeError(
            "multi-part DigestSlice must cover exactly one bucket",
          );
        }
        const flags =
          (frame.moreBatches ? 1 : 0) | (frame.moreParts ? 2 : 0);
        out.push(SYNC_VARIANT.DigestSlice, frame.target, frame.depth);
        for (const b of frame.rootHash) out.push(b);
        out.push(flags);
        encodeUleb(out, part);
        writeBucketsSync(out, frame.depth, frame.buckets);
        writeLenBytesSync(out, frame.digestBytes);
        break;
      }
      case "deltaChunk": {
        const seq = assertU64(frame.seq, "seq");
        if (seq === 0n) {
          throw new RangeError("DeltaChunk seq must be >= 1");
        }
        out.push(SYNC_VARIANT.DeltaChunk, frame.target);
        encodeUleb(out, seq);
        out.push(frame.complete ? 1 : 0);
        writeLenBytesSync(out, frame.deltaBytes);
        break;
      }
      case "ack": {
        const seq = assertU64(frame.seq, "seq");
        assertHash32(frame.rootHash, "rootHash");
        out.push(SYNC_VARIANT.Ack, frame.target);
        encodeUleb(out, seq);
        for (const b of frame.rootHash) out.push(b);
        if (frame.slice === null) {
          out.push(0);
        } else {
          const s = frame.slice;
          assertDepth(s.depth);
          if (s.moreParts && s.buckets.length !== 1) {
            throw new RangeError("multi-part AckSlice must cover one bucket");
          }
          const flags =
            1 | (s.moreBatches ? 2 : 0) | (s.moreParts ? 4 : 0);
          out.push(flags, s.depth);
          writeBucketsSync(out, s.depth, s.buckets);
          writeLenBytesSync(out, s.digestBytes);
        }
        break;
      }
      case "pullSlice": {
        const nextPart = assertU64(frame.nextPart, "nextPart");
        assertHash32(frame.rootHash, "rootHash");
        out.push(SYNC_VARIANT.PullSlice, frame.target);
        encodeUleb(out, nextPart);
        for (const b of frame.rootHash) out.push(b);
        break;
      }
    }
    return new Uint8Array(out);
  },

  decode(bytes: Uint8Array): SyncFrame {
    const op = "SyncFrameCodec.decode";
    if (bytes.byteLength < 8) {
      throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
    }
    if (
      bytes[0] !== WIRE_MAGIC[0] ||
      bytes[1] !== WIRE_MAGIC[1] ||
      bytes[2] !== WIRE_MAGIC[2] ||
      bytes[3] !== WIRE_MAGIC[3] ||
      bytes[4] !== WIRE_VERSION ||
      bytes[5] !== WireTag.SyncFrame
    ) {
      throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
    }
    const variant = bytes[6]!;
    const rawTarget = bytes[7]!;
    if (!isCrdtWireTag(rawTarget)) {
      throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
    }
    const target: CrdtWireTag = rawTarget;
    let offset = 8;

    const finish = (frame: SyncFrame): SyncFrame => {
      if (offset !== bytes.byteLength) {
        throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
      }
      return frame;
    };

    const readHash = (): Uint8Array => {
      if (offset + 32 > bytes.byteLength) {
        throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
      }
      const h = bytes.slice(offset, offset + 32);
      offset += 32;
      return h;
    };

    const readByte = (): number => {
      if (offset >= bytes.byteLength) {
        throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
      }
      const b = bytes[offset]!;
      offset++;
      return b;
    };

    switch (variant) {
      case SYNC_VARIANT.Hello: {
        const depth = readByte();
        if (depth < 1 || depth > MAX_MERKLE_DEPTH) {
          throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
        }
        const rootHash = readHash();
        const chunkDec = decodeUleb(bytes, offset, op);
        offset = chunkDec.offset;
        if (
          chunkDec.value < BigInt(MIN_SYNC_CHUNK_BYTES) ||
          chunkDec.value > BigInt(MAX_SYNC_CHUNK_BYTES)
        ) {
          throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
        }
        return finish({
          kind: "hello",
          target,
          depth,
          rootHash,
          maxChunkBytes: Number(chunkDec.value),
        });
      }
      case SYNC_VARIANT.InSync: {
        const rootHash = readHash();
        return finish({ kind: "inSync", target, rootHash });
      }
      case SYNC_VARIANT.Probe: {
        const level = readByte();
        if (level < 1 || level > MAX_MERKLE_DEPTH) {
          throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
        }
        const maxPos = 1 << level;
        const countDec = decodeUleb(bytes, offset, op);
        offset = countDec.offset;
        if (countDec.value < 1n || countDec.value > BigInt(maxPos)) {
          throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
        }
        const count = Number(countDec.value);
        const entries: Array<readonly [number, Uint8Array]> = [];
        let prev = -1;
        for (let i = 0; i < count; i++) {
          const posDec = decodeUleb(bytes, offset, op);
          offset = posDec.offset;
          if (posDec.value >= BigInt(maxPos)) {
            throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
          }
          const pos = Number(posDec.value);
          if (pos <= prev) {
            throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
          }
          prev = pos;
          entries.push([pos, readHash()]);
        }
        const hasChunk = readByte();
        if (hasChunk === 0) {
          return finish({ kind: "probe", target, level, entries });
        }
        if (hasChunk === 1) {
          const chunkDec = decodeUleb(bytes, offset, op);
          offset = chunkDec.offset;
          if (
            chunkDec.value < BigInt(MIN_SYNC_CHUNK_BYTES) ||
            chunkDec.value > BigInt(MAX_SYNC_CHUNK_BYTES)
          ) {
            throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
          }
          return finish({
            kind: "probe",
            target,
            level,
            entries,
            maxChunkBytes: Number(chunkDec.value),
          });
        }
        throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
      }
      case SYNC_VARIANT.RequestSlice: {
        const depth = readByte();
        const bRes = readBucketsSync(bytes, offset, depth, op);
        offset = bRes.offset;
        return finish({
          kind: "requestSlice",
          target,
          depth,
          buckets: bRes.buckets,
        });
      }
      case SYNC_VARIANT.DigestSlice: {
        const depth = readByte();
        if (depth < 1 || depth > MAX_MERKLE_DEPTH) {
          throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
        }
        const rootHash = readHash();
        const flags = readByte();
        if ((flags & ~0x03) !== 0) {
          throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
        }
        const moreBatches = (flags & 0x01) !== 0;
        const moreParts = (flags & 0x02) !== 0;
        const partDec = decodeUleb(bytes, offset, op);
        offset = partDec.offset;
        const bRes = readBucketsSync(bytes, offset, depth, op);
        offset = bRes.offset;
        if ((moreParts || partDec.value > 0n) && bRes.buckets.length !== 1) {
          throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
        }
        const dRes = readLenBytesSync(bytes, offset, op);
        offset = dRes.offset;
        return finish({
          kind: "digestSlice",
          target,
          depth,
          rootHash,
          moreBatches,
          moreParts,
          part: partDec.value,
          buckets: bRes.buckets,
          digestBytes: dRes.data,
        });
      }
      case SYNC_VARIANT.DeltaChunk: {
        const seqDec = decodeUleb(bytes, offset, op);
        offset = seqDec.offset;
        if (seqDec.value === 0n) {
          throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
        }
        const completeByte = readByte();
        if (completeByte !== 0 && completeByte !== 1) {
          throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
        }
        const dRes = readLenBytesSync(bytes, offset, op);
        offset = dRes.offset;
        return finish({
          kind: "deltaChunk",
          target,
          seq: seqDec.value,
          complete: completeByte === 1,
          deltaBytes: dRes.data,
        });
      }
      case SYNC_VARIANT.Ack: {
        const seqDec = decodeUleb(bytes, offset, op);
        offset = seqDec.offset;
        const rootHash = readHash();
        const flags = readByte();
        if ((flags & ~0x07) !== 0) {
          throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
        }
        const hasSlice = (flags & 0x01) !== 0;
        const moreBatches = (flags & 0x02) !== 0;
        const moreParts = (flags & 0x04) !== 0;
        if (!hasSlice) {
          if (moreBatches || moreParts) {
            throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
          }
          return finish({
            kind: "ack",
            target,
            seq: seqDec.value,
            rootHash,
            slice: null,
          });
        }
        const depth = readByte();
        const bRes = readBucketsSync(bytes, offset, depth, op);
        offset = bRes.offset;
        if (moreParts && bRes.buckets.length !== 1) {
          throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
        }
        const dRes = readLenBytesSync(bytes, offset, op);
        offset = dRes.offset;
        return finish({
          kind: "ack",
          target,
          seq: seqDec.value,
          rootHash,
          slice: {
            depth,
            moreBatches,
            moreParts,
            buckets: bRes.buckets,
            digestBytes: dRes.data,
          },
        });
      }
      case SYNC_VARIANT.PullSlice: {
        const nextPartDec = decodeUleb(bytes, offset, op);
        offset = nextPartDec.offset;
        const rootHash = readHash();
        return finish({
          kind: "pullSlice",
          target,
          nextPart: nextPartDec.value,
          rootHash,
        });
      }
      default:
        throw new DeltaCrdtError(WasmErrorCode.WireDecode, op);
    }
  },
} as const;

export class DeltaCrdtRuntime {
  readonly #wasm: RawWasmExports;
  readonly #capabilities: RuntimeCapabilities;
  #dead = false;

  private constructor(wasm: RawWasmExports) {
    this.#wasm = wasm;
    const mask = this.call(OP.Capabilities, 0, 0, 0, 0n, 0n, "capabilities");
    this.#capabilities = buildCapabilities(mask);
  }

  /** `true` once the instance has trapped; every later call throws. */
  get isDead(): boolean {
    return this.#dead;
  }

  /** Feature capabilities compiled into this WebAssembly artifact. */
  get capabilities(): RuntimeCapabilities {
    return this.#capabilities;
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

  createDocMap(): DocMapHandle {
    const h = this.call(OP.Create, 0, 5, 0, 0n, 0n, "createDocMap");
    return new DocMapHandle(this, h >>> 0);
  }

  createStabilityTracker(peers: readonly bigint[]): StabilityTrackerHandle {
    const buf = encodePeerIds(peers);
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

  createDocStabilityTracker(
    peers: readonly bigint[],
  ): DocStabilityTrackerHandle {
    const buf = encodePeerIds(peers);
    this.stageInput(buf);
    const h = this.call(
      OP.DocStabilityCreate,
      0,
      peers.length,
      0,
      0n,
      0n,
      "createDocStabilityTracker",
    );
    return new DocStabilityTrackerHandle(this, h >>> 0);
  }

  createDeltaLogAppender(
    payloadTag: CrdtWireTag,
    baseEpoch: bigint = 0n,
    baseDigest?: Uint8Array,
  ): DeltaLogAppender {
    return DeltaLogAppender.create(this, payloadTag, baseEpoch, baseDigest);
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

export abstract class BaseCrdtHandle {
  protected readonly rt: DeltaCrdtRuntime;
  protected readonly handle: number;

  /** Canonical `DCRD` v1 wire tag of this CRDT state handle. */
  abstract readonly wireTag: CrdtWireTag;

  constructor(rt: DeltaCrdtRuntime, handle: number) {
    this.rt = rt;
    this.handle = handle;
  }

  /** @internal */
  get rawHandle(): number {
    return this.handle;
  }

  /** @internal */
  get runtime(): DeltaCrdtRuntime {
    return this.rt;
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

  /**
   * Computes the full level-order replica-bucket Merkle tree at `depth`
   * (`1..=8`), giving bit-identical internal and leaf hashes to native Rust
   * without JS-side SHA-256.
   */
  merkleDigest(depth: number = DEFAULT_MERKLE_DEPTH): MerkleTreeResult {
    const d = assertDepth(depth);
    this.rt.call(OP.MerkleDigest, this.handle, d, 0, 0n, 0n, "merkleDigest");
    return decodeMerkleResult(this.rt.copyResult());
  }

  /**
   * Encodes this replica's digest restricted strictly to `buckets` at `depth`.
   * Requires the `sync-slice` capability (included in the full WASM artifact).
   */
  digestBuckets(depth: number, buckets: readonly number[]): Uint8Array {
    const d = assertDepth(depth);
    assertStrictlyAscendingBuckets(d, buckets);
    const buf = new Uint8Array(buckets.length * 2);
    const view = new DataView(buf.buffer);
    for (let i = 0; i < buckets.length; i++) {
      view.setUint16(i * 2, buckets[i]!, true);
    }
    this.rt.stageInput(buf);
    this.rt.call(
      OP.DigestBuckets,
      this.handle,
      d,
      buckets.length,
      0n,
      0n,
      "digestBuckets",
    );
    return this.rt.copyResult();
  }

  /**
   * Computes a bounded delta against a peer's bucket-restricted digest slice.
   * Requires the `sync-slice` capability (included in the full WASM artifact).
   */
  deltaSinceBuckets(
    depth: number,
    buckets: readonly number[],
    peerDigestSlice: Uint8Array,
    maxBytes: number = 512 * 1024,
  ): { delta: Uint8Array; complete: boolean } {
    const d = assertDepth(depth);
    assertStrictlyAscendingBuckets(d, buckets);
    const max = assertU32(maxBytes, "maxBytes");
    if (max === 0) {
      throw new RangeError("maxBytes must be at least 1");
    }
    const headerLen = 3 + buckets.length * 2;
    const staged = new Uint8Array(headerLen + peerDigestSlice.byteLength);
    const view = new DataView(staged.buffer);
    staged[0] = d;
    view.setUint16(1, buckets.length, true);
    for (let i = 0; i < buckets.length; i++) {
      view.setUint16(3 + i * 2, buckets[i]!, true);
    }
    staged.set(peerDigestSlice, headerLen);
    const len = this.rt.stageInput(staged, MAX_DIGEST_BYTES);
    const rc = this.rt.call(
      OP.DeltaSinceBuckets,
      this.handle,
      len,
      max,
      0n,
      0n,
      "deltaSinceBuckets",
    );
    return { delta: this.rt.copyResult(), complete: rc === 0 };
  }

  /**
   * Captures a deterministic header-bound SHA-256 `Snapshot` (`0x0D`) at
   * `epoch` using single-buffer in-place encoding.
   *
   * Note: `restoreSnapshot` enforces the 1 MiB WASM input cap. For WASM states
   * larger than 1 MiB, checkpoint as a genesis-anchored `DeltaLog` of
   * `deltaSinceChunk` chunks via {@link DeltaLogAppender} and restore via
   * {@link replayDeltaLog}, which automatically replays arbitrarily large logs
   * in bounded segments `<= 1 MiB`.
   */
  snapshot(epoch: bigint): Uint8Array {
    const ep = assertU64(epoch, "epoch");
    this.rt.call(OP.SnapshotEncode, this.handle, 0, 0, ep, 0n, "snapshot");
    return this.rt.copyResult();
  }

  /**
   * Verifies a `Snapshot` header + SHA-256 digest and joins its payload into
   * this handle. If `expectedDigest` is provided, fails closed before mutating
   * state when the snapshot digest does not match the out-of-band anchor.
   */
  restoreSnapshot(
    snapshotBytes: Uint8Array,
    expectedDigest?: Uint8Array,
  ): SnapshotInfo {
    if (expectedDigest !== undefined) {
      assertHash32(expectedDigest, "expectedDigest");
    }
    if (!this.rt.capabilities.storage) {
      this.rt.call(
        OP.SnapshotRestore,
        this.handle,
        0,
        0,
        0n,
        0n,
        "restoreSnapshot",
      );
    }
    const info = inspectSnapshotHeader(snapshotBytes);
    if (
      expectedDigest !== undefined &&
      !bytesEqual(info.digest, expectedDigest)
    ) {
      throw new DeltaCrdtError(
        WasmErrorCode.WireDecode,
        "restoreSnapshot: digest anchor mismatch",
      );
    }
    const len = this.rt.stageInput(snapshotBytes);
    this.rt.call(
      OP.SnapshotRestore,
      this.handle,
      len,
      0,
      0n,
      0n,
      "restoreSnapshot",
    );
    return info;
  }

  private replayDeltaLogSegmentFlags(
    prevSeq: bigint,
    prevHash: Uint8Array,
    segmentBytes: Uint8Array,
    flags: number,
  ): DeltaLogSegmentResult {
    const seq = assertU64(prevSeq, "prevSeq");
    assertHash32(prevHash, "prevHash");
    const staged = new Uint8Array(32 + segmentBytes.byteLength);
    staged.set(prevHash, 0);
    staged.set(segmentBytes, 32);
    const len = this.rt.stageInput(staged);
    const appliedRecords = this.rt.call(
      OP.DeltaLogReplaySegment,
      this.handle,
      len,
      flags,
      seq,
      0n,
      "replayDeltaLogSegment",
    );
    const decoded = decodeReplayHeadResult(this.rt.copyResult());
    return {
      appliedRecords,
      head: decoded.head,
      discardedTailBytes: decoded.discardedTailBytes,
    };
  }

  /**
   * Verifies and replays one contiguous segment of raw `DeltaLog` frames
   * starting from an already-verified head `(prevSeq, prevHash)`. Use this to
   * stream arbitrarily large logs in `<= 1 MiB` pieces without loading the
   * entire log into memory.
   */
  replayDeltaLogSegment(
    prevSeq: bigint,
    prevHash: Uint8Array,
    segmentBytes: Uint8Array,
    tolerant: boolean = false,
  ): DeltaLogSegmentResult {
    return this.replayDeltaLogSegmentFlags(
      prevSeq,
      prevHash,
      segmentBytes,
      tolerant ? 1 : 0,
    );
  }

  /**
   * Verifies and replays a `DeltaLog` (`0x0E`) into this handle.
   *
   * Always performs a complete verify-only pass across the entire log (checking
   * header integrity, `expectedBase`, every frame's chain hash and inner CRDT
   * encoding, torn-tail rules, and `expectedHead`) BEFORE joining any record
   * into live state. Complete frames exceeding `MAX_DELTALOG_RECORD_BYTES`
   * always fail closed with `WasmErrorCode.ResourceLimit` (never misclassified
   * as torn tails). During apply, `ResourceLimit` automatically retries with
   * smaller frame-aligned segments down to one frame per call, throwing
   * `DeltaLogPartialReplayError` with the exact reached head if a single frame
   * still exhausts WASM heap after partial progress.
   */
  replayDeltaLog(
    logBytes: Uint8Array,
    options?: DeltaLogReplayOptions,
  ): DeltaLogReplayResult {
    const tolerant = options?.tolerant === true;
    const expectedHead = options?.expectedHead;
    const expectedBase = options?.expectedBase;
    if (expectedHead !== undefined) {
      assertU64(expectedHead.seq, "expectedHead.seq");
      assertHash32(expectedHead.chainHash, "expectedHead.chainHash");
    }
    if (expectedBase !== undefined) {
      assertU64(expectedBase.epoch, "expectedBase.epoch");
      assertHash32(expectedBase.digest, "expectedBase.digest");
    }

    if (!this.rt.capabilities.storage) {
      this.rt.call(
        OP.DeltaLogReplay,
        this.handle,
        0,
        (tolerant ? 1 : 0) | 2,
        0n,
        0n,
        "replayDeltaLog",
      );
    }

    if (logBytes.byteLength < DELTA_LOG_HEADER_LEN) {
      const len = this.rt.stageInput(logBytes);
      this.rt.call(
        OP.DeltaLogReplay,
        this.handle,
        len,
        (tolerant ? 1 : 0) | 2,
        0n,
        0n,
        "replayDeltaLog",
      );
      throw new DeltaCrdtError(WasmErrorCode.WireDecode, "replayDeltaLog");
    }

    // 1. Verify the 55-byte DeltaLog header without mutating live state.
    const headerSlice = logBytes.subarray(0, DELTA_LOG_HEADER_LEN);
    const hdrLen = this.rt.stageInput(headerSlice);
    this.rt.call(
      OP.DeltaLogReplay,
      this.handle,
      hdrLen,
      2,
      0n,
      0n,
      "replayDeltaLog(header)",
    );
    const genesisHead = decodeReplayHeadResult(this.rt.copyResult()).head;
    const meta = parseDeltaLogHeaderMeta(headerSlice);

    if (
      expectedBase !== undefined &&
      (meta.baseEpoch !== expectedBase.epoch ||
        !bytesEqual(meta.baseDigest, expectedBase.digest))
    ) {
      throw new DeltaCrdtError(
        WasmErrorCode.WireDecode,
        "replayDeltaLog: base snapshot anchor mismatch",
      );
    }

    const maxSegPayload = MAX_INPUT_BYTES - 32;
    const view = new DataView(
      logBytes.buffer,
      logBytes.byteOffset,
      logBytes.byteLength,
    );

    const runFramesAdaptive = (
      startHead: DeltaLogHead,
      frames: ReadonlyArray<{ readonly start: number; readonly end: number }>,
      verifyOnly: boolean,
      onProgress?: (res: DeltaLogSegmentResult) => void,
    ): DeltaLogHead => {
      const flags = verifyOnly ? 2 : 0;
      const exec = (
        curHead: DeltaLogHead,
        lo: number,
        hi: number,
      ): DeltaLogHead => {
        const segBytes = logBytes.subarray(
          frames[lo]!.start,
          frames[hi - 1]!.end,
        );
        try {
          const res = this.replayDeltaLogSegmentFlags(
            curHead.seq,
            curHead.chainHash,
            segBytes,
            flags,
          );
          onProgress?.(res);
          return res.head;
        } catch (err) {
          if (
            err instanceof DeltaCrdtError &&
            err.code === WasmErrorCode.ResourceLimit &&
            hi - lo > 1
          ) {
            const mid = lo + Math.floor((hi - lo) / 2);
            const leftHead = exec(curHead, lo, mid);
            return exec(leftHead, mid, hi);
          }
          throw err;
        }
      };
      return exec(startHead, 0, frames.length);
    };

    // 2. Pass 1: Verify the complete log before joining any record.
    let verifyHead = genesisHead;
    const verifiedFrames: Array<{ readonly start: number; readonly end: number }> = [];
    let discardedTailBytes = 0;
    let pos = DELTA_LOG_HEADER_LEN;

    while (pos < logBytes.byteLength) {
      const segStart = pos;
      const batch: Array<{ readonly start: number; readonly end: number }> = [];
      let hitTail = false;
      let hitOversized = false;

      while (pos < logBytes.byteLength) {
        const rem = logBytes.byteLength - pos;
        if (rem < DELTA_LOG_FRAME_HEADER_LEN) {
          hitTail = true;
          break;
        }
        const magic = logBytes[pos]!;
        if (magic !== 0xd1) {
          hitTail = true;
          break;
        }
        const deltaLen = view.getUint32(pos + 9, true);
        if (deltaLen > MAX_DELTALOG_RECORD_BYTES) {
          hitOversized = true;
          break;
        }
        const frameLen =
          DELTA_LOG_FRAME_HEADER_LEN + deltaLen + DELTA_LOG_FRAME_TRAILER_LEN;
        if (pos + frameLen > logBytes.byteLength) {
          hitTail = true;
          break;
        }
        if (batch.length > 0 && pos + frameLen - segStart > maxSegPayload) {
          break;
        }
        batch.push({ start: pos, end: pos + frameLen });
        pos += frameLen;
      }

      if (batch.length > 0) {
        verifyHead = runFramesAdaptive(verifyHead, batch, true);
        for (const f of batch) {
          verifiedFrames.push(f);
        }
      }

      if (hitOversized) {
        // Pass the 21-byte header so WASM validates seq + hdr_check (WireDecode
        // on corrupt length bit) before rejecting delta_len > max_record_bytes
        // with ResourceLimit in BOTH strict and tolerant modes.
        const hdrOnly = logBytes.subarray(pos, pos + DELTA_LOG_FRAME_HEADER_LEN);
        this.replayDeltaLogSegmentFlags(
          verifyHead.seq,
          verifyHead.chainHash,
          hdrOnly,
          (tolerant ? 1 : 0) | 2,
        );
        throw new DeltaCrdtError(
          WasmErrorCode.ResourceLimit,
          "replayDeltaLog: frame exceeds maximum WASM record size",
        );
      }

      if (hitTail) {
        const tailRem = logBytes.byteLength - pos;
        const probeSlice = logBytes.subarray(
          pos,
          pos + Math.min(tailRem, DELTA_LOG_FRAME_HEADER_LEN),
        );
        const tailRes = this.replayDeltaLogSegmentFlags(
          verifyHead.seq,
          verifyHead.chainHash,
          probeSlice,
          (tolerant ? 1 : 0) | 2,
        );
        verifyHead = tailRes.head;
        discardedTailBytes =
          tailRes.discardedTailBytes === probeSlice.byteLength
            ? tailRem
            : tailRes.discardedTailBytes;
        break;
      }
    }

    // 3. Verify external head anchor before applying any record.
    if (
      expectedHead !== undefined &&
      (verifyHead.seq !== expectedHead.seq ||
        !bytesEqual(verifyHead.chainHash, expectedHead.chainHash))
    ) {
      throw new DeltaCrdtError(
        WasmErrorCode.WireDecode,
        "replayDeltaLog: head anchor mismatch",
      );
    }

    if (verifiedFrames.length === 0) {
      return {
        appliedRecords: 0,
        head: verifyHead,
        discardedTailBytes,
        baseEpoch: meta.baseEpoch,
        baseDigest: meta.baseDigest,
      };
    }

    // 4. Pass 2: Apply all verified frames in bounded segments with adaptive halving.
    let applyHead = genesisHead;
    let totalApplied = 0;
    let idx = 0;
    try {
      while (idx < verifiedFrames.length) {
        const segStart = verifiedFrames[idx]!.start;
        const batch: Array<{ readonly start: number; readonly end: number }> = [];
        while (idx < verifiedFrames.length) {
          const f = verifiedFrames[idx]!;
          if (batch.length > 0 && f.end - segStart > maxSegPayload) {
            break;
          }
          batch.push(f);
          idx++;
        }
        applyHead = runFramesAdaptive(applyHead, batch, false, (res) => {
          applyHead = res.head;
          totalApplied += res.appliedRecords;
        });
      }
    } catch (err) {
      if (
        err instanceof DeltaCrdtError &&
        err.code === WasmErrorCode.ResourceLimit &&
        totalApplied > 0
      ) {
        throw new DeltaLogPartialReplayError("replayDeltaLog", {
          appliedRecords: totalApplied,
          head: applyHead,
          discardedTailBytes: 0,
          baseEpoch: meta.baseEpoch,
          baseDigest: meta.baseDigest,
        });
      }
      throw err;
    }

    if (
      totalApplied !== verifiedFrames.length ||
      applyHead.seq !== verifyHead.seq ||
      !bytesEqual(applyHead.chainHash, verifyHead.chainHash)
    ) {
      throw new DeltaCrdtError(
        WasmErrorCode.WireDecode,
        "replayDeltaLog: applied head diverged from verified head",
      );
    }

    return {
      appliedRecords: totalApplied,
      head: applyHead,
      discardedTailBytes,
      baseEpoch: meta.baseEpoch,
      baseDigest: meta.baseDigest,
    };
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
  readonly wireTag = WireTag.AwOrSet;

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
  readonly wireTag = WireTag.MvRegister;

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
  readonly wireTag = WireTag.LwwMap;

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
  readonly wireTag = WireTag.Fugue;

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

/**
 * Per-document 2-round causal-stability tracker for {@link DocMapHandle}.
 * Requires the `doc` capability (included in the full WASM artifact).
 */
export class DocStabilityTrackerHandle {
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
   * Records a `DocStabilityReport` received from authenticated `sender`.
   * Paths absent from `localDoc` are ignored so a peer cannot fill the
   * 4,096-path tracker cap with junk paths and starve GC.
   */
  observe(
    sender: bigint,
    reportWire: Uint8Array,
    localDoc: DocMapHandle,
  ): boolean {
    const from = assertU64(sender, "sender");
    const len = this.#rt.stageInput(reportWire, MAX_DIGEST_BYTES);
    return (
      this.#rt.call(
        OP.DocStabilityObserve,
        this.#handle,
        len,
        localDoc.rawHandle,
        from,
        0n,
        "docStabilityObserve",
      ) === 1
    );
  }

  free(): void {
    this.#rt.call(OP.Free, this.#handle, 0, 0, 0n, 0n, "free");
  }
}

/**
 * Nested composable CRDT document container combining LWW scalars, add-wins
 * sets, FugueMax text sequences, and recursive maps under bounded UTF-8 paths.
 * Requires the `doc` capability (included in the full WASM artifact).
 */
export class DocMapHandle extends BaseCrdtHandle {
  readonly wireTag = WireTag.DocMap;

  putLww(
    replica: bigint,
    path: readonly string[],
    value: Uint8Array | string,
    timestamp: bigint,
  ): Uint8Array {
    const rep = assertU64(replica, "replica");
    const ts = assertU64(timestamp, "timestamp");
    const valBytes =
      typeof value === "string" ? encodeUtf8Strict(value, "value") : value;
    const len = this.rt.stageInput(encodeStagedPath(path, valBytes));
    this.rt.call(OP.DocPutLww, this.handle, len, 0, rep, ts, "putLww");
    return this.rt.copyResult();
  }

  getLww(path: readonly string[]): Uint8Array | undefined {
    const len = this.rt.stageInput(encodeStagedPath(path));
    const rc = this.rt.call(OP.DocGetLww, this.handle, len, 0, 0n, 0n, "getLww");
    if (rc === 0) {
      return undefined;
    }
    return this.rt.copyResult();
  }

  getLwwText(path: readonly string[]): string | undefined {
    const raw = this.getLww(path);
    return raw === undefined ? undefined : TEXT_DECODER.decode(raw);
  }

  setInsert(
    replica: bigint,
    path: readonly string[],
    element: string,
  ): Uint8Array {
    const rep = assertU64(replica, "replica");
    const elemBytes = encodeUtf8Strict(element, "element");
    const len = this.rt.stageInput(encodeStagedPath(path, elemBytes));
    this.rt.call(OP.DocSetInsert, this.handle, len, 0, rep, 0n, "setInsert");
    return this.rt.copyResult();
  }

  setRemove(path: readonly string[], element: string): Uint8Array {
    const elemBytes = encodeUtf8Strict(element, "element");
    const len = this.rt.stageInput(encodeStagedPath(path, elemBytes));
    this.rt.call(OP.DocSetRemove, this.handle, len, 0, 0n, 0n, "setRemove");
    return this.rt.copyResult();
  }

  setElements(path: readonly string[]): string[] {
    const len = this.rt.stageInput(encodeStagedPath(path));
    this.rt.call(
      OP.DocSetElements,
      this.handle,
      len,
      0,
      0n,
      0n,
      "setElements",
    );
    return decodeStringList(this.rt.copyResult());
  }

  textInsert(
    replica: bigint,
    path: readonly string[],
    index: number,
    text: string,
  ): Uint8Array {
    const rep = assertU64(replica, "replica");
    const idx = assertU32(index, "index");
    const textBytes = encodeUtf8Strict(text, "text");
    const len = this.rt.stageInput(encodeStagedPath(path, textBytes));
    this.rt.call(
      OP.DocTextInsert,
      this.handle,
      len,
      idx,
      rep,
      0n,
      "textInsert",
    );
    return this.rt.copyResult();
  }

  textDelete(path: readonly string[], index: number): Uint8Array {
    const idx = assertU32(index, "index");
    const len = this.rt.stageInput(encodeStagedPath(path));
    this.rt.call(
      OP.DocTextDelete,
      this.handle,
      len,
      idx,
      0n,
      0n,
      "textDelete",
    );
    return this.rt.copyResult();
  }

  textString(path: readonly string[]): string | undefined {
    const len = this.rt.stageInput(encodeStagedPath(path));
    const rc = this.rt.call(
      OP.DocTextString,
      this.handle,
      len,
      0,
      0n,
      0n,
      "textString",
    );
    if (rc === 0) {
      return undefined;
    }
    return TEXT_DECODER.decode(this.rt.copyResult());
  }

  removePath(path: readonly string[]): Uint8Array {
    const len = this.rt.stageInput(encodeStagedPath(path));
    this.rt.call(
      OP.DocRemovePath,
      this.handle,
      len,
      0,
      0n,
      0n,
      "removePath",
    );
    return this.rt.copyResult();
  }

  liveKeys(): string[][] {
    this.rt.call(OP.DocLiveKeys, this.handle, 0, 0, 0n, 0n, "liveKeys");
    return decodePathList(this.rt.copyResult());
  }

  textNodeCount(): number {
    return this.rt.call(
      OP.FugueNodeCount,
      this.handle,
      0,
      0,
      0n,
      0n,
      "textNodeCount",
    );
  }

  stabilityReport(replica: bigint): Uint8Array {
    const rep = assertU64(replica, "replica");
    this.rt.call(
      OP.DocStabilityReport,
      this.handle,
      0,
      0,
      rep,
      0n,
      "docStabilityReport",
    );
    return this.rt.copyResult();
  }

  compactTombstones(tracker: DocStabilityTrackerHandle): Uint8Array {
    this.rt.call(
      OP.DocCompact,
      this.handle,
      tracker.rawHandle,
      0,
      0n,
      0n,
      "docCompactTombstones",
    );
    return this.rt.copyResult();
  }
}

/**
 * O(1) incremental `DeltaLog` (`0x0E`) appender backed by WASM SHA-256 chain
 * hashing. Each {@link append} hashes only the new frame against the running
 * `(seq, chainHash)` head, so logs can grow past 1 MiB without re-hashing
 * earlier records and replay seamlessly via {@link BaseCrdtHandle.replayDeltaLog}.
 */
export class DeltaLogAppender {
  readonly #rt: DeltaCrdtRuntime;
  readonly #payloadTag: CrdtWireTag;
  readonly #baseEpoch: bigint;
  readonly #baseDigest: Uint8Array;
  readonly #headerBytes: Uint8Array;
  readonly #chunks: Uint8Array[];
  #seq: bigint;
  #chainHash: Uint8Array;
  #totalBytes: number;

  private constructor(
    rt: DeltaCrdtRuntime,
    payloadTag: CrdtWireTag,
    baseEpoch: bigint,
    baseDigest: Uint8Array,
    headerBytes: Uint8Array,
    genesisHash: Uint8Array,
  ) {
    this.#rt = rt;
    this.#payloadTag = payloadTag;
    this.#baseEpoch = baseEpoch;
    this.#baseDigest = baseDigest;
    this.#headerBytes = headerBytes;
    this.#chunks = [headerBytes];
    this.#seq = 0n;
    this.#chainHash = genesisHash;
    this.#totalBytes = headerBytes.byteLength;
  }

  static create(
    rt: DeltaCrdtRuntime,
    payloadTag: CrdtWireTag,
    baseEpoch: bigint = 0n,
    baseDigest?: Uint8Array,
  ): DeltaLogAppender {
    const tag = assertCrdtWireTag(payloadTag);
    const epoch = assertU64(baseEpoch, "baseEpoch");
    let digestCopy: Uint8Array;
    if (baseDigest !== undefined) {
      assertHash32(baseDigest, "baseDigest");
      digestCopy = baseDigest.slice();
      rt.stageInput(digestCopy);
    } else {
      digestCopy = new Uint8Array(32);
    }
    rt.call(
      OP.DeltaLogInit,
      0,
      tag,
      baseDigest !== undefined ? 32 : 0,
      epoch,
      0n,
      "deltaLogInit",
    );
    const res = rt.copyResult();
    if (res.byteLength !== DELTA_LOG_HEADER_LEN + 32) {
      throw new DeltaCrdtError(WasmErrorCode.WireEncode, "deltaLogInit");
    }
    const headerBytes = res.slice(0, DELTA_LOG_HEADER_LEN);
    const genesisHash = res.slice(DELTA_LOG_HEADER_LEN, DELTA_LOG_HEADER_LEN + 32);
    return new DeltaLogAppender(
      rt,
      tag,
      epoch,
      digestCopy,
      headerBytes,
      genesisHash,
    );
  }

  static fromSnapshot(
    rt: DeltaCrdtRuntime,
    snapshotBytes: Uint8Array,
  ): DeltaLogAppender {
    const info = inspectSnapshotHeader(snapshotBytes);
    return DeltaLogAppender.create(rt, info.payloadTag, info.epoch, info.digest);
  }

  get payloadTag(): CrdtWireTag {
    return this.#payloadTag;
  }

  get baseEpoch(): bigint {
    return this.#baseEpoch;
  }

  get baseDigest(): Uint8Array {
    return this.#baseDigest.slice();
  }

  get headerBytes(): Uint8Array {
    return this.#headerBytes.slice();
  }

  get head(): DeltaLogHead {
    return { seq: this.#seq, chainHash: this.#chainHash.slice() };
  }

  get byteLength(): number {
    return this.#totalBytes;
  }

  /**
   * Appends one delta record in O(1) time (hashing only the new frame against
   * the current head) and returns the encoded self-verifying frame bytes.
   */
  append(deltaBytes: Uint8Array): Uint8Array {
    if (deltaBytes.byteLength > MAX_DELTALOG_RECORD_BYTES) {
      throw new DeltaCrdtError(
        WasmErrorCode.ResourceLimit,
        `deltaLogAppend: delta (${deltaBytes.byteLength} B) exceeds maximum WASM record size (${MAX_DELTALOG_RECORD_BYTES} B)`,
      );
    }
    const staged = new Uint8Array(41 + deltaBytes.byteLength);
    const view = new DataView(staged.buffer);
    staged[0] = this.#payloadTag;
    view.setBigUint64(1, this.#seq, true);
    staged.set(this.#chainHash, 9);
    staged.set(deltaBytes, 41);
    const len = this.#rt.stageInput(staged);
    this.#rt.call(OP.DeltaLogAppend, 0, len, 0, 0n, 0n, "deltaLogAppend");
    const res = this.#rt.copyResult();
    if (res.byteLength < 40) {
      throw new DeltaCrdtError(WasmErrorCode.WireEncode, "deltaLogAppend");
    }
    const rview = new DataView(res.buffer, res.byteOffset, res.byteLength);
    const newSeq = rview.getBigUint64(0, true);
    const newHash = res.slice(8, 40);
    const frame = res.slice(40);
    this.#seq = newSeq;
    this.#chainHash = newHash;
    this.#chunks.push(frame);
    this.#totalBytes += frame.byteLength;
    return frame.slice();
  }

  /**
   * Checks whether this log's running `(seq, chainHash)` matches an external
   * out-of-band anchor.
   */
  verifyAgainst(expectedHead: DeltaLogHead): boolean {
    if (expectedHead.chainHash.byteLength !== 32) {
      return false;
    }
    return (
      this.#seq === expectedHead.seq &&
      bytesEqual(this.#chainHash, expectedHead.chainHash)
    );
  }

  /** Materializes the complete `DeltaLog` (`0x0E`) byte stream. */
  toBytes(): Uint8Array {
    return concatBytes(this.#chunks);
  }
}

interface QueuedSliceFrame {
  readonly buckets: readonly number[];
  readonly part: bigint;
  readonly moreBatches: boolean;
  readonly moreParts: boolean;
  readonly digestBytes: Uint8Array;
}

function sliceFrameOverhead(
  buckets: readonly number[],
  seqOrPart: bigint,
  payloadLen: number,
): number {
  let n =
    42 +
    ulebLen(seqOrPart) +
    ulebLen(BigInt(buckets.length)) +
    ulebLen(BigInt(payloadLen));
  for (const b of buckets) {
    n += ulebLen(BigInt(b));
  }
  return n;
}

function deltaChunkOverhead(seq: bigint, payloadLen: number): number {
  return 9 + ulebLen(seq) + ulebLen(BigInt(payloadLen));
}

function splitSliceForWire(
  target: BaseCrdtHandle,
  depth: number,
  buckets: readonly number[],
  maxChunkBytes: number,
  ackSeq: bigint | null,
): QueuedSliceFrame[] {
  const rawBatches: Array<{ buckets: number[]; enc: Uint8Array }> = [];
  const stack: Array<[number, number]> = [[0, buckets.length]];
  while (stack.length > 0) {
    const [lo, hi] = stack.pop()!;
    const sub = buckets.slice(lo, hi);
    const enc = target.digestBuckets(depth, sub);
    const seqOrPart = rawBatches.length === 0 ? (ackSeq ?? 0n) : 0n;
    const fits =
      sliceFrameOverhead(sub, seqOrPart, enc.byteLength) + enc.byteLength <=
      maxChunkBytes;
    if (fits || sub.length === 1) {
      rawBatches.push({ buckets: sub, enc });
    } else {
      const mid = lo + Math.floor((hi - lo) / 2);
      stack.push([mid, hi]);
      stack.push([lo, mid]);
    }
  }

  const queue: QueuedSliceFrame[] = [];
  for (let bIdx = 0; bIdx < rawBatches.length; bIdx++) {
    const batch = rawBatches[bIdx]!;
    const moreBatches = bIdx + 1 < rawBatches.length;
    const firstSeqOrPart = queue.length === 0 ? (ackSeq ?? 0n) : 0n;
    const fitsSingle =
      sliceFrameOverhead(batch.buckets, firstSeqOrPart, batch.enc.byteLength) +
        batch.enc.byteLength <=
      maxChunkBytes;
    if (fitsSingle) {
      queue.push({
        buckets: batch.buckets,
        part: 0n,
        moreBatches,
        moreParts: false,
        digestBytes: batch.enc,
      });
      continue;
    }
    let offset = 0;
    let part = 0n;
    while (offset < batch.enc.byteLength) {
      const seqOrPart = queue.length === 0 ? (ackSeq ?? 0n) : part;
      const overhead = sliceFrameOverhead(
        batch.buckets,
        seqOrPart,
        maxChunkBytes,
      );
      if (overhead >= maxChunkBytes) {
        throw new RangeError(
          `maxChunkBytes (${maxChunkBytes}) too small for slice header overhead (${overhead})`,
        );
      }
      const cap = Math.min(maxChunkBytes - overhead, MAX_INPUT_BYTES);
      const nextOffset = Math.min(offset + cap, batch.enc.byteLength);
      queue.push({
        buckets: batch.buckets,
        part,
        moreBatches,
        moreParts: nextOffset < batch.enc.byteLength,
        digestBytes: batch.enc.slice(offset, nextOffset),
      });
      offset = nextOffset;
      part += 1n;
    }
  }
  return queue;
}

/**
 * Runs a unidirectional `SyncFrame` (`0x09`) anti-entropy session from
 * `source` to `target`, speaking bit-identical `DCRD` v1 wire frames:
 * - 1-RTT `Hello` → `InSync` fast path when Merkle roots match.
 * - 4-ary level-by-level `Probe` descent using full level-order Merkle trees.
 * - On full builds (`capabilities.syncSlice`), bucket-scoped `RequestSlice`,
 *   multi-frame `DigestSlice`, bounded `DeltaChunk`, and `Ack`-slice
 *   continuation (with `PullSlice` when a slice spans multiple frames).
 * - On compact builds (`!capabilities.syncSlice`), cleanly falls back to
 *   `digest()` + `deltaSinceChunk()` after `Hello` / `Probe`.
 */
function expandToLeaves(
  nodes: readonly number[],
  level: number,
  depth: number,
): number[] {
  if (level >= depth) {
    return [...nodes];
  }
  const shift = depth - level;
  const fanout = 1 << shift;
  const out: number[] = [];
  for (const pos of nodes) {
    const base = pos << shift;
    for (let c = 0; c < fanout; c++) {
      out.push(base + c);
    }
  }
  return out;
}

export function syncHandles<H extends BaseCrdtHandle>(
  source: H,
  target: H,
  options?: SyncOptions,
): SyncResult {
  if (source.wireTag !== target.wireTag) {
    throw new RangeError("syncHandles requires handles of the same CRDT type");
  }
  const depth = assertDepth(options?.depth ?? DEFAULT_MERKLE_DEPTH);
  const sourceMaxChunkBytes = assertU32(
    options?.maxChunkBytes ?? 512 * 1024,
    "maxChunkBytes",
  );
  if (
    sourceMaxChunkBytes < MIN_SYNC_CHUNK_BYTES ||
    sourceMaxChunkBytes > MAX_SYNC_CHUNK_BYTES
  ) {
    throw new RangeError(
      `maxChunkBytes must be in [${MIN_SYNC_CHUNK_BYTES}, ${MAX_SYNC_CHUNK_BYTES}]`,
    );
  }
  const targetMaxChunkBytes = assertU32(
    options?.targetMaxChunkBytes ?? sourceMaxChunkBytes,
    "targetMaxChunkBytes",
  );
  if (
    targetMaxChunkBytes < MIN_SYNC_CHUNK_BYTES ||
    targetMaxChunkBytes > MAX_SYNC_CHUNK_BYTES
  ) {
    throw new RangeError(
      `targetMaxChunkBytes must be in [${MIN_SYNC_CHUNK_BYTES}, ${MAX_SYNC_CHUNK_BYTES}]`,
    );
  }
  const agreedMaxChunkBytes = Math.min(sourceMaxChunkBytes, targetMaxChunkBytes);

  const wireTag = source.wireTag;
  const usedBucketSlices =
    source.runtime.capabilities.syncSlice &&
    target.runtime.capabilities.syncSlice;

  let frames = 0;
  let wireBytes = 0;
  let negotiationRounds = 0;
  let sliceFrames = 0;
  let deltaChunks = 0;
  const probeLevels: number[] = [];

  const emit = (
    direction: "source->target" | "target->source",
    frame: SyncFrame,
  ): SyncFrame => {
    const encoded = SyncFrameCodec.encode(frame);
    if (encoded.byteLength > agreedMaxChunkBytes) {
      throw new DeltaCrdtError(
        WasmErrorCode.ResourceLimit,
        `syncHandles: encoded frame (${encoded.byteLength} B) exceeds agreed maxChunkBytes (${agreedMaxChunkBytes} B)`,
      );
    }
    frames++;
    wireBytes += encoded.byteLength;
    options?.onFrame?.(direction, encoded);
    return SyncFrameCodec.decode(encoded);
  };

  const sourceTree = source.merkleDigest(depth);
  let targetTree = target.merkleDigest(depth);

  // 1. Hello -> InSync fast path
  negotiationRounds = 1;
  emit("source->target", {
    kind: "hello",
    target: wireTag,
    depth,
    rootHash: sourceTree.rootHash,
    maxChunkBytes: sourceMaxChunkBytes,
  });

  if (bytesEqual(sourceTree.rootHash, targetTree.rootHash)) {
    emit("target->source", {
      kind: "inSync",
      target: wireTag,
      rootHash: targetTree.rootHash,
    });
    return {
      inSync: true,
      usedBucketSlices,
      agreedMaxChunkBytes,
      frames,
      wireBytes,
      negotiationRounds,
      sliceFrames,
      deltaChunks,
      probeLevels,
    };
  }

  // 2. 4-ary Probe descent (exact parity with native SyncSession)
  let level = Math.min(PROBE_STRIDE, depth);
  let candidates = Array.from({ length: 1 << level }, (_, i) => i);
  let senderIsTarget = true;
  let firstProbe = true;
  let needRequestSlice = false;
  let diffBuckets: number[] = [];

  for (;;) {
    const senderTree = senderIsTarget ? targetTree : sourceTree;
    const receiverTree = senderIsTarget ? sourceTree : targetTree;
    const entries: Array<readonly [number, Uint8Array]> = candidates.map(
      (pos) => [pos, nodeAtLevel(senderTree, level, pos)],
    );
    const probeFrame: SyncFrame = firstProbe
      ? {
          kind: "probe",
          target: wireTag,
          level,
          entries,
          maxChunkBytes: agreedMaxChunkBytes,
        }
      : {
          kind: "probe",
          target: wireTag,
          level,
          entries,
        };
    if (!firstProbe && SyncFrameCodec.encode(probeFrame).byteLength > agreedMaxChunkBytes) {
      // Probe would exceed agreedMaxChunkBytes: expand current candidates to
      // leaf buckets so every frame stays strictly within agreedMaxChunkBytes.
      diffBuckets = expandToLeaves(candidates, level, depth);
      needRequestSlice = !senderIsTarget;
      break;
    }
    firstProbe = false;
    probeLevels.push(level);
    emit(senderIsTarget ? "target->source" : "source->target", probeFrame);

    const diffs: number[] = [];
    for (const [pos, hash] of entries) {
      if (!bytesEqual(nodeAtLevel(receiverTree, level, pos), hash)) {
        diffs.push(pos);
      }
    }
    negotiationRounds++;
    if (level === depth) {
      diffBuckets = diffs;
      needRequestSlice = senderIsTarget;
      break;
    }
    const nextLevel = Math.min(level + PROBE_STRIDE, depth);
    const stride = nextLevel - level;
    const fanout = 1 << stride;
    const nextCandidates: number[] = [];
    for (const parent of diffs) {
      const base = parent << stride;
      for (let c = 0; c < fanout; c++) {
        nextCandidates.push(base + c);
      }
    }
    level = nextLevel;
    candidates = nextCandidates;
    senderIsTarget = !senderIsTarget;
  }

  if (diffBuckets.length === 0) {
    throw new DeltaCrdtError(
      WasmErrorCode.WireDecode,
      "syncHandles: differing roots with zero differing leaves",
    );
  }

  // 3. Slice exchange + chunked transfer
  if (usedBucketSlices) {
    // If Responder sent the final leaf-level Probe (or Initiator fell back
    // from an oversized Probe), Initiator sends RequestSlice.
    if (needRequestSlice) {
      emit("source->target", {
        kind: "requestSlice",
        target: wireTag,
        depth,
        buckets: diffBuckets,
      });
    }

    const initialQueue = splitSliceForWire(
      target,
      depth,
      diffBuckets,
      agreedMaxChunkBytes,
      null,
    );
    for (let i = 0; i < initialQueue.length; i++) {
      const q = initialQueue[i]!;
      sliceFrames++;
      emit("target->source", {
        kind: "digestSlice",
        target: wireTag,
        depth,
        rootHash: targetTree.rootHash,
        moreBatches: q.moreBatches,
        moreParts: q.moreParts,
        part: q.part,
        buckets: q.buckets,
        digestBytes: q.digestBytes,
      });
      if (q.moreParts || q.moreBatches) {
        emit("source->target", {
          kind: "pullSlice",
          target: wireTag,
          nextPart: q.moreParts ? q.part + 1n : 0n,
          rootHash: sourceTree.rootHash,
        });
      }
    }

    let activeBuckets = diffBuckets;
    let activeSlice =
      initialQueue.length === 1
        ? initialQueue[0]!.digestBytes
        : target.digestBuckets(depth, activeBuckets);

    let seq = 1n;
    for (;;) {
      const overhead = deltaChunkOverhead(seq, agreedMaxChunkBytes);
      let budget = Math.max(1, agreedMaxChunkBytes - overhead);
      let chunk = source.deltaSinceBuckets(
        depth,
        activeBuckets,
        activeSlice,
        budget,
      );
      while (
        deltaChunkOverhead(seq, chunk.delta.byteLength) +
          chunk.delta.byteLength >
          agreedMaxChunkBytes &&
        budget > 1
      ) {
        budget = Math.max(1, Math.floor(budget / 2));
        chunk = source.deltaSinceBuckets(
          depth,
          activeBuckets,
          activeSlice,
          budget,
        );
      }

      deltaChunks++;
      emit("source->target", {
        kind: "deltaChunk",
        target: wireTag,
        seq,
        complete: chunk.complete,
        deltaBytes: chunk.delta,
      });

      const beforeLeaves = targetTree.leafHashes;
      target.applyDelta(chunk.delta);
      targetTree = target.merkleDigest(depth);

      if (chunk.complete) {
        emit("target->source", {
          kind: "ack",
          target: wireTag,
          seq,
          rootHash: targetTree.rootHash,
          slice: null,
        });
        break;
      }

      const touchedBuckets: number[] = [];
      for (let b = 0; b < beforeLeaves.length; b++) {
        if (!bytesEqual(beforeLeaves[b]!, targetTree.leafHashes[b]!)) {
          touchedBuckets.push(b);
        }
      }
      if (touchedBuckets.length === 0) {
        throw new DeltaCrdtError(
          WasmErrorCode.WireDecode,
          "syncHandles: non-final DeltaChunk made no progress",
        );
      }

      const ackQueue = splitSliceForWire(
        target,
        depth,
        touchedBuckets,
        agreedMaxChunkBytes,
        seq,
      );
      const firstAck = ackQueue[0]!;
      sliceFrames++;
      emit("target->source", {
        kind: "ack",
        target: wireTag,
        seq,
        rootHash: targetTree.rootHash,
        slice: {
          depth,
          moreBatches: firstAck.moreBatches,
          moreParts: firstAck.moreParts,
          buckets: firstAck.buckets,
          digestBytes: firstAck.digestBytes,
        },
      });
      if (firstAck.moreParts || firstAck.moreBatches) {
        emit("source->target", {
          kind: "pullSlice",
          target: wireTag,
          nextPart: firstAck.moreParts ? 1n : 0n,
          rootHash: sourceTree.rootHash,
        });
      }
      for (let i = 1; i < ackQueue.length; i++) {
        const q = ackQueue[i]!;
        sliceFrames++;
        emit("target->source", {
          kind: "digestSlice",
          target: wireTag,
          depth,
          rootHash: targetTree.rootHash,
          moreBatches: q.moreBatches,
          moreParts: q.moreParts,
          part: q.part,
          buckets: q.buckets,
          digestBytes: q.digestBytes,
        });
        if (q.moreParts || q.moreBatches) {
          emit("source->target", {
            kind: "pullSlice",
            target: wireTag,
            nextPart: q.moreParts ? q.part + 1n : 0n,
            rootHash: sourceTree.rootHash,
          });
        }
      }

      // Recompute remaining differing buckets for the next bounded delta call.
      const remaining: number[] = [];
      for (let b = 0; b < sourceTree.leafHashes.length; b++) {
        if (!bytesEqual(sourceTree.leafHashes[b]!, targetTree.leafHashes[b]!)) {
          remaining.push(b);
        }
      }
      if (remaining.length === 0) {
        break;
      }
      activeBuckets = remaining;
      activeSlice =
        ackQueue.length === 1 &&
        remaining.length === touchedBuckets.length &&
        remaining.every((b, idx) => b === touchedBuckets[idx])
          ? firstAck.digestBytes
          : target.digestBuckets(depth, remaining);
      seq += 1n;
    }
  } else {
    // Compact artifact fallback: full digest + deltaSinceChunk transfer.
    let seq = 1n;
    for (;;) {
      const peerDigest = target.digest();
      const overhead = deltaChunkOverhead(seq, agreedMaxChunkBytes);
      let budget = Math.max(1, agreedMaxChunkBytes - overhead);
      let chunk = source.deltaSinceChunk(peerDigest, budget);
      while (
        deltaChunkOverhead(seq, chunk.delta.byteLength) +
          chunk.delta.byteLength >
          agreedMaxChunkBytes &&
        budget > 1
      ) {
        budget = Math.max(1, Math.floor(budget / 2));
        chunk = source.deltaSinceChunk(peerDigest, budget);
      }

      deltaChunks++;
      emit("source->target", {
        kind: "deltaChunk",
        target: wireTag,
        seq,
        complete: chunk.complete,
        deltaBytes: chunk.delta,
      });

      target.applyDelta(chunk.delta);
      targetTree = target.merkleDigest(depth);
      emit("target->source", {
        kind: "ack",
        target: wireTag,
        seq,
        rootHash: targetTree.rootHash,
        slice: null,
      });
      if (chunk.complete) {
        break;
      }
      seq += 1n;
    }
  }

  return {
    inSync: false,
    usedBucketSlices,
    agreedMaxChunkBytes,
    frames,
    wireBytes,
    negotiationRounds,
    sliceFrames,
    deltaChunks,
    probeLevels,
  };
}
