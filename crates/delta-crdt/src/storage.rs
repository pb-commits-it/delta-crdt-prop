//! Deterministic header-bound [`Snapshot`] (`0x0D`) and frame-verified
//! hash-chained [`DeltaLog`] (`0x0E`) offline storage codecs.
//!
//! # Integrity & Trust Model
//!
//! Unkeyed SHA-256 digests provide **integrity against accidental corruption;
//! tamper-evidence only relative to an externally stored anchor**
//! ([`Snapshot::digest`] with [`Snapshot::verify_digest`], and [`DeltaLog::head`]
//! with [`DeltaLog::verify_against`]). Without an external anchor, an attacker
//! with write access to storage can truncate a log at a frame boundary or
//! replace the entire file with a freshly hashed valid log.
//!
//! # Crash Recovery & Segment Replay
//!
//! - [`DeltaLog::decode_with_limits`] fails closed on any truncation, corruption,
//!   sequence gap, or bound violation.
//! - [`DeltaLog::decode_prefix_tolerant`] verifies the 55-byte log header and
//!   every 21-byte frame header (`frame_hdr_check`) fail-closed before checking
//!   whether the frame body/trailer runs past EOF, so a corrupted `delta_len`
//!   field can never silently discard committed frames as a torn tail.
//! - [`DeltaLog::decode_segment`] verifies and replays arbitrary-length logs in
//!   bounded segments starting from a verified head `(seq, prev_hash)`,
//!   mirroring [`DeltaLog::encode_next_frame`].
//! - [`DeltaLog::decode_salvage`] explicitly returns the verified prefix plus
//!   a typed error for callers holding an out-of-band anchor who need to inspect
//!   an out-of-order torn write or zero-filled tail.
//! - [`DeltaLog::replay_into`] and [`DeltaLogSegment::replay_into`] decode all
//!   records before joining any into the target CRDT, keeping replay atomic
//!   against malformed inner delta payloads.

use alloc::vec::Vec;
use core::fmt;

use crate::JoinSemilattice;
use crate::hash::sha256_parts;
use crate::wire::{
    MAX_WIRE_BYTES, WIRE_MAGIC, WIRE_VERSION, WireDecode, WireEncode, WireError, WireReader,
    WireTag, WireWriter,
};

/// Borrowed parts returned by [`Snapshot::verify_slice`].
pub type VerifiedSnapshotSlice<'a> = (WireTag, u64, [u8; 32], &'a [u8]);
/// Summary `(record_count, discarded_tail_bytes)` returned by [`DeltaLog::visit_segment`].
pub type SegmentVisitSummary = (usize, usize);
type FrameVisitor<'a> = &'a mut dyn FnMut(u64, &[u8; 32], &[u8]) -> Result<(), StorageError>;

const SNAP_DOMAIN: &[u8; 12] = b"DCRD-SNAP-V1";
const LOG_GEN_DOMAIN: &[u8; 15] = b"DCRD-LOG-V1-GEN";
const LOG_HDR_DOMAIN: &[u8; 15] = b"DCRD-LOG-V1-HDR";
const LOG_REC_DOMAIN: &[u8; 15] = b"DCRD-LOG-V1-REC";

/// Magic byte starting every [`DeltaLog`] record frame.
pub const DELTA_LOG_FRAME_MAGIC: u8 = 0xD1;
/// Fixed byte length of a [`Snapshot`] header preceding the raw CRDT payload.
pub const SNAPSHOT_HEADER_LEN: usize = 51;
/// Fixed byte length of a self-verifying [`DeltaLog`] file header.
pub const DELTA_LOG_HEADER_LEN: usize = 55;
/// Fixed byte length of a self-verifying [`DeltaLog`] frame header.
pub const DELTA_LOG_FRAME_HEADER_LEN: usize = 21;
/// Fixed byte length of a [`DeltaLog`] frame trailing SHA-256 chain hash.
pub const DELTA_LOG_FRAME_TRAILER_LEN: usize = 32;

/// Resource limits enforced fail-closed during snapshot and delta-log decoding
/// and appending.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageLimits {
    /// Maximum snapshot payload size in bytes (default: [`MAX_WIRE_BYTES`], 16 MiB).
    pub max_snapshot_bytes: usize,
    /// Maximum total encoded delta-log size in bytes (default: [`MAX_WIRE_BYTES`], 16 MiB).
    pub max_log_bytes: usize,
    /// Maximum number of records in one delta log (default: `65_536`).
    pub max_log_records: usize,
    /// Maximum byte length of a single delta record payload (default: `1 MiB`).
    pub max_record_bytes: usize,
}

impl Default for StorageLimits {
    fn default() -> Self {
        Self {
            max_snapshot_bytes: MAX_WIRE_BYTES,
            max_log_bytes: MAX_WIRE_BYTES,
            max_log_records: 65_536,
            max_record_bytes: 1024 * 1024,
        }
    }
}

/// Fail-closed errors returned by [`Snapshot`] and [`DeltaLog`] codecs.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageError {
    /// Underlying wire codec error.
    Wire(WireError),
    /// Payload tag byte does not identify a supported CRDT state type.
    UnsupportedPayloadTag(u8),
    /// Payload tag did not match the expected CRDT type.
    TagMismatch {
        /// Expected CRDT wire tag.
        expected: WireTag,
        /// Raw tag byte encountered.
        found: u8,
    },
    /// SHA-256 snapshot digest, header check, frame header check, or chain hash failed.
    ChecksumMismatch,
    /// Delta log base `(epoch, digest)` did not match the supplied snapshot.
    BaseMismatch,
    /// Verified log head sequence did not match the external anchor.
    HeadMismatch {
        /// Expected anchored sequence number.
        expected_seq: u64,
        /// Observed sequence number in the log.
        found_seq: u64,
    },
    /// Epoch or sequence number overflowed `u64::MAX`.
    EpochOverflow,
    /// Frame sequence number did not equal `prev_seq + 1`.
    SequenceMismatch {
        /// Expected next sequence number.
        expected: u64,
        /// Sequence number found in the frame header.
        found: u64,
    },
    /// Record count exceeded [`StorageLimits::max_log_records`].
    RecordLimitExceeded {
        /// Configured maximum record count.
        max: usize,
    },
    /// Payload or log byte length exceeded configured [`StorageLimits`].
    SizeLimitExceeded {
        /// Observed byte length.
        len: usize,
        /// Configured maximum byte length.
        max: usize,
    },
    /// Frame did not begin with [`DELTA_LOG_FRAME_MAGIC`] (`0xD1`).
    InvalidFrameMagic(u8),
}

impl From<WireError> for StorageError {
    fn from(err: WireError) -> Self {
        Self::Wire(err)
    }
}

impl fmt::Display for StorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Wire(e) => e.fmt(f),
            Self::UnsupportedPayloadTag(tag) => {
                write!(f, "unsupported CRDT storage payload tag {tag:#x}")
            }
            Self::TagMismatch { expected, found } => write!(
                f,
                "storage payload tag mismatch: expected {:#x}, found {found:#x}",
                *expected as u8
            ),
            Self::ChecksumMismatch => f.write_str("storage SHA-256 integrity check failed"),
            Self::BaseMismatch => f.write_str("delta log base does not match snapshot"),
            Self::HeadMismatch {
                expected_seq,
                found_seq,
            } => write!(
                f,
                "delta log head mismatch: expected seq {expected_seq}, found {found_seq}"
            ),
            Self::EpochOverflow => f.write_str("storage epoch or sequence overflow"),
            Self::SequenceMismatch { expected, found } => write!(
                f,
                "delta log sequence mismatch: expected {expected}, found {found}"
            ),
            Self::RecordLimitExceeded { max } => {
                write!(f, "delta log record count exceeds limit {max}")
            }
            Self::SizeLimitExceeded { len, max } => {
                write!(f, "storage payload length {len} exceeds limit {max}")
            }
            Self::InvalidFrameMagic(magic) => {
                write!(f, "invalid delta log frame magic {magic:#x}")
            }
        }
    }
}

impl core::error::Error for StorageError {}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn read_frame_header(r: &mut WireReader<'_>) -> Result<(u64, u32, [u8; 8]), WireError> {
    let seq = r.read_u64_le()?;
    let delta_len = r.read_u32_le()?;
    let hdr_check = r.read_fixed_8()?;
    Ok((seq, delta_len, hdr_check))
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn read_storage_meta(r: &mut WireReader<'_>) -> Result<(WireTag, u64, [u8; 32]), StorageError> {
    let payload_tag = parse_state_tag(r.read_u8()?)?;
    let epoch = r.read_u64_le()?;
    let digest = r.read_fixed_32()?;
    Ok((payload_tag, epoch, digest))
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn parse_state_tag(raw: u8) -> Result<WireTag, StorageError> {
    let tag = WireTag::from_u8(raw).map_err(|_| StorageError::UnsupportedPayloadTag(raw))?;
    if !tag.is_crdt_state() {
        return Err(StorageError::UnsupportedPayloadTag(raw));
    }
    Ok(tag)
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn validate_payload_wire_header(payload: &[u8], expected: WireTag) -> Result<(), StorageError> {
    if payload.len() < 6 {
        return Err(StorageError::Wire(WireError::UnexpectedEof));
    }
    if payload[0..4] != WIRE_MAGIC {
        return Err(StorageError::Wire(WireError::InvalidMagic));
    }
    if payload[4] != WIRE_VERSION {
        return Err(StorageError::Wire(WireError::UnsupportedVersion(
            payload[4],
        )));
    }
    let found = payload[5];
    if found != expected as u8 {
        return Err(StorageError::TagMismatch { expected, found });
    }
    Ok(())
}

/// Computes the normative header+payload SHA-256 digest of a [`Snapshot`]:
/// `SHA256(b"DCRD-SNAP-V1" || [payload_tag] || epoch.to_le_bytes() || payload)`.
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn snapshot_digest(payload_tag: WireTag, epoch: u64, payload: &[u8]) -> [u8; 32] {
    sha256_parts(&[
        SNAP_DOMAIN,
        &[payload_tag as u8],
        &epoch.to_le_bytes(),
        payload,
    ])
}

/// Deterministic header-bound SHA-256 integrity-checked CRDT checkpoint
/// (`WireTag::Snapshot = 0x0D`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
    payload_tag: WireTag,
    epoch: u64,
    digest: [u8; 32],
    payload: Vec<u8>,
}

impl Snapshot {
    /// Captures a deterministic integrity-checked snapshot of `value` at `epoch`.
    pub fn capture<T: WireEncode>(epoch: u64, value: &T) -> Result<Self, StorageError> {
        if !T::WIRE_TAG.is_crdt_state() {
            return Err(StorageError::UnsupportedPayloadTag(T::WIRE_TAG as u8));
        }
        let payload = value.encode_to_vec()?;
        let digest = snapshot_digest(T::WIRE_TAG, epoch, &payload);
        Ok(Self {
            payload_tag: T::WIRE_TAG,
            epoch,
            digest,
            payload,
        })
    }

    /// Patches a pre-reserved 51-byte [`Snapshot`] header at the front of `out`
    /// (where `out[51..]` already holds the full `DCRD` CRDT payload) in place
    /// with zero payload copy.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn finalize_in_place(
        payload_tag: WireTag,
        epoch: u64,
        mut out: Vec<u8>,
    ) -> Result<Vec<u8>, StorageError> {
        if !payload_tag.is_crdt_state() {
            return Err(StorageError::UnsupportedPayloadTag(payload_tag as u8));
        }
        if out.len() < SNAPSHOT_HEADER_LEN {
            return Err(StorageError::Wire(WireError::UnexpectedEof));
        }
        let payload_len = out.len() - SNAPSHOT_HEADER_LEN;
        let payload_len_u32 =
            u32::try_from(payload_len).map_err(|_| StorageError::SizeLimitExceeded {
                len: payload_len,
                max: MAX_WIRE_BYTES,
            })?;
        let digest = snapshot_digest(payload_tag, epoch, &out[SNAPSHOT_HEADER_LEN..]);
        out[0..4].copy_from_slice(&WIRE_MAGIC);
        out[4] = WIRE_VERSION;
        out[5] = WireTag::Snapshot as u8;
        out[6] = payload_tag as u8;
        out[7..15].copy_from_slice(&epoch.to_le_bytes());
        out[15..47].copy_from_slice(&digest);
        out[47..51].copy_from_slice(&payload_len_u32.to_le_bytes());
        Ok(out)
    }

    /// Encodes a [`Snapshot`] directly into a single buffer without copying the
    /// CRDT payload twice, using `write_body` to serialize the payload body.
    pub fn encode_in_place_with<F>(
        payload_tag: WireTag,
        epoch: u64,
        write_body: F,
    ) -> Result<Vec<u8>, StorageError>
    where
        F: FnOnce(&mut WireWriter) -> Result<(), WireError>,
    {
        if !payload_tag.is_crdt_state() {
            return Err(StorageError::UnsupportedPayloadTag(payload_tag as u8));
        }
        let mut w = WireWriter::new();
        w.write_raw_bytes(&[0u8; SNAPSHOT_HEADER_LEN])?;
        w.write_header(payload_tag)?;
        write_body(&mut w)?;
        Self::finalize_in_place(payload_tag, epoch, w.into_bytes())
    }

    /// Encodes `value` directly as a [`Snapshot`] in a single buffer without a
    /// duplicate payload copy.
    pub fn encode_in_place<T: WireEncode>(epoch: u64, value: &T) -> Result<Vec<u8>, StorageError> {
        Self::encode_in_place_with(T::WIRE_TAG, epoch, |w| value.encode_body(w))
    }

    /// Verifies a [`Snapshot`] slice fail-closed under `limits` without copying
    /// the inner CRDT payload, returning `(payload_tag, epoch, digest, payload)`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn verify_slice<'a>(
        bytes: &'a [u8],
        limits: &StorageLimits,
    ) -> Result<VerifiedSnapshotSlice<'a>, StorageError> {
        let mut r = WireReader::begin(bytes, WireTag::Snapshot)?;
        let (payload_tag, epoch, digest) = read_storage_meta(&mut r)?;
        let payload_len = r.read_u32_le()? as usize;
        let max_snap = limits.max_snapshot_bytes.min(MAX_WIRE_BYTES);
        if payload_len > max_snap {
            return Err(StorageError::SizeLimitExceeded {
                len: payload_len,
                max: max_snap,
            });
        }
        let payload = r.read_raw_bytes(payload_len)?;
        r.finish()?;
        let computed = snapshot_digest(payload_tag, epoch, payload);
        if computed != digest {
            return Err(StorageError::ChecksumMismatch);
        }
        validate_payload_wire_header(payload, payload_tag)?;
        Ok((payload_tag, epoch, digest, payload))
    }

    /// Decodes and verifies a [`Snapshot`] fail-closed under `limits`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn decode_with_limits(bytes: &[u8], limits: &StorageLimits) -> Result<Self, StorageError> {
        let (payload_tag, epoch, digest, payload) = Self::verify_slice(bytes, limits)?;
        Ok(Self {
            payload_tag,
            epoch,
            digest,
            payload: payload.to_vec(),
        })
    }

    /// Restores the typed CRDT state from this verified snapshot.
    pub fn restore<T: WireDecode>(&self) -> Result<T, StorageError> {
        if T::WIRE_TAG != self.payload_tag {
            return Err(StorageError::TagMismatch {
                expected: T::WIRE_TAG,
                found: self.payload_tag as u8,
            });
        }
        Ok(T::decode_from_slice(&self.payload)?)
    }

    /// Returns the CRDT state wire tag stored in this snapshot.
    pub const fn payload_tag(&self) -> WireTag {
        self.payload_tag
    }

    /// Returns the monotonic checkpoint epoch.
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns the header+payload SHA-256 anchor digest.
    pub const fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Returns the verified raw CRDT wire payload slice.
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    /// Verifies this snapshot against an externally stored 32-byte anchor digest.
    pub fn verify_digest(&self, expected: &[u8; 32]) -> Result<(), StorageError> {
        if &self.digest == expected {
            Ok(())
        } else {
            Err(StorageError::ChecksumMismatch)
        }
    }
}

impl WireEncode for Snapshot {
    const WIRE_TAG: WireTag = WireTag::Snapshot;

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError> {
        let len_u32 = u32::try_from(self.payload.len()).map_err(|_| WireError::PayloadTooLarge)?;
        w.write_u8(self.payload_tag as u8)?;
        w.write_u64_le(self.epoch)?;
        w.write_raw_bytes(&self.digest)?;
        w.write_u32_le(len_u32)?;
        w.write_raw_bytes(&self.payload)
    }
}

impl WireDecode for Snapshot {
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let raw_tag = r.read_u8()?;
        let payload_tag = WireTag::from_u8(raw_tag)?;
        if !payload_tag.is_crdt_state() {
            return Err(WireError::InvalidData);
        }
        let epoch = r.read_u64_le()?;
        let digest = r.read_fixed_32()?;
        let payload_len = r.read_u32_le()? as usize;
        if payload_len > MAX_WIRE_BYTES {
            return Err(WireError::PayloadTooLarge);
        }
        let payload = r.read_raw_bytes(payload_len)?;
        if snapshot_digest(payload_tag, epoch, payload) != digest {
            return Err(WireError::InvalidData);
        }
        if validate_payload_wire_header(payload, payload_tag).is_err() {
            return Err(WireError::InvalidData);
        }
        Ok(Self {
            payload_tag,
            epoch,
            digest,
            payload: payload.to_vec(),
        })
    }
}

/// Verified 55-byte header of a [`DeltaLog`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaLogHeader {
    /// CRDT wire tag for every delta record in this log.
    pub payload_tag: WireTag,
    /// Base snapshot epoch this log chains from.
    pub base_epoch: u64,
    /// Base snapshot anchor digest (`[0u8; 32]` for a genesis log without a base snapshot).
    pub base_digest: [u8; 32],
    /// Genesis chain hash `h0` (`header_check == h0[..8]`).
    pub genesis_hash: [u8; 32],
}

/// One verified append-only record inside a [`DeltaLog`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaLogRecord {
    /// 1-based strictly sequential record index.
    pub seq: u64,
    /// Canonical `DCRD` v1 CRDT delta payload bytes.
    pub delta_bytes: Vec<u8>,
    /// Cumulative SHA-256 chain hash after this record.
    pub chain_hash: [u8; 32],
}

/// Result of crash-safe prefix-tolerant [`DeltaLog::decode_prefix_tolerant`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaLogRecovery {
    /// Verified log prefix up to the last complete valid record.
    pub log: DeltaLog,
    /// Number of incomplete torn-tail bytes discarded (`0` when cleanly terminated).
    pub discarded_tail_bytes: usize,
}

/// Result of decoding a contiguous raw segment of [`DeltaLog`] frames starting
/// from an already-verified head `(prev_seq, prev_hash)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaLogSegment {
    /// CRDT wire tag for every record in this segment.
    pub payload_tag: WireTag,
    /// Verified records decoded from the segment.
    pub records: Vec<DeltaLogRecord>,
    /// Resulting verified head `(seq, chain_hash)` after the last record.
    pub head: (u64, [u8; 32]),
    /// Trailing incomplete frame bytes discarded when decoded in tolerant mode.
    pub discarded_tail_bytes: usize,
}

impl DeltaLogSegment {
    /// Decodes all records in this segment before joining any into `target`,
    /// returning the count of applied records.
    ///
    /// If any record contains a malformed CRDT delta payload, `target` is left
    /// completely unchanged.
    pub fn replay_into<T: JoinSemilattice + WireDecode>(
        &self,
        target: &mut T,
    ) -> Result<usize, StorageError> {
        if T::WIRE_TAG != self.payload_tag {
            return Err(StorageError::TagMismatch {
                expected: T::WIRE_TAG,
                found: self.payload_tag as u8,
            });
        }
        let mut decoded = Vec::with_capacity(self.records.len());
        for rec in &self.records {
            decoded.push(T::decode_from_slice(&rec.delta_bytes)?);
        }
        for delta in &decoded {
            target.join(delta);
        }
        Ok(decoded.len())
    }
}

/// Result of [`DeltaLog::decode_salvage`], returning the verified record prefix
/// together with any typed corruption error encountered at the tail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaLogSalvage {
    /// Verified prefix of records decoded prior to the first error.
    pub log: DeltaLog,
    /// Error that stopped decoding, or `None` if the entire log was valid.
    pub error: Option<StorageError>,
    /// Byte offset inside the input where `error` occurred, if any.
    pub corrupted_offset: Option<usize>,
}

/// Computes the normative genesis chain hash `h0`:
/// `SHA256(b"DCRD-LOG-V1-GEN" || [payload_tag] || base_epoch.to_le_bytes() || base_digest)`.
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn delta_log_genesis_hash(
    payload_tag: WireTag,
    base_epoch: u64,
    base_digest: [u8; 32],
) -> [u8; 32] {
    sha256_parts(&[
        LOG_GEN_DOMAIN,
        &[payload_tag as u8],
        &base_epoch.to_le_bytes(),
        &base_digest,
    ])
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn compute_frame_header_check(
    payload_tag: WireTag,
    prev_hash: &[u8; 32],
    seq: u64,
    delta_len: u32,
) -> [u8; 8] {
    let full = sha256_parts(&[
        LOG_HDR_DOMAIN,
        &[DELTA_LOG_FRAME_MAGIC, payload_tag as u8],
        prev_hash,
        &seq.to_le_bytes(),
        &delta_len.to_le_bytes(),
    ]);
    let mut out = [0u8; 8];
    out.copy_from_slice(&full[..8]);
    out
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn compute_frame_chain_hash(
    payload_tag: WireTag,
    prev_hash: &[u8; 32],
    seq: u64,
    delta_len: u32,
    delta_bytes: &[u8],
) -> [u8; 32] {
    sha256_parts(&[
        LOG_REC_DOMAIN,
        prev_hash,
        &seq.to_le_bytes(),
        &[payload_tag as u8],
        &delta_len.to_le_bytes(),
        delta_bytes,
    ])
}

/// Append-only header- and frame-header-verified SHA-256 hash-chained CRDT
/// delta log (`WireTag::DeltaLog = 0x0E`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaLog {
    payload_tag: WireTag,
    base_epoch: u64,
    base_digest: [u8; 32],
    genesis_hash: [u8; 32],
    records: Vec<DeltaLogRecord>,
}

impl DeltaLog {
    /// Creates an empty delta log anchored to `(payload_tag, base_epoch, base_digest)`.
    pub fn new(
        payload_tag: WireTag,
        base_epoch: u64,
        base_digest: [u8; 32],
    ) -> Result<Self, StorageError> {
        if !payload_tag.is_crdt_state() {
            return Err(StorageError::UnsupportedPayloadTag(payload_tag as u8));
        }
        let genesis_hash = delta_log_genesis_hash(payload_tag, base_epoch, base_digest);
        Ok(Self {
            payload_tag,
            base_epoch,
            base_digest,
            genesis_hash,
            records: Vec::new(),
        })
    }

    /// Creates an empty delta log anchored directly to `snapshot`.
    pub fn from_snapshot(snapshot: &Snapshot) -> Self {
        let genesis_hash =
            delta_log_genesis_hash(snapshot.payload_tag, snapshot.epoch, snapshot.digest);
        Self {
            payload_tag: snapshot.payload_tag,
            base_epoch: snapshot.epoch,
            base_digest: snapshot.digest,
            genesis_hash,
            records: Vec::new(),
        }
    }

    /// Encodes a standalone 55-byte self-verifying log header and returns
    /// `(header_bytes, genesis_hash)` for O(1) incremental log creation.
    pub fn encode_header(
        payload_tag: WireTag,
        base_epoch: u64,
        base_digest: [u8; 32],
    ) -> Result<(Vec<u8>, [u8; 32]), StorageError> {
        if !payload_tag.is_crdt_state() {
            return Err(StorageError::UnsupportedPayloadTag(payload_tag as u8));
        }
        let h0 = delta_log_genesis_hash(payload_tag, base_epoch, base_digest);
        let mut hdr = Vec::with_capacity(DELTA_LOG_HEADER_LEN);
        hdr.extend_from_slice(&WIRE_MAGIC);
        hdr.push(WIRE_VERSION);
        hdr.push(WireTag::DeltaLog as u8);
        hdr.push(payload_tag as u8);
        hdr.extend_from_slice(&base_epoch.to_le_bytes());
        hdr.extend_from_slice(&base_digest);
        hdr.extend_from_slice(&h0[..8]);
        Ok((hdr, h0))
    }

    /// Decodes and verifies the leading 55-byte log header fail-closed.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn decode_header(bytes: &[u8]) -> Result<DeltaLogHeader, StorageError> {
        let mut r = WireReader::begin(bytes, WireTag::DeltaLog)?;
        let (payload_tag, base_epoch, base_digest) = read_storage_meta(&mut r)?;
        let header_check = r.read_fixed_8()?;
        let genesis_hash = delta_log_genesis_hash(payload_tag, base_epoch, base_digest);
        if header_check != genesis_hash[..8] {
            return Err(StorageError::ChecksumMismatch);
        }
        Ok(DeltaLogHeader {
            payload_tag,
            base_epoch,
            base_digest,
            genesis_hash,
        })
    }

    /// Returns the CRDT wire tag for this log.
    pub const fn payload_tag(&self) -> WireTag {
        self.payload_tag
    }

    /// Returns the base snapshot epoch.
    pub const fn base_epoch(&self) -> u64 {
        self.base_epoch
    }

    /// Returns the base snapshot digest.
    pub const fn base_digest(&self) -> [u8; 32] {
        self.base_digest
    }

    /// Returns the genesis chain hash `h0`.
    pub const fn genesis_hash(&self) -> [u8; 32] {
        self.genesis_hash
    }

    /// Returns the verified records slice.
    pub fn records(&self) -> &[DeltaLogRecord] {
        &self.records
    }

    /// Returns the number of records in this log.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Returns `true` if the log has zero records.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Returns the current head anchor `(seq, chain_hash)` (or `(0, h0)` when empty).
    pub fn head(&self) -> (u64, [u8; 32]) {
        match self.records.last() {
            Some(rec) => (rec.seq, rec.chain_hash),
            None => (0, self.genesis_hash),
        }
    }

    /// Verifies this log against an externally stored head anchor `(seq, chain_hash)`.
    pub fn verify_against(&self, expected_head: (u64, [u8; 32])) -> Result<(), StorageError> {
        let (found_seq, found_hash) = self.head();
        if found_seq != expected_head.0 {
            return Err(StorageError::HeadMismatch {
                expected_seq: expected_head.0,
                found_seq,
            });
        }
        if found_hash != expected_head.1 {
            return Err(StorageError::ChecksumMismatch);
        }
        Ok(())
    }

    /// Stateless `O(1)` incremental frame encoder: validates the leading `DCRD`
    /// header of `delta_bytes` against `payload_tag` and produces the next
    /// self-delimiting frame bytes plus `(new_seq, new_chain_hash)`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn encode_next_frame(
        payload_tag: WireTag,
        prev_seq: u64,
        prev_hash: [u8; 32],
        delta_bytes: &[u8],
        limits: &StorageLimits,
    ) -> Result<(u64, [u8; 32], Vec<u8>), StorageError> {
        if !payload_tag.is_crdt_state() {
            return Err(StorageError::UnsupportedPayloadTag(payload_tag as u8));
        }
        if delta_bytes.len() > limits.max_record_bytes {
            return Err(StorageError::SizeLimitExceeded {
                len: delta_bytes.len(),
                max: limits.max_record_bytes,
            });
        }
        validate_payload_wire_header(delta_bytes, payload_tag)?;
        let next_seq = prev_seq.checked_add(1).ok_or(StorageError::EpochOverflow)?;
        let delta_len =
            u32::try_from(delta_bytes.len()).map_err(|_| StorageError::SizeLimitExceeded {
                len: delta_bytes.len(),
                max: limits.max_record_bytes,
            })?;
        let hdr_check = compute_frame_header_check(payload_tag, &prev_hash, next_seq, delta_len);
        let chain_hash =
            compute_frame_chain_hash(payload_tag, &prev_hash, next_seq, delta_len, delta_bytes);

        let total_frame_len = DELTA_LOG_FRAME_HEADER_LEN
            .checked_add(delta_bytes.len())
            .and_then(|n| n.checked_add(DELTA_LOG_FRAME_TRAILER_LEN))
            .ok_or(StorageError::SizeLimitExceeded {
                len: usize::MAX,
                max: limits.max_log_bytes,
            })?;
        let mut frame = Vec::with_capacity(total_frame_len);
        frame.push(DELTA_LOG_FRAME_MAGIC);
        frame.extend_from_slice(&next_seq.to_le_bytes());
        frame.extend_from_slice(&delta_len.to_le_bytes());
        frame.extend_from_slice(&hdr_check);
        frame.extend_from_slice(delta_bytes);
        frame.extend_from_slice(&chain_hash);
        Ok((next_seq, chain_hash, frame))
    }

    /// Encodes and appends a typed CRDT delta, checking `T::WIRE_TAG == self.payload_tag`
    /// and all [`StorageLimits`] before mutating `self`.
    pub fn append_delta<T: WireEncode>(
        &mut self,
        delta: &T,
        limits: &StorageLimits,
    ) -> Result<(u64, [u8; 32]), StorageError> {
        if T::WIRE_TAG != self.payload_tag {
            return Err(StorageError::TagMismatch {
                expected: self.payload_tag,
                found: T::WIRE_TAG as u8,
            });
        }
        if self.records.len() >= limits.max_log_records {
            return Err(StorageError::RecordLimitExceeded {
                max: limits.max_log_records,
            });
        }
        let delta_bytes = delta.encode_to_vec()?;
        let (prev_seq, prev_hash) = self.head();
        let (next_seq, chain_hash, frame) =
            Self::encode_next_frame(self.payload_tag, prev_seq, prev_hash, &delta_bytes, limits)?;
        let new_total = self.encoded_byte_len().checked_add(frame.len()).ok_or(
            StorageError::SizeLimitExceeded {
                len: usize::MAX,
                max: limits.max_log_bytes,
            },
        )?;
        if new_total > limits.max_log_bytes {
            return Err(StorageError::SizeLimitExceeded {
                len: new_total,
                max: limits.max_log_bytes,
            });
        }
        self.records.push(DeltaLogRecord {
            seq: next_seq,
            delta_bytes,
            chain_hash,
        });
        Ok((next_seq, chain_hash))
    }

    fn encoded_byte_len(&self) -> usize {
        let mut total = DELTA_LOG_HEADER_LEN;
        for rec in &self.records {
            total = total.saturating_add(
                DELTA_LOG_FRAME_HEADER_LEN + rec.delta_bytes.len() + DELTA_LOG_FRAME_TRAILER_LEN,
            );
        }
        total
    }

    /// Zero-copy streaming verifier for a contiguous segment of raw `DeltaLog`
    /// frames starting from `*head = (prev_seq, prev_hash)`, updating `*head` in
    /// place and invoking `on_frame` for each verified frame without allocating
    /// `Vec<DeltaLogRecord>`.
    ///
    /// Returns `(record_count, discarded_tail_bytes)`.
    #[allow(clippy::too_many_lines)]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn visit_segment(
        payload_tag: WireTag,
        head: &mut (u64, [u8; 32]),
        segment_bytes: &[u8],
        limits: &StorageLimits,
        tolerant: bool,
        on_frame: FrameVisitor<'_>,
    ) -> Result<SegmentVisitSummary, StorageError> {
        if !payload_tag.is_crdt_state() {
            return Err(StorageError::UnsupportedPayloadTag(payload_tag as u8));
        }
        if segment_bytes.len() > limits.max_log_bytes {
            return Err(StorageError::SizeLimitExceeded {
                len: segment_bytes.len(),
                max: limits.max_log_bytes,
            });
        }
        let mut r = WireReader::new(segment_bytes)?;
        let (mut cur_seq, mut cur_hash) = *head;
        let mut count = 0usize;
        let mut discarded_tail_bytes = 0usize;

        while r.remaining() > 0 {
            let frame_start = r.position();
            let rem = r.remaining();
            if count >= limits.max_log_records {
                return Err(StorageError::RecordLimitExceeded {
                    max: limits.max_log_records,
                });
            }
            let magic = r.read_u8()?;
            if magic != DELTA_LOG_FRAME_MAGIC {
                return Err(StorageError::InvalidFrameMagic(magic));
            }
            if rem < DELTA_LOG_FRAME_HEADER_LEN {
                if tolerant {
                    discarded_tail_bytes = rem;
                    break;
                }
                return Err(StorageError::Wire(WireError::UnexpectedEof));
            }
            let expected_seq = cur_seq.checked_add(1).ok_or(StorageError::EpochOverflow)?;
            let (seq, delta_len_u32, hdr_check) = read_frame_header(&mut r)?;
            if seq != expected_seq {
                return Err(StorageError::SequenceMismatch {
                    expected: expected_seq,
                    found: seq,
                });
            }
            let expected_hdr_check =
                compute_frame_header_check(payload_tag, &cur_hash, seq, delta_len_u32);
            if hdr_check != expected_hdr_check {
                return Err(StorageError::ChecksumMismatch);
            }
            let delta_len = delta_len_u32 as usize;
            if delta_len > limits.max_record_bytes {
                return Err(StorageError::SizeLimitExceeded {
                    len: delta_len,
                    max: limits.max_record_bytes,
                });
            }
            let need_rest = delta_len
                .checked_add(DELTA_LOG_FRAME_TRAILER_LEN)
                .ok_or(StorageError::Wire(WireError::UnexpectedEof))?;
            if r.remaining() < need_rest {
                if tolerant {
                    discarded_tail_bytes = segment_bytes.len() - frame_start;
                    break;
                }
                return Err(StorageError::Wire(WireError::UnexpectedEof));
            }
            let delta_bytes = r.read_raw_bytes(delta_len)?;
            let chain_hash = r.read_fixed_32()?;
            let expected_chain =
                compute_frame_chain_hash(payload_tag, &cur_hash, seq, delta_len_u32, delta_bytes);
            if chain_hash != expected_chain {
                return Err(StorageError::ChecksumMismatch);
            }
            validate_payload_wire_header(delta_bytes, payload_tag)?;
            on_frame(seq, &chain_hash, delta_bytes)?;
            count += 1;
            cur_seq = seq;
            cur_hash = chain_hash;
        }
        *head = (cur_seq, cur_hash);
        Ok((count, discarded_tail_bytes))
    }

    /// Verifies and decodes a contiguous segment of raw `DeltaLog` frames
    /// starting from an already-verified head `(prev_seq, prev_hash)`.
    ///
    /// When `tolerant == false`, any truncation or corruption fails closed.
    /// When `tolerant == true`, only (i) an incomplete `< 21 B` header starting
    /// with `0xD1` or (ii) a frame whose 21-byte header AND `frame_hdr_check`
    /// verified cleanly but whose body/chain hash runs past EOF is classified
    /// as a torn tail.
    pub fn decode_segment(
        payload_tag: WireTag,
        prev_seq: u64,
        prev_hash: [u8; 32],
        segment_bytes: &[u8],
        limits: &StorageLimits,
        tolerant: bool,
    ) -> Result<DeltaLogSegment, StorageError> {
        let mut records = Vec::new();
        let mut head = (prev_seq, prev_hash);
        let (_, discarded_tail_bytes) = Self::visit_segment(
            payload_tag,
            &mut head,
            segment_bytes,
            limits,
            tolerant,
            &mut |seq, chain_hash, delta_bytes| {
                records.push(DeltaLogRecord {
                    seq,
                    delta_bytes: delta_bytes.to_vec(),
                    chain_hash: *chain_hash,
                });
                Ok(())
            },
        )?;
        Ok(DeltaLogSegment {
            payload_tag,
            records,
            head,
            discarded_tail_bytes,
        })
    }

    /// Verifies and decodes a full [`DeltaLog`] (header + frames) in either
    /// strict (`tolerant == false`) or prefix-tolerant (`tolerant == true`) mode.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn decode_internal(
        bytes: &[u8],
        limits: &StorageLimits,
        tolerant: bool,
    ) -> Result<(Self, usize), StorageError> {
        if bytes.len() > limits.max_log_bytes {
            return Err(StorageError::SizeLimitExceeded {
                len: bytes.len(),
                max: limits.max_log_bytes,
            });
        }
        let hdr = Self::decode_header(bytes)?;
        let seg = Self::decode_segment(
            hdr.payload_tag,
            0,
            hdr.genesis_hash,
            &bytes[DELTA_LOG_HEADER_LEN..],
            limits,
            tolerant,
        )?;
        Ok((
            Self {
                payload_tag: hdr.payload_tag,
                base_epoch: hdr.base_epoch,
                base_digest: hdr.base_digest,
                genesis_hash: hdr.genesis_hash,
                records: seg.records,
            },
            seg.discarded_tail_bytes,
        ))
    }

    /// Strict fail-closed decode under `limits`.
    pub fn decode_with_limits(bytes: &[u8], limits: &StorageLimits) -> Result<Self, StorageError> {
        Self::decode_internal(bytes, limits, false).map(|(log, _)| log)
    }

    /// Crash-safe prefix-tolerant decode: recovers valid committed records prior
    /// to an incomplete torn final frame, while failing closed on any header or
    /// frame-header checksum failure or complete-frame tampering.
    pub fn decode_prefix_tolerant(
        bytes: &[u8],
        limits: &StorageLimits,
    ) -> Result<DeltaLogRecovery, StorageError> {
        let (log, discarded_tail_bytes) = Self::decode_internal(bytes, limits, true)?;
        Ok(DeltaLogRecovery {
            log,
            discarded_tail_bytes,
        })
    }

    /// Explicit salvage decoder for out-of-order torn writes or zero-filled tails:
    /// verifies the 55-byte log header fail-closed, then collects all valid
    /// complete records up to the first error, returning the verified prefix
    /// alongside the typed error and byte offset so an anchor-holding caller
    /// can decide how to proceed.
    #[allow(clippy::too_many_lines)]
    pub fn decode_salvage(
        bytes: &[u8],
        limits: &StorageLimits,
    ) -> Result<DeltaLogSalvage, StorageError> {
        if bytes.len() > limits.max_log_bytes {
            return Err(StorageError::SizeLimitExceeded {
                len: bytes.len(),
                max: limits.max_log_bytes,
            });
        }
        let hdr = Self::decode_header(bytes)?;
        let mut records = Vec::new();
        let mut pos = DELTA_LOG_HEADER_LEN;
        let mut cur_seq = 0u64;
        let mut cur_hash = hdr.genesis_hash;
        let mut error: Option<StorageError> = None;
        let mut corrupted_offset: Option<usize> = None;

        while pos < bytes.len() {
            if records.len() >= limits.max_log_records {
                error = Some(StorageError::RecordLimitExceeded {
                    max: limits.max_log_records,
                });
                corrupted_offset = Some(pos);
                break;
            }
            let rem = bytes.len() - pos;
            if bytes[pos] != DELTA_LOG_FRAME_MAGIC {
                error = Some(StorageError::InvalidFrameMagic(bytes[pos]));
                corrupted_offset = Some(pos);
                break;
            }
            if rem < DELTA_LOG_FRAME_HEADER_LEN {
                error = Some(StorageError::Wire(WireError::UnexpectedEof));
                corrupted_offset = Some(pos);
                break;
            }
            let Some(expected_seq) = cur_seq.checked_add(1) else {
                error = Some(StorageError::EpochOverflow);
                corrupted_offset = Some(pos);
                break;
            };
            let seq = u64::from_le_bytes([
                bytes[pos + 1],
                bytes[pos + 2],
                bytes[pos + 3],
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
                bytes[pos + 8],
            ]);
            if seq != expected_seq {
                error = Some(StorageError::SequenceMismatch {
                    expected: expected_seq,
                    found: seq,
                });
                corrupted_offset = Some(pos);
                break;
            }
            let delta_len_u32 = u32::from_le_bytes([
                bytes[pos + 9],
                bytes[pos + 10],
                bytes[pos + 11],
                bytes[pos + 12],
            ]);
            let mut hdr_check = [0u8; 8];
            hdr_check.copy_from_slice(&bytes[pos + 13..pos + 21]);
            if hdr_check
                != compute_frame_header_check(hdr.payload_tag, &cur_hash, seq, delta_len_u32)
            {
                error = Some(StorageError::ChecksumMismatch);
                corrupted_offset = Some(pos);
                break;
            }
            let delta_len = delta_len_u32 as usize;
            if delta_len > limits.max_record_bytes {
                error = Some(StorageError::SizeLimitExceeded {
                    len: delta_len,
                    max: limits.max_record_bytes,
                });
                corrupted_offset = Some(pos);
                break;
            }
            let Some(frame_total) = DELTA_LOG_FRAME_HEADER_LEN
                .checked_add(delta_len)
                .and_then(|n| n.checked_add(DELTA_LOG_FRAME_TRAILER_LEN))
            else {
                error = Some(StorageError::Wire(WireError::UnexpectedEof));
                corrupted_offset = Some(pos);
                break;
            };
            if rem < frame_total {
                error = Some(StorageError::Wire(WireError::UnexpectedEof));
                corrupted_offset = Some(pos);
                break;
            }
            let body_start = pos + DELTA_LOG_FRAME_HEADER_LEN;
            let body_end = body_start + delta_len;
            let delta_bytes = &bytes[body_start..body_end];
            let mut chain_hash = [0u8; 32];
            chain_hash.copy_from_slice(&bytes[body_end..body_end + 32]);
            if chain_hash
                != compute_frame_chain_hash(
                    hdr.payload_tag,
                    &cur_hash,
                    seq,
                    delta_len_u32,
                    delta_bytes,
                )
            {
                error = Some(StorageError::ChecksumMismatch);
                corrupted_offset = Some(pos);
                break;
            }
            if let Err(e) = validate_payload_wire_header(delta_bytes, hdr.payload_tag) {
                error = Some(e);
                corrupted_offset = Some(pos);
                break;
            }
            records.push(DeltaLogRecord {
                seq,
                delta_bytes: delta_bytes.to_vec(),
                chain_hash,
            });
            cur_seq = seq;
            cur_hash = chain_hash;
            pos += frame_total;
        }

        Ok(DeltaLogSalvage {
            log: Self {
                payload_tag: hdr.payload_tag,
                base_epoch: hdr.base_epoch,
                base_digest: hdr.base_digest,
                genesis_hash: hdr.genesis_hash,
                records,
            },
            error,
            corrupted_offset,
        })
    }

    /// Replays all records into `target`, decoding every record BEFORE joining
    /// any so a malformed delta payload leaves `target` untouched.
    pub fn replay_into<T: JoinSemilattice + WireDecode>(
        &self,
        target: &mut T,
    ) -> Result<usize, StorageError> {
        if T::WIRE_TAG != self.payload_tag {
            return Err(StorageError::TagMismatch {
                expected: T::WIRE_TAG,
                found: self.payload_tag as u8,
            });
        }
        let mut decoded = Vec::with_capacity(self.records.len());
        for rec in &self.records {
            decoded.push(T::decode_from_slice(&rec.delta_bytes)?);
        }
        for delta in &decoded {
            target.join(delta);
        }
        Ok(decoded.len())
    }

    /// Compacts `base` + `log` into a new checkpoint [`Snapshot`] at `base.epoch() + 1`.
    pub fn compact_checkpoint<T: JoinSemilattice + WireDecode + WireEncode>(
        base: &Snapshot,
        log: &Self,
    ) -> Result<Snapshot, StorageError> {
        if base.payload_tag != log.payload_tag {
            return Err(StorageError::TagMismatch {
                expected: base.payload_tag,
                found: log.payload_tag as u8,
            });
        }
        if base.epoch != log.base_epoch || base.digest != log.base_digest {
            return Err(StorageError::BaseMismatch);
        }
        let next_epoch = base
            .epoch
            .checked_add(1)
            .ok_or(StorageError::EpochOverflow)?;
        let mut state: T = base.restore()?;
        let _ = log.replay_into(&mut state)?;
        Snapshot::capture(next_epoch, &state)
    }
}

impl WireEncode for DeltaLog {
    const WIRE_TAG: WireTag = WireTag::DeltaLog;

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError> {
        w.write_u8(self.payload_tag as u8)?;
        w.write_u64_le(self.base_epoch)?;
        w.write_raw_bytes(&self.base_digest)?;
        w.write_raw_bytes(&self.genesis_hash[..8])?;

        let mut prev_hash = self.genesis_hash;
        for rec in &self.records {
            let delta_len =
                u32::try_from(rec.delta_bytes.len()).map_err(|_| WireError::PayloadTooLarge)?;
            let hdr_check =
                compute_frame_header_check(self.payload_tag, &prev_hash, rec.seq, delta_len);
            w.write_u8(DELTA_LOG_FRAME_MAGIC)?;
            w.write_u64_le(rec.seq)?;
            w.write_u32_le(delta_len)?;
            w.write_raw_bytes(&hdr_check)?;
            w.write_raw_bytes(&rec.delta_bytes)?;
            w.write_raw_bytes(&rec.chain_hash)?;
            prev_hash = rec.chain_hash;
        }
        Ok(())
    }
}

impl WireDecode for DeltaLog {
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let raw_tag = r.read_u8()?;
        let payload_tag = WireTag::from_u8(raw_tag)?;
        if !payload_tag.is_crdt_state() {
            return Err(WireError::InvalidData);
        }
        let base_epoch = r.read_u64_le()?;
        let base_digest = r.read_fixed_32()?;
        let header_check = r.read_fixed_8()?;
        let genesis_hash = delta_log_genesis_hash(payload_tag, base_epoch, base_digest);
        if header_check != genesis_hash[..8] {
            return Err(WireError::InvalidData);
        }
        let rest = r.read_raw_bytes(r.remaining())?;
        let limits = StorageLimits::default();
        let seg = Self::decode_segment(payload_tag, 0, genesis_hash, rest, &limits, false)
            .map_err(|e| match e {
                StorageError::Wire(we) => we,
                StorageError::SizeLimitExceeded { .. } => WireError::PayloadTooLarge,
                StorageError::RecordLimitExceeded { .. } => WireError::CollectionTooLarge,
                _ => WireError::InvalidData,
            })?;
        Ok(Self {
            payload_tag,
            base_epoch,
            base_digest,
            genesis_hash,
            records: seg.records,
        })
    }
}
