//! Bounded canonical binary wire codec (`DCRD` v1, unsigned LEB128).

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::dot::Dot;

/// Four-byte magic prefix for all `delta-crdt` binary wire messages.
pub const WIRE_MAGIC: [u8; 4] = *b"DCRD";
/// Current binary wire format version.
pub const WIRE_VERSION: u8 = 0x01;
/// Maximum permitted total wire message size in bytes (16 MiB).
pub const MAX_WIRE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum permitted item count for any single decoded collection.
pub const MAX_COLLECTION_LEN: usize = 1_000_000;
/// Maximum permitted length for any decoded byte/string payload (1 MiB).
pub const MAX_STRING_BYTES: usize = 1_048_576;

/// Type tag identifying the payload encoded after the 5-byte `DCRD`+version header.
#[repr(u8)]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireTag {
    /// Interval-set [`crate::CausalContext`].
    CausalContext = 0x01,
    /// Add-Wins Observed-Remove Set.
    AwOrSet = 0x02,
    /// Multi-Value Register.
    MvRegister = 0x03,
    /// Causal Last-Writer-Wins Map.
    LwwMap = 0x04,
    /// `FugueMax` sequence CRDT.
    Fugue = 0x05,
    /// Compact digest for causal dot-store CRDTs.
    CausalDigest = 0x06,
    /// Compact digest for Fugue sequence CRDTs.
    FugueDigest = 0x07,
    /// Peer causal-stability gossip report.
    StabilityReport = 0x08,
    /// Anti-entropy Merkle/digest negotiation and chunked delta transfer frame.
    SyncFrame = 0x09,
    /// Nested composable CRDT document container.
    DocMap = 0x0A,
    /// Compact synchronization digest for [`crate::DocMap`].
    DocDigest = 0x0B,
    /// Authenticated per-replica causal-stability gossip report for [`crate::DocMap`].
    DocStabilityReport = 0x0C,
    /// Deterministic header-bound SHA-256 integrity-checked CRDT checkpoint.
    Snapshot = 0x0D,
    /// Append-only header- and frame-header-verified SHA-256 hash-chained delta log.
    DeltaLog = 0x0E,
}

impl WireTag {
    /// Decodes a raw tag byte, failing closed with [`WireError::InvalidData`] on
    /// unknown values.
    pub const fn from_u8(raw: u8) -> Result<Self, WireError> {
        match raw {
            0x01 => Ok(Self::CausalContext),
            0x02 => Ok(Self::AwOrSet),
            0x03 => Ok(Self::MvRegister),
            0x04 => Ok(Self::LwwMap),
            0x05 => Ok(Self::Fugue),
            0x06 => Ok(Self::CausalDigest),
            0x07 => Ok(Self::FugueDigest),
            0x08 => Ok(Self::StabilityReport),
            0x09 => Ok(Self::SyncFrame),
            0x0A => Ok(Self::DocMap),
            0x0B => Ok(Self::DocDigest),
            0x0C => Ok(Self::DocStabilityReport),
            0x0D => Ok(Self::Snapshot),
            0x0E => Ok(Self::DeltaLog),
            _ => Err(WireError::InvalidData),
        }
    }

    /// Returns `true` iff this tag identifies a top-level CRDT state/delta payload.
    pub const fn is_crdt_state(self) -> bool {
        matches!(
            self,
            Self::AwOrSet | Self::MvRegister | Self::LwwMap | Self::Fugue | Self::DocMap
        )
    }
}

/// Fail-closed errors returned when encoding or decoding wire messages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireError {
    /// Header did not begin with [`WIRE_MAGIC`].
    InvalidMagic,
    /// Header version byte is not supported.
    UnsupportedVersion(u8),
    /// Header type tag did not match the expected type.
    UnexpectedTag {
        /// Expected tag byte.
        expected: u8,
        /// Tag byte found in the stream.
        found: u8,
    },
    /// Input ended before the expected value was complete.
    UnexpectedEof,
    /// Unsigned LEB128 varint used non-minimal overlong encoding.
    NonCanonicalVarint,
    /// Unsigned LEB128 varint exceeded 64 bits.
    VarintOverflow,
    /// Wire message or byte/string field exceeded its safety bound.
    PayloadTooLarge,
    /// Decoded collection count exceeded [`MAX_COLLECTION_LEN`].
    CollectionTooLarge,
    /// String payload was not valid UTF-8.
    InvalidUtf8,
    /// Unconsumed trailing bytes remained after decoding.
    TrailingBytes,
    /// Decoded data violated structural or causal invariants.
    InvalidData,
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => f.write_str("invalid wire magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported wire version {v}"),
            Self::UnexpectedTag { expected, found } => {
                write!(
                    f,
                    "unexpected wire tag: expected {expected:#x}, found {found:#x}"
                )
            }
            Self::UnexpectedEof => f.write_str("unexpected end of wire input"),
            Self::NonCanonicalVarint => f.write_str("non-canonical LEB128 varint"),
            Self::VarintOverflow => f.write_str("LEB128 varint overflow"),
            Self::PayloadTooLarge => f.write_str("wire payload exceeds size limit"),
            Self::CollectionTooLarge => f.write_str("wire collection exceeds length limit"),
            Self::InvalidUtf8 => f.write_str("invalid UTF-8 in wire payload"),
            Self::TrailingBytes => f.write_str("trailing bytes after wire payload"),
            Self::InvalidData => f.write_str("wire payload violates CRDT invariants"),
        }
    }
}

impl core::error::Error for WireError {}

/// Bounded binary encoder writing canonical unsigned LEB128 wire messages.
#[derive(Debug, Default)]
pub struct WireWriter {
    buf: Vec<u8>,
}

impl WireWriter {
    /// Creates an empty wire writer.
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Consumes the writer and returns the encoded byte vector.
    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn ensure_capacity(&self, extra: usize) -> Result<(), WireError> {
        let new_len = self
            .buf
            .len()
            .checked_add(extra)
            .ok_or(WireError::PayloadTooLarge)?;
        if new_len > MAX_WIRE_BYTES {
            return Err(WireError::PayloadTooLarge);
        }
        Ok(())
    }

    /// Creates a wire writer and writes the 6-byte `DCRD` v1 header with `tag`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn begin(tag: WireTag) -> Result<Self, WireError> {
        let mut w = Self::new();
        w.write_header(tag)?;
        Ok(w)
    }

    /// Writes the 6-byte `DCRD` v1 header with `tag`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn write_header(&mut self, tag: WireTag) -> Result<(), WireError> {
        self.write_raw_bytes(&[
            WIRE_MAGIC[0],
            WIRE_MAGIC[1],
            WIRE_MAGIC[2],
            WIRE_MAGIC[3],
            WIRE_VERSION,
            tag as u8,
        ])
    }

    /// Writes raw bytes without a length prefix, enforcing [`MAX_WIRE_BYTES`].
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn write_raw_bytes(&mut self, bytes: &[u8]) -> Result<(), WireError> {
        self.ensure_capacity(bytes.len())?;
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    /// Writes a fixed-width little-endian `u32`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn write_u32_le(&mut self, v: u32) -> Result<(), WireError> {
        self.write_raw_bytes(&v.to_le_bytes())
    }

    /// Writes a fixed-width little-endian `u64`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn write_u64_le(&mut self, v: u64) -> Result<(), WireError> {
        self.write_raw_bytes(&v.to_le_bytes())
    }

    /// Writes a single byte.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn write_u8(&mut self, v: u8) -> Result<(), WireError> {
        self.ensure_capacity(1)?;
        self.buf.push(v);
        Ok(())
    }

    /// Writes `v` using minimal canonical unsigned LEB128.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn write_u64(&mut self, mut v: u64) -> Result<(), WireError> {
        loop {
            let byte = (v & 0x7F) as u8;
            v >>= 7;
            if v == 0 {
                return self.write_u8(byte);
            }
            self.write_u8(byte | 0x80)?;
        }
    }

    /// Writes a signed 64-bit integer using `ZigZag` + LEB128.
    pub fn write_i64(&mut self, v: i64) -> Result<(), WireError> {
        let zz = u64::from_ne_bytes(((v << 1) ^ (v >> 63)).to_ne_bytes());
        self.write_u64(zz)
    }

    /// Writes a collection length as an unsigned LEB128 varint.
    pub fn write_usize(&mut self, v: usize) -> Result<(), WireError> {
        if v > MAX_COLLECTION_LEN {
            return Err(WireError::CollectionTooLarge);
        }
        let v64 = u64::try_from(v).map_err(|_| WireError::CollectionTooLarge)?;
        self.write_u64(v64)
    }

    /// Writes a length-prefixed raw byte slice capped at [`MAX_STRING_BYTES`].
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), WireError> {
        if bytes.len() > MAX_STRING_BYTES {
            return Err(WireError::PayloadTooLarge);
        }
        let len64 = u64::try_from(bytes.len()).map_err(|_| WireError::PayloadTooLarge)?;
        self.write_u64(len64)?;
        self.ensure_capacity(bytes.len())?;
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    /// Writes a length-prefixed UTF-8 string capped at [`MAX_STRING_BYTES`].
    pub fn write_str(&mut self, s: &str) -> Result<(), WireError> {
        self.write_bytes(s.as_bytes())
    }

    /// Writes a Unicode scalar value as an unsigned LEB128 code point.
    pub fn write_char(&mut self, c: char) -> Result<(), WireError> {
        self.write_u64(u64::from(u32::from(c)))
    }

    /// Writes a [`Dot`] as `(replica, seq)`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn write_dot(&mut self, dot: Dot) -> Result<(), WireError> {
        self.write_u64(dot.replica())?;
        self.write_u64(dot.seq())
    }
}

/// Bounded binary decoder enforcing canonical LEB128 and pre-allocation limits.
pub struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    /// Creates a reader over `buf`, rejecting payloads exceeding [`MAX_WIRE_BYTES`].
    pub fn new(buf: &'a [u8]) -> Result<Self, WireError> {
        if buf.len() > MAX_WIRE_BYTES {
            return Err(WireError::PayloadTooLarge);
        }
        Ok(Self { buf, pos: 0 })
    }

    /// Returns the number of unread bytes remaining.
    pub fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    /// Returns the current byte offset within the input slice.
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Asserts that all bytes in the input slice were consumed.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn finish(&self) -> Result<(), WireError> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(WireError::TrailingBytes)
        }
    }

    /// Creates a reader over `buf` and validates the 6-byte `DCRD` v1 header.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn begin(buf: &'a [u8], expected: WireTag) -> Result<Self, WireError> {
        let mut r = Self::new(buf)?;
        r.read_header(expected)?;
        Ok(r)
    }

    /// Reads and validates the 6-byte `DCRD` v1 header against `expected`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn read_header(&mut self, expected: WireTag) -> Result<(), WireError> {
        let head = self.take_slice(6)?;
        if head[0..4] != WIRE_MAGIC {
            return Err(WireError::InvalidMagic);
        }
        if head[4] != WIRE_VERSION {
            return Err(WireError::UnsupportedVersion(head[4]));
        }
        let exp = expected as u8;
        if head[5] != exp {
            return Err(WireError::UnexpectedTag {
                expected: exp,
                found: head[5],
            });
        }
        Ok(())
    }

    fn take_slice(&mut self, len: usize) -> Result<&'a [u8], WireError> {
        let end = self.pos.checked_add(len).ok_or(WireError::UnexpectedEof)?;
        if end > self.buf.len() {
            return Err(WireError::UnexpectedEof);
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    /// Reads `len` raw bytes without a length prefix.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn read_raw_bytes(&mut self, len: usize) -> Result<&'a [u8], WireError> {
        self.take_slice(len)
    }

    /// Reads a fixed-width little-endian `u32`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn read_u32_le(&mut self) -> Result<u32, WireError> {
        let s = self.take_slice(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    /// Reads a fixed-width little-endian `u64`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn read_u64_le(&mut self) -> Result<u64, WireError> {
        Ok(u64::from_le_bytes(self.read_fixed_8()?))
    }

    /// Reads a fixed 8-byte array.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn read_fixed_8(&mut self) -> Result<[u8; 8], WireError> {
        let s = self.take_slice(8)?;
        let mut out = [0u8; 8];
        out.copy_from_slice(s);
        Ok(out)
    }

    /// Reads a fixed 32-byte array.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn read_fixed_32(&mut self) -> Result<[u8; 32], WireError> {
        let s = self.take_slice(32)?;
        let mut out = [0u8; 32];
        out.copy_from_slice(s);
        Ok(out)
    }

    /// Reads a single byte.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn read_u8(&mut self) -> Result<u8, WireError> {
        let b = self.take_slice(1)?;
        Ok(b[0])
    }

    /// Reads a minimal canonical unsigned LEB128 `u64`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn read_u64(&mut self) -> Result<u64, WireError> {
        let mut out: u64 = 0;
        let mut shift: u32 = 0;
        loop {
            let byte = self.read_u8()?;
            if shift == 63 {
                if byte > 1 {
                    return Err(WireError::VarintOverflow);
                }
                if byte == 0 {
                    return Err(WireError::NonCanonicalVarint);
                }
                out |= u64::from(byte) << 63;
                return Ok(out);
            }
            if (byte & 0x80) == 0 {
                if shift > 0 && byte == 0 {
                    return Err(WireError::NonCanonicalVarint);
                }
                out |= u64::from(byte) << shift;
                return Ok(out);
            }
            out |= u64::from(byte & 0x7F) << shift;
            shift += 7;
        }
    }

    /// Reads a `ZigZag`-encoded LEB128 `i64`.
    pub fn read_i64(&mut self) -> Result<i64, WireError> {
        let zz = self.read_u64()?;
        let half = i64::from_ne_bytes((zz >> 1).to_ne_bytes());
        let mask = -i64::from_ne_bytes((zz & 1).to_ne_bytes());
        Ok(half ^ mask)
    }

    /// Reads a collection length and verifies both [`MAX_COLLECTION_LEN`] and
    /// that at least `len * min_bytes_per_item` bytes remain in the buffer.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn read_len(&mut self, min_bytes_per_item: usize) -> Result<usize, WireError> {
        let raw = self.read_u64()?;
        let len = usize::try_from(raw).map_err(|_| WireError::CollectionTooLarge)?;
        if len > MAX_COLLECTION_LEN {
            return Err(WireError::CollectionTooLarge);
        }
        if min_bytes_per_item > 0 {
            let min_needed = len
                .checked_mul(min_bytes_per_item)
                .ok_or(WireError::UnexpectedEof)?;
            if min_needed > self.remaining() {
                return Err(WireError::UnexpectedEof);
            }
        }
        Ok(len)
    }

    /// Reads a length-prefixed byte slice capped at `max_bytes`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn read_bytes(&mut self, max_bytes: usize) -> Result<&'a [u8], WireError> {
        let raw = self.read_u64()?;
        let len = usize::try_from(raw).map_err(|_| WireError::PayloadTooLarge)?;
        if len > max_bytes {
            return Err(WireError::PayloadTooLarge);
        }
        self.take_slice(len)
    }

    /// Reads a length-prefixed UTF-8 string capped at [`MAX_STRING_BYTES`].
    pub fn read_str(&mut self) -> Result<&'a str, WireError> {
        let bytes = self.read_bytes(MAX_STRING_BYTES)?;
        core::str::from_utf8(bytes).map_err(|_| WireError::InvalidUtf8)
    }

    /// Reads a Unicode scalar value encoded as an unsigned LEB128 code point.
    pub fn read_char(&mut self) -> Result<char, WireError> {
        let raw = self.read_u64()?;
        let cp = u32::try_from(raw).map_err(|_| WireError::InvalidData)?;
        char::from_u32(cp).ok_or(WireError::InvalidData)
    }

    /// Reads a [`Dot`], rejecting `seq == 0`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn read_dot(&mut self) -> Result<Dot, WireError> {
        let replica = self.read_u64()?;
        let seq = self.read_u64()?;
        Dot::new(replica, seq).ok_or(WireError::InvalidData)
    }
}

/// Safe RFC 3629 UTF-8 byte sequence validator without SIMD lookup tables.
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn is_valid_utf8(bytes: &[u8]) -> bool {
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

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn encode_message_dyn(
    tag: WireTag,
    body: &mut dyn FnMut(&mut WireWriter) -> Result<(), WireError>,
) -> Result<Vec<u8>, WireError> {
    let mut w = WireWriter::begin(tag)?;
    body(&mut w)?;
    Ok(w.into_bytes())
}

/// Canonical binary wire encoding for top-level CRDTs and digests.
pub trait WireEncode {
    /// Wire type tag written into the header.
    const WIRE_TAG: WireTag;

    /// Encodes the payload body (without the 6-byte header).
    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError>;

    /// Encodes the complete wire message (header + body) into a byte vector.
    fn encode_to_vec(&self) -> Result<Vec<u8>, WireError> {
        encode_message_dyn(Self::WIRE_TAG, &mut |w| self.encode_body(w))
    }
}

/// Canonical binary wire decoding for top-level CRDTs and digests.
pub trait WireDecode: WireEncode + Sized {
    /// Decodes the payload body (after the 6-byte header has been verified).
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError>;

    /// Decodes a complete wire message, rejecting trailing bytes.
    fn decode_from_slice(bytes: &[u8]) -> Result<Self, WireError> {
        let mut r = WireReader::begin(bytes, Self::WIRE_TAG)?;
        let value = Self::decode_body(&mut r)?;
        r.finish()?;
        Ok(value)
    }
}

/// Wire encoding/decoding for CRDT element, key, and value leaf types.
pub trait WireAtom: Sized {
    /// Minimum number of wire bytes required to encode one instance.
    const MIN_WIRE_BYTES: usize = 1;

    /// Encodes `self` into `w`.
    fn encode_atom(&self, w: &mut WireWriter) -> Result<(), WireError>;

    /// Decodes one instance from `r`.
    fn decode_atom(r: &mut WireReader<'_>) -> Result<Self, WireError>;
}

impl WireAtom for u8 {
    fn encode_atom(&self, w: &mut WireWriter) -> Result<(), WireError> {
        w.write_u8(*self)
    }

    fn decode_atom(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        r.read_u8()
    }
}

impl WireAtom for u32 {
    fn encode_atom(&self, w: &mut WireWriter) -> Result<(), WireError> {
        w.write_u64(u64::from(*self))
    }

    fn decode_atom(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let raw = r.read_u64()?;
        u32::try_from(raw).map_err(|_| WireError::InvalidData)
    }
}

impl WireAtom for u64 {
    fn encode_atom(&self, w: &mut WireWriter) -> Result<(), WireError> {
        w.write_u64(*self)
    }

    fn decode_atom(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        r.read_u64()
    }
}

impl WireAtom for i64 {
    fn encode_atom(&self, w: &mut WireWriter) -> Result<(), WireError> {
        w.write_i64(*self)
    }

    fn decode_atom(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        r.read_i64()
    }
}

impl WireAtom for char {
    fn encode_atom(&self, w: &mut WireWriter) -> Result<(), WireError> {
        w.write_char(*self)
    }

    fn decode_atom(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        r.read_char()
    }
}

impl WireAtom for String {
    fn encode_atom(&self, w: &mut WireWriter) -> Result<(), WireError> {
        w.write_str(self)
    }

    fn decode_atom(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        Ok(String::from(r.read_str()?))
    }
}

impl WireAtom for Vec<u8> {
    fn encode_atom(&self, w: &mut WireWriter) -> Result<(), WireError> {
        w.write_bytes(self)
    }

    fn decode_atom(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        Ok(r.read_bytes(MAX_STRING_BYTES)?.to_vec())
    }
}
