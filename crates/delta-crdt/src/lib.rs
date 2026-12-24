//! Zero-dependency causal delta-state CRDT library (`#![no_std]` + `alloc`).
//!
//! Provides interval-set Dotted Version Vector causal contexts, causal delta-mutator
//! join-semilattices (`AW-ORSet`, `MV-Register`, `LWW-Map`, and `Fugue` maximal-non-interleaving
//! sequence CRDT), decentralized tombstone compaction, and a bounded canonical binary wire codec.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;
