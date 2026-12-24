#!/usr/bin/env bash
set -euo pipefail

if [ -d "${HOME:-}/.cargo/bin" ]; then
  export PATH="${HOME}/.cargo/bin:${PATH}"
fi
if [ -d "${HOME:-}/.local/bin" ]; then
  export PATH="${HOME}/.local/bin:${PATH}"
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

if [ -d "${ROOT}/.github/workflows" ]; then
  echo "FAIL: .github/workflows must not exist" >&2
  exit 1
fi

MSRV_TOOLCHAIN="${DELTA_CRDT_MSRV:-1.85.0}"
STABLE_TOOLCHAIN="${DELTA_CRDT_STABLE:-stable}"

echo "==> [verify] rustfmt check (${STABLE_TOOLCHAIN})"
cargo "+${STABLE_TOOLCHAIN}" fmt --all -- --check

echo "==> [verify] MSRV (${MSRV_TOOLCHAIN}) clippy, tests, doctests & no_std wasm32 build"
cargo "+${MSRV_TOOLCHAIN}" clippy --locked --workspace --all-targets -- -D warnings
cargo "+${MSRV_TOOLCHAIN}" test --locked --workspace --all-targets
cargo "+${MSRV_TOOLCHAIN}" test --locked --workspace --doc
cargo "+${MSRV_TOOLCHAIN}" build --locked -p delta-crdt --no-default-features --target wasm32-unknown-unknown

echo "==> [verify] stable (${STABLE_TOOLCHAIN}) clippy, tests, doctests, no_std wasm32 & release build"
cargo "+${STABLE_TOOLCHAIN}" clippy --locked --workspace --all-targets -- -D warnings
cargo "+${STABLE_TOOLCHAIN}" test --locked --workspace --all-targets
cargo "+${STABLE_TOOLCHAIN}" test --locked --workspace --doc
cargo "+${STABLE_TOOLCHAIN}" build --locked -p delta-crdt --no-default-features --target wasm32-unknown-unknown
cargo "+${STABLE_TOOLCHAIN}" build --locked --workspace --release

echo "==> verify.sh: ALL CHECKS PASSED"
