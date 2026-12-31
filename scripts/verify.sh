#!/usr/bin/env bash
set -euo pipefail

if [ -d "${HOME:-}/.cargo/bin" ]; then
  export PATH="${HOME}/.cargo/bin:${PATH}"
fi
if [ -d "${HOME:-}/.local/bin" ]; then
  export PATH="${HOME}/.local/bin:${PATH}"
fi

ROOT="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CDPATH='' cd -- "${ROOT}"

TARGET_DIR="${CARGO_TARGET_DIR:-${ROOT}/target}"
case "${TARGET_DIR}" in
  /*) ;;
  *) TARGET_DIR="${ROOT}/${TARGET_DIR}" ;;
esac

if [ -d "${ROOT}/.github/workflows" ]; then
  echo "FAIL: .github/workflows must not exist" >&2
  exit 1
fi

OFFLINE="${DELTA_CRDT_OFFLINE:-0}"
RUN_BENCH="${DELTA_CRDT_RUN_BENCH:-0}"
CARGO_EXTRA_FLAGS=()
NPM_EXTRA_FLAGS=()
if [ "${OFFLINE}" = "1" ]; then
  export RUSTUP_AUTO_INSTALL=0
  export CARGO_NET_OFFLINE=true
  CARGO_EXTRA_FLAGS+=(--offline)
  NPM_EXTRA_FLAGS+=(--offline)
fi

MSRV_TOOLCHAIN="${DELTA_CRDT_MSRV:-1.85.0}"
STABLE_TOOLCHAIN="${DELTA_CRDT_STABLE:-stable}"
MAX_WASM_BYTES=61440
MAX_WASM_FULL_STABLE=92160
MAX_WASM_FULL_MSRV=98304

CACHE_ROOT="${DELTA_CRDT_TOOL_CACHE:-${XDG_CACHE_HOME:-${HOME:-/tmp}/.cache}/delta-crdt-prop}"
export PATH="${CACHE_ROOT}/bin:${PATH}"

WASM_OPT_FLAGS=(
  -Oz
  --converge
  --merge-similar-functions
  --gufa-optimizing
  --strip-debug
  --strip-producers
  --dce
  --low-memory-unused
  --enable-bulk-memory
  --enable-sign-ext
  --enable-nontrapping-float-to-int
  --enable-mutable-globals
  --enable-multivalue
  --enable-reference-types
)

echo "==> [verify] shell syntax check (bash -n)"
bash -n "${ROOT}/scripts/verify.sh"
bash -n "${ROOT}/scripts/security.sh"
bash -n "${ROOT}/scripts/install_toolchain.sh"
bash -n "${ROOT}/scripts/test_verify_target_dir.sh"

build_and_check_wasm() {
  local tc="$1"
  local out_file="$2"
  cargo "+${tc}" clippy --locked ${CARGO_EXTRA_FLAGS[@]+"${CARGO_EXTRA_FLAGS[@]}"} -p delta-crdt-wasm --target wasm32-unknown-unknown -- -D warnings
  cargo "+${tc}" build --locked ${CARGO_EXTRA_FLAGS[@]+"${CARGO_EXTRA_FLAGS[@]}"} --profile wasm-release --target wasm32-unknown-unknown -p delta-crdt-wasm
  local raw_in="${TARGET_DIR}/wasm32-unknown-unknown/wasm-release/delta_crdt_wasm.wasm"
  "${CACHE_ROOT}/bin/wasm-opt" "${WASM_OPT_FLAGS[@]}" "${raw_in}" -o "${out_file}"
  local raw_sz gzip_sz
  raw_sz="$(wc -c < "${out_file}")"
  gzip_sz="$(gzip -9 -c "${out_file}" | wc -c)"
  echo "    [${tc}] compact raw .wasm: ${raw_sz} B (gzip: ${gzip_sz} B, limit: < ${MAX_WASM_BYTES} B)"
  if [ "${raw_sz}" -le 0 ] || [ "${raw_sz}" -ge "${MAX_WASM_BYTES}" ]; then
    echo "FAIL: compact WASM binary (${raw_sz} B) exceeds < 60 KiB (${MAX_WASM_BYTES} B) gate on ${tc}" >&2
    exit 1
  fi
}

build_and_check_wasm_full() {
  local tc="$1"
  local out_file="$2"
  local limit="$3"
  cargo "+${tc}" clippy --locked ${CARGO_EXTRA_FLAGS[@]+"${CARGO_EXTRA_FLAGS[@]}"} -p delta-crdt-wasm --features full --all-targets -- -D warnings
  cargo "+${tc}" test --locked ${CARGO_EXTRA_FLAGS[@]+"${CARGO_EXTRA_FLAGS[@]}"} -p delta-crdt-wasm --features full --all-targets
  cargo "+${tc}" clippy --locked ${CARGO_EXTRA_FLAGS[@]+"${CARGO_EXTRA_FLAGS[@]}"} -p delta-crdt-wasm --features full --target wasm32-unknown-unknown -- -D warnings
  cargo "+${tc}" build --locked ${CARGO_EXTRA_FLAGS[@]+"${CARGO_EXTRA_FLAGS[@]}"} --profile wasm-release --target wasm32-unknown-unknown -p delta-crdt-wasm --features full
  local raw_in="${TARGET_DIR}/wasm32-unknown-unknown/wasm-release/delta_crdt_wasm.wasm"
  "${CACHE_ROOT}/bin/wasm-opt" "${WASM_OPT_FLAGS[@]}" "${raw_in}" -o "${out_file}"
  local raw_sz gzip_sz
  raw_sz="$(wc -c < "${out_file}")"
  gzip_sz="$(gzip -9 -c "${out_file}" | wc -c)"
  echo "    [${tc}] full raw .wasm: ${raw_sz} B (gzip: ${gzip_sz} B, limit: <= ${limit} B)"
  if [ "${raw_sz}" -le 0 ] || [ "${raw_sz}" -gt "${limit}" ]; then
    echo "FAIL: full WASM binary (${raw_sz} B) exceeds <= ${limit} B gate on ${tc}" >&2
    exit 1
  fi
}

echo "==> [verify] rustfmt check (${STABLE_TOOLCHAIN})"
cargo "+${STABLE_TOOLCHAIN}" fmt --all -- --check

echo "==> [verify] MSRV (${MSRV_TOOLCHAIN}) clippy, tests, doctests & no_std wasm32 build"
cargo "+${MSRV_TOOLCHAIN}" clippy --locked ${CARGO_EXTRA_FLAGS[@]+"${CARGO_EXTRA_FLAGS[@]}"} --workspace --all-targets -- -D warnings
cargo "+${MSRV_TOOLCHAIN}" test --locked ${CARGO_EXTRA_FLAGS[@]+"${CARGO_EXTRA_FLAGS[@]}"} --workspace --all-targets
cargo "+${MSRV_TOOLCHAIN}" test --locked ${CARGO_EXTRA_FLAGS[@]+"${CARGO_EXTRA_FLAGS[@]}"} --workspace --doc
cargo "+${MSRV_TOOLCHAIN}" build --locked ${CARGO_EXTRA_FLAGS[@]+"${CARGO_EXTRA_FLAGS[@]}"} -p delta-crdt --no-default-features --target wasm32-unknown-unknown

echo "==> [verify] stable (${STABLE_TOOLCHAIN}) clippy, tests, doctests, no_std wasm32 & release build"
cargo "+${STABLE_TOOLCHAIN}" clippy --locked ${CARGO_EXTRA_FLAGS[@]+"${CARGO_EXTRA_FLAGS[@]}"} --workspace --all-targets -- -D warnings
cargo "+${STABLE_TOOLCHAIN}" test --locked ${CARGO_EXTRA_FLAGS[@]+"${CARGO_EXTRA_FLAGS[@]}"} --workspace --all-targets
cargo "+${STABLE_TOOLCHAIN}" test --locked ${CARGO_EXTRA_FLAGS[@]+"${CARGO_EXTRA_FLAGS[@]}"} --workspace --doc
cargo "+${STABLE_TOOLCHAIN}" build --locked ${CARGO_EXTRA_FLAGS[@]+"${CARGO_EXTRA_FLAGS[@]}"} -p delta-crdt --no-default-features --target wasm32-unknown-unknown
cargo "+${STABLE_TOOLCHAIN}" build --locked ${CARGO_EXTRA_FLAGS[@]+"${CARGO_EXTRA_FLAGS[@]}"} --workspace --release

if [ -d "${ROOT}/crates/delta-crdt-wasm" ]; then
  "${ROOT}/scripts/install_toolchain.sh" wasm
  echo "==> [verify] Split WASM build & optimization gates (${MSRV_TOOLCHAIN} + ${STABLE_TOOLCHAIN})"
  MSRV_WASM="${TARGET_DIR}/wasm32-unknown-unknown/wasm-release/delta_crdt_wasm.msrv.opt.wasm"
  STABLE_WASM="${TARGET_DIR}/wasm32-unknown-unknown/wasm-release/delta_crdt_wasm.opt.wasm"
  MSRV_WASM_FULL="${TARGET_DIR}/wasm32-unknown-unknown/wasm-release/delta_crdt_wasm_full.msrv.opt.wasm"
  STABLE_WASM_FULL="${TARGET_DIR}/wasm32-unknown-unknown/wasm-release/delta_crdt_wasm_full.opt.wasm"
  build_and_check_wasm "${MSRV_TOOLCHAIN}" "${MSRV_WASM}"
  build_and_check_wasm_full "${MSRV_TOOLCHAIN}" "${MSRV_WASM_FULL}" "${MAX_WASM_FULL_MSRV}"
  build_and_check_wasm "${STABLE_TOOLCHAIN}" "${STABLE_WASM}"
  build_and_check_wasm_full "${STABLE_TOOLCHAIN}" "${STABLE_WASM_FULL}" "${MAX_WASM_FULL_STABLE}"

  if [ -f "${ROOT}/ts/package.json" ]; then
    echo "==> [verify] TypeScript SDK clean install, typecheck & Node WASM test suite"
    (
      CDPATH='' cd -- "${ROOT}/ts"
      npm ci ${NPM_EXTRA_FLAGS[@]+"${NPM_EXTRA_FLAGS[@]}"} --include=dev --no-audit --no-fund --ignore-scripts
      npm run typecheck
      DELTA_CRDT_WASM_PATH="${STABLE_WASM}" DELTA_CRDT_WASM_FULL_PATH="${STABLE_WASM_FULL}" npm test
      DELTA_CRDT_WASM_PATH="${MSRV_WASM}" DELTA_CRDT_WASM_FULL_PATH="${MSRV_WASM_FULL}" npm test
    )
  fi
fi

if [ "${RUN_BENCH}" = "1" ]; then
  echo "==> [verify] opt-in scaling & adversarial benchmarks (DELTA_CRDT_RUN_BENCH=1)"
  "${TARGET_DIR}/release/delta-crdt-sim" bench-report --samples 200 --scaling
  "${TARGET_DIR}/release/delta-crdt-sim" adversarial-report
fi

echo "==> verify.sh: ALL CHECKS PASSED"
