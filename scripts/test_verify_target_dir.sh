#!/usr/bin/env bash
set -euo pipefail

if [ -d "${HOME:-}/.cargo/bin" ]; then
  export PATH="${HOME}/.cargo/bin:${PATH}"
fi
if [ -d "${HOME:-}/.local/bin" ]; then
  export PATH="${HOME}/.local/bin:${PATH}"
fi

ROOT="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MAX_WASM_BYTES=61440
MAX_WASM_FULL_STABLE=92160
MAX_WASM_FULL_MSRV=98304

TMP_ROOT="$(mktemp -d)"
trap 'rm -rf "${TMP_ROOT}"' EXIT

REPO_COPY="${TMP_ROOT}/repo"
mkdir -p "${REPO_COPY}"

# Export the current working tree without build outputs or .git metadata so
# this test works identically on git checkouts and .git-less archive exports.
tar -C "${ROOT}" \
  --exclude='./.git' \
  --exclude='./target' \
  --exclude='./.toolchain' \
  --exclude='./ts/node_modules' \
  --exclude='./ts/dist' \
  --exclude='*.swp' \
  --exclude='.DS_Store' \
  -cf - . | tar -xf - -C "${REPO_COPY}"

POISON_DIR="${REPO_COPY}/target/wasm32-unknown-unknown/wasm-release"
POISON_RAW="${POISON_DIR}/delta_crdt_wasm.wasm"
mkdir -p "${POISON_DIR}"
printf 'POISON_STALE_WASM_SENTINEL\n' > "${POISON_RAW}"
POISON_SHA="$(sha256sum "${POISON_RAW}" | awk '{print $1}')"

check_wasm_artifacts() {
  local target_dir="$1"
  local label="$2"
  local wasm_dir="${target_dir}/wasm32-unknown-unknown/wasm-release"
  local stable_opt="${wasm_dir}/delta_crdt_wasm.opt.wasm"
  local msrv_opt="${wasm_dir}/delta_crdt_wasm.msrv.opt.wasm"
  local stable_full="${wasm_dir}/delta_crdt_wasm_full.opt.wasm"
  local msrv_full="${wasm_dir}/delta_crdt_wasm_full.msrv.opt.wasm"

  for f in "${stable_opt}" "${msrv_opt}"; do
    if [ ! -f "${f}" ]; then
      echo "FAIL [${label}]: missing expected compact WASM artifact ${f}" >&2
      exit 1
    fi
    local sz
    sz="$(wc -c < "${f}")"
    if [ "${sz}" -le 0 ] || [ "${sz}" -ge "${MAX_WASM_BYTES}" ]; then
      echo "FAIL [${label}]: unexpected compact WASM size ${sz} B for ${f} (expected 1..$((MAX_WASM_BYTES - 1)))" >&2
      exit 1
    fi
  done

  if [ ! -f "${stable_full}" ]; then
    echo "FAIL [${label}]: missing expected full stable WASM artifact ${stable_full}" >&2
    exit 1
  fi
  local sfsz
  sfsz="$(wc -c < "${stable_full}")"
  if [ "${sfsz}" -le 0 ] || [ "${sfsz}" -gt "${MAX_WASM_FULL_STABLE}" ]; then
    echo "FAIL [${label}]: unexpected full stable WASM size ${sfsz} B (expected 1..${MAX_WASM_FULL_STABLE})" >&2
    exit 1
  fi

  if [ ! -f "${msrv_full}" ]; then
    echo "FAIL [${label}]: missing expected full MSRV WASM artifact ${msrv_full}" >&2
    exit 1
  fi
  local mfsz
  mfsz="$(wc -c < "${msrv_full}")"
  if [ "${mfsz}" -le 0 ] || [ "${mfsz}" -gt "${MAX_WASM_FULL_MSRV}" ]; then
    echo "FAIL [${label}]: unexpected full MSRV WASM size ${mfsz} B (expected 1..${MAX_WASM_FULL_MSRV})" >&2
    exit 1
  fi
}

check_poison_untouched() {
  local label="$1"
  if [ ! -f "${POISON_RAW}" ]; then
    echo "FAIL [${label}]: poison sentinel was removed from repo target/" >&2
    exit 1
  fi
  local cur_sha
  cur_sha="$(sha256sum "${POISON_RAW}" | awk '{print $1}')"
  if [ "${cur_sha}" != "${POISON_SHA}" ]; then
    echo "FAIL [${label}]: poison sentinel in repo target/ was modified (${cur_sha} != ${POISON_SHA})" >&2
    exit 1
  fi
  for stray in \
    "${POISON_DIR}/delta_crdt_wasm.opt.wasm" \
    "${POISON_DIR}/delta_crdt_wasm.msrv.opt.wasm" \
    "${POISON_DIR}/delta_crdt_wasm_full.opt.wasm" \
    "${POISON_DIR}/delta_crdt_wasm_full.msrv.opt.wasm"; do
    if [ -e "${stray}" ]; then
      echo "FAIL [${label}]: unexpected artifact written inside repo target/: ${stray}" >&2
      exit 1
    fi
  done
}

echo "==> [test_verify_target_dir] Case 1: absolute external CARGO_TARGET_DIR"
ABS_TARGET="${TMP_ROOT}/abs-target"
CARGO_TARGET_DIR="${ABS_TARGET}" "${REPO_COPY}/scripts/verify.sh"
check_wasm_artifacts "${ABS_TARGET}" "absolute"
check_poison_untouched "absolute"

echo "==> [test_verify_target_dir] Case 2: relative external CARGO_TARGET_DIR"
REL_TARGET="${TMP_ROOT}/rel-target"
(
  CDPATH='' cd -- "${REPO_COPY}"
  CARGO_TARGET_DIR="../rel-target" ./scripts/verify.sh
)
check_wasm_artifacts "${REL_TARGET}" "relative"
check_poison_untouched "relative"
if [ -e "${REPO_COPY}/rel-target" ] || [ -e "${REPO_COPY}/ts/rel-target" ]; then
  echo "FAIL [relative]: relative CARGO_TARGET_DIR leaked inside repo checkout" >&2
  exit 1
fi

echo "==> test_verify_target_dir.sh: ALL CHECKS PASSED"
