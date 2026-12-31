#!/usr/bin/env bash
set -euo pipefail

PRIMARY_CACHE="${DELTA_CRDT_TOOL_CACHE:-${XDG_CACHE_HOME:-${HOME:-/tmp}/.cache}/delta-crdt-prop}"
BIN_DIR="${PRIMARY_CACHE}/bin"
OFFLINE="${DELTA_CRDT_OFFLINE:-0}"

MODE="${1:-security}"

# Tools are always the pinned, hash-verified copies in the cache; an unverified
# binary of the same name elsewhere on PATH is never trusted. Callers run them
# by their absolute cache path.

GITLEAKS_URL="https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_linux_x64.tar.gz"
GITLEAKS_TAR_SHA="551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb"
GITLEAKS_BIN_SHA="88f91962aa2f93ac6ab281d553b9e125f5197bbbce38f9f2437f7299c32e5509"

CARGO_AUDIT_URL="https://github.com/rustsec/rustsec/releases/download/cargo-audit%2Fv0.23.0/cargo-audit-x86_64-unknown-linux-musl-v0.23.0.tgz"
CARGO_AUDIT_TAR_SHA="4f01c74ed84b2dffd0b1d37012a62cdf2a92c96e25bdf8eec7fcc0d4d3eb7811"
CARGO_AUDIT_BIN_SHA="ae133cc7bdfc6d61d1f9d000da3259423f1a232e6275e9ade45b4b4c67207b64"

WASM_OPT_URL="https://github.com/WebAssembly/binaryen/releases/download/version_130/binaryen-version_130-x86_64-linux.tar.gz"
WASM_OPT_TAR_SHA="0a18362361ad05465118cd8eeb72edaeec89de6894bc283576ef4e07aa3babcc"
WASM_OPT_BIN_SHA="052fe3ae03ba9c566f9d0273cc94d943258bc20a92a0d25f148b55c1caf43558"

CLEANUP_DIRS=()
cleanup() {
  for d in "${CLEANUP_DIRS[@]:-}"; do
    if [ -n "${d}" ] && [ -d "${d}" ]; then
      rm -rf "${d}"
    fi
  done
}
trap cleanup EXIT

bin_hash_matches() {
  local path="$1"
  local expected_sha="$2"
  [ -x "${path}" ] && printf '%s  %s\n' "${expected_sha}" "${path}" | sha256sum --strict -c - >/dev/null 2>&1
}

# Deterministic hash-verified lookup order:
#   1. DELTA_CRDT_TOOL_CACHE
#   2. ${XDG_CACHE_HOME}/delta-crdt-prop
#   3. ${HOME}/.cache/delta-crdt-prop
find_cached_bin() {
  local name="$1"
  local expected_sha="$2"
  local candidates=()
  if [ -n "${DELTA_CRDT_TOOL_CACHE:-}" ]; then
    candidates+=("${DELTA_CRDT_TOOL_CACHE}/bin/${name}")
  fi
  if [ -n "${XDG_CACHE_HOME:-}" ]; then
    candidates+=("${XDG_CACHE_HOME}/delta-crdt-prop/bin/${name}")
  fi
  if [ -n "${HOME:-}" ]; then
    candidates+=("${HOME}/.cache/delta-crdt-prop/bin/${name}")
  fi
  local cand
  for cand in "${candidates[@]}"; do
    if bin_hash_matches "${cand}" "${expected_sha}"; then
      printf '%s\n' "${cand}"
      return 0
    fi
  done
  return 1
}

extract_tar_member() {
  local archive="$1"
  local suffix="$2"
  local dest="$3"
  python3 -I -B - "${archive}" "${suffix}" "${dest}" <<'PY'
import shutil
import sys
import tarfile

archive, suffix, dest = sys.argv[1], sys.argv[2], sys.argv[3]
with tarfile.open(archive, "r:gz") as tf:
    chosen = None
    for member in tf.getmembers():
        if not member.isfile():
            continue
        name = member.name.lstrip("./")
        if name == suffix or name.endswith("/" + suffix):
            chosen = member
            break
    if chosen is None:
        raise SystemExit(f"FAIL: member ending with {suffix} not found in {archive}")
    src = tf.extractfile(chosen)
    if src is None:
        raise SystemExit(f"FAIL: could not read member {chosen.name} from {archive}")
    with src, open(dest, "wb") as out:
        shutil.copyfileobj(src, out)
PY
}

install_tool() {
  local name="$1"
  local url="$2"
  local tar_sha="$3"
  local bin_sha="$4"
  local member_suffix="$5"

  mkdir -p "${BIN_DIR}"
  local target="${BIN_DIR}/${name}"
  if bin_hash_matches "${target}" "${bin_sha}"; then
    return 0
  fi

  local cached=""
  if cached="$(find_cached_bin "${name}" "${bin_sha}")"; then
    cp -f "${cached}" "${target}"
    chmod +x "${target}"
    if bin_hash_matches "${target}" "${bin_sha}"; then
      return 0
    fi
    rm -f "${target}"
    echo "FAIL: copied cached ${name} failed SHA-256 verification" >&2
    exit 1
  fi

  if [ "${OFFLINE}" = "1" ]; then
    echo "FAIL: DELTA_CRDT_OFFLINE=1 and hash-verified ${name} not found in cache" >&2
    exit 1
  fi

  local tmp
  tmp="$(mktemp -d)"
  CLEANUP_DIRS+=("${tmp}")
  local archive="${tmp}/${name}.tar.gz"
  curl -fsSL --retry 3 --retry-delay 2 -o "${archive}" "${url}"
  printf '%s  %s\n' "${tar_sha}" "${archive}" | sha256sum --strict -c - >/dev/null
  extract_tar_member "${archive}" "${member_suffix}" "${tmp}/${name}"
  chmod +x "${tmp}/${name}"
  if bin_hash_matches "${tmp}/${name}" "${bin_sha}"; then
    mv -f "${tmp}/${name}" "${target}"
    return 0
  fi
  echo "FAIL: extracted ${name} failed SHA-256 verification" >&2
  exit 1
}

case "${MODE}" in
  security)
    install_tool "gitleaks" "${GITLEAKS_URL}" "${GITLEAKS_TAR_SHA}" "${GITLEAKS_BIN_SHA}" "gitleaks"
    install_tool "cargo-audit" "${CARGO_AUDIT_URL}" "${CARGO_AUDIT_TAR_SHA}" "${CARGO_AUDIT_BIN_SHA}" "cargo-audit"
    ;;
  wasm)
    install_tool "wasm-opt" "${WASM_OPT_URL}" "${WASM_OPT_TAR_SHA}" "${WASM_OPT_BIN_SHA}" "bin/wasm-opt"
    ;;
  all)
    install_tool "gitleaks" "${GITLEAKS_URL}" "${GITLEAKS_TAR_SHA}" "${GITLEAKS_BIN_SHA}" "gitleaks"
    install_tool "cargo-audit" "${CARGO_AUDIT_URL}" "${CARGO_AUDIT_TAR_SHA}" "${CARGO_AUDIT_BIN_SHA}" "cargo-audit"
    install_tool "wasm-opt" "${WASM_OPT_URL}" "${WASM_OPT_TAR_SHA}" "${WASM_OPT_BIN_SHA}" "bin/wasm-opt"
    ;;
  *)
    echo "Usage: $0 [security|wasm|all]" >&2
    exit 2
    ;;
esac
