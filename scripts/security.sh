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

CACHE_ROOT="${DELTA_CRDT_TOOL_CACHE:-${XDG_CACHE_HOME:-${HOME:-/tmp}/.cache}/delta-crdt-prop}"
export PATH="${CACHE_ROOT}/bin:${PATH}"
"${ROOT}/scripts/install_toolchain.sh" security

echo "==> [security] gitleaks git history scan"
"${CACHE_ROOT}/bin/gitleaks" git --redact --exit-code 1 --no-banner "${ROOT}"

echo "==> [security] gitleaks tracked working-tree scan"
TMP_STAGE="$(mktemp -d)"
trap 'rm -rf "${TMP_STAGE}"' EXIT
git -C "${ROOT}" archive --format=tar HEAD | tar -xf - -C "${TMP_STAGE}"
"${CACHE_ROOT}/bin/gitleaks" dir --redact --exit-code 1 --no-banner "${TMP_STAGE}"
rm -rf "${TMP_STAGE}"
trap - EXIT

echo "==> [security] cargo audit"
"${CACHE_ROOT}/bin/cargo-audit" audit

if [ -f "${ROOT}/ts/package.json" ] && [ -f "${ROOT}/ts/package-lock.json" ]; then
  echo "==> [security] npm audit (--omit=dev --audit-level=high)"
  (cd "${ROOT}/ts" && npm audit --omit=dev --audit-level=high)
fi

echo "==> [security] zero-dependency & repository hygiene check"
python3 - "${ROOT}" <<'PY'
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

root = Path(sys.argv[1]).resolve()

# 1. Verify zero third-party Rust crates in Cargo.lock
lock_path = root / "Cargo.lock"
if not lock_path.is_file():
    print("FAIL: Cargo.lock is missing", file=sys.stderr)
    sys.exit(1)
lock_data = tomllib.loads(lock_path.read_text("utf-8"))
external_pkgs = [
    p["name"]
    for p in lock_data.get("package", [])
    if "source" in p
]
if external_pkgs:
    print(f"FAIL: third-party Rust dependencies found in Cargo.lock: {external_pkgs}", file=sys.stderr)
    sys.exit(1)

# 2. Verify zero runtime npm dependencies if ts/package.json exists
pkg_path = root / "ts" / "package.json"
if pkg_path.is_file():
    pkg = json.loads(pkg_path.read_text("utf-8"))
    deps = pkg.get("dependencies", {})
    if deps:
        print(f"FAIL: runtime npm dependencies found in ts/package.json: {list(deps.keys())}", file=sys.stderr)
        sys.exit(1)

# 3. Generic metadata hygiene scan on tracked files and commit messages
lockfiles = {"Cargo.lock", "package-lock.json"}
binary_exts = {".png", ".jpg", ".jpeg", ".webp", ".woff2", ".ttf", ".ico", ".wasm"}
patterns = [
    ("private_key", re.compile(r"BEGIN (?:OPENSSH|RSA|EC|DSA|PGP|PRIVATE) .*KEY")),
    ("ssh_pubkey", re.compile(r"\bssh-(?:ed25519|rsa)\s+AAAA[0-9A-Za-z+/=]{20,}")),
    ("local_home", re.compile(r"(?:/Users/(?!example\b|alice\b|runner\b)[A-Za-z0-9._-]+|/home/(?!example\b|runner\b|user\b)[a-z][a-z0-9._-]{1,31}/)")),
    ("trailer", re.compile(r"(?im)^\s*(?:co-authored-by\s*:|generated\s+(?:with|by)\b)")),
]
ipv4_re = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")

def allowed_ip(ip: str) -> bool:
    parts = ip.split(".")
    if len(parts) != 4 or any(len(p) > 1 and p.startswith("0") for p in parts):
        return True
    nums = [int(p) for p in parts]
    if any(n < 0 or n > 255 for n in nums):
        return True
    a, b, c, _ = nums
    return a in (0, 127) or (a, b) == (169, 254) or (a, b, c) in {(192, 0, 2), (198, 51, 100), (203, 0, 113)}

tracked = subprocess.check_output(["git", "-C", str(root), "ls-files"], text=True).splitlines()
hits = []
for rel in tracked:
    p = root / rel
    if not p.is_file() or p.suffix.lower() in binary_exts:
        continue
    txt = p.read_text("utf-8", errors="ignore")
    for lineno, line in enumerate(txt.splitlines(), 1):
        for label, rx in patterns:
            if rx.search(line):
                hits.append(f"{rel}:{lineno}:{label}")
        if p.name not in lockfiles and not rel.startswith("tests/"):
            for m in ipv4_re.finditer(line):
                ip = m.group(0)
                if not allowed_ip(ip):
                    hits.append(f"{rel}:{lineno}:ipv4:{ip}")

if subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", "HEAD"], capture_output=True).returncode == 0:
    msgs = subprocess.check_output(["git", "-C", str(root), "log", "--format=%B"], text=True)
    for label, rx in patterns:
        if rx.search(msgs):
            hits.append(f"git-log:{label}")

if hits:
    for h in hits[:20]:
        print(f"FAIL: {h}", file=sys.stderr)
    sys.exit(1)

print("hygiene: OK (0 external Rust crates, 0 runtime npm deps)")
PY

echo "==> security.sh: ALL CHECKS PASSED"
