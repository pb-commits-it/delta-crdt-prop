import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdir, mkdtemp, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { after, before, describe, test } from "node:test";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const TS_DIR = resolve(__dirname, "../..");
const WASM_PATH =
  process.env["DELTA_CRDT_WASM_PATH"] ||
  resolve(
    __dirname,
    "../../..",
    process.env["CARGO_TARGET_DIR"] || "target",
    "wasm32-unknown-unknown/wasm-release/delta_crdt_wasm.opt.wasm",
  );

describe("packed package exports and tarball layout", () => {
  let tmpDir = "";
  let tgzPath = "";
  let consumerDir = "";
  let tarEntries: string[] = [];

  before(async () => {
    tmpDir = await mkdtemp(join(tmpdir(), "delta-crdt-pack-"));
    execFileSync(
      "npm",
      ["pack", "--ignore-scripts", "--pack-destination", tmpDir],
      {
        cwd: TS_DIR,
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
      },
    );

    const packedFiles = (await readdir(tmpDir)).filter((f) =>
      f.endsWith(".tgz"),
    );
    assert.equal(
      packedFiles.length,
      1,
      `expected 1 packed tarball in ${tmpDir}, found ${packedFiles.join(", ")}`,
    );
    const tgzName = packedFiles[0];
    assert.ok(tgzName !== undefined);
    tgzPath = join(tmpDir, tgzName);

    const listing = execFileSync("tar", ["-tzf", tgzPath], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    });
    tarEntries = listing
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter((line) => line.length > 0);

    consumerDir = join(tmpDir, "consumer");
    const pkgInstallDir = join(consumerDir, "node_modules", "delta-crdt-prop");
    await mkdir(pkgInstallDir, { recursive: true });
    execFileSync(
      "tar",
      ["-xzf", tgzPath, "--strip-components=1", "-C", pkgInstallDir],
      { stdio: ["ignore", "pipe", "pipe"] },
    );

    await writeFile(
      join(consumerDir, "package.json"),
      JSON.stringify(
        {
          name: "consumer-smoke",
          private: true,
          type: "module",
        },
        null,
        2,
      ) + "\n",
      "utf8",
    );
  });

  after(async () => {
    if (tmpDir !== "") {
      await rm(tmpDir, { recursive: true, force: true });
    }
  });

  test("tarball includes built entry points and excludes tests and config", () => {
    assert.ok(
      tarEntries.includes("package/package.json"),
      `missing package/package.json in tarball: ${tarEntries.join(", ")}`,
    );
    assert.ok(
      tarEntries.includes("package/dist/src/index.js"),
      `missing package/dist/src/index.js in tarball: ${tarEntries.join(", ")}`,
    );
    assert.ok(
      tarEntries.includes("package/dist/src/index.d.ts"),
      `missing package/dist/src/index.d.ts in tarball: ${tarEntries.join(", ")}`,
    );

    const forbidden = tarEntries.filter(
      (entry) =>
        entry.startsWith("package/tests/") ||
        entry.startsWith("package/dist/tests/") ||
        entry.startsWith("package/src/") ||
        entry === "package/tsconfig.json" ||
        entry === "package/package-lock.json",
    );
    assert.deepEqual(
      forbidden,
      [],
      `unexpected non-distribution files in tarball: ${forbidden.join(", ")}`,
    );
  });

  test("ESM consumer resolves package name and runs WASM CRDT operations", async () => {
    const smokePath = join(consumerDir, "smoke.mjs");
    const smokeSource = [
      'import assert from "node:assert/strict";',
      'import { readFile } from "node:fs/promises";',
      "import {",
      "  DeltaCrdtError,",
      "  DeltaCrdtInstanceDeadError,",
      "  DeltaCrdtRuntime,",
      "  MAX_DIGEST_BYTES,",
      "  MAX_INPUT_BYTES,",
      "  WasmErrorCode,",
      '} from "delta-crdt-prop";',
      "",
      'assert.equal(typeof DeltaCrdtRuntime.instantiate, "function");',
      'assert.equal(typeof DeltaCrdtError, "function");',
      'assert.equal(typeof DeltaCrdtInstanceDeadError, "function");',
      "assert.equal(WasmErrorCode.ResourceLimit, -10);",
      "assert.equal(MAX_INPUT_BYTES, 1024 * 1024);",
      "assert.equal(MAX_DIGEST_BYTES, 8 * 1024 * 1024);",
      "",
      'const wasmPath = process.env["DELTA_CRDT_WASM_PATH"];',
      'if (!wasmPath) throw new Error("DELTA_CRDT_WASM_PATH is not set");',
      "const rt = await DeltaCrdtRuntime.instantiate(await readFile(wasmPath));",
      "const s1 = rt.createAwOrSet();",
      "const s2 = rt.createAwOrSet();",
      "const f1 = rt.createFugueText();",
      "const f2 = rt.createFugueText();",
      "try {",
      '  const dSet = s1.insert(1n, "alpha");',
      "  s2.applyDelta(dSet);",
      '  assert.deepEqual(s2.elements(), ["alpha"]);',
      "",
      '  const dText = f1.insertText(1n, 0, "hello");',
      "  f2.applyDelta(dText);",
      '  assert.equal(f2.toText(), "hello");',
      "} finally {",
      "  s1.free();",
      "  s2.free();",
      "  f1.free();",
      "  f2.free();",
      "}",
      "",
    ].join("\n");
    await writeFile(smokePath, smokeSource, "utf8");

    execFileSync(process.execPath, [smokePath], {
      cwd: consumerDir,
      env: { ...process.env, DELTA_CRDT_WASM_PATH: WASM_PATH },
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    });
  });

  test("TypeScript consumer resolves exported declarations without @types/node", async () => {
    const smokeTsPath = join(consumerDir, "smoke.ts");
    const smokeTsSource = [
      "import {",
      "  DeltaCrdtError,",
      "  DeltaCrdtInstanceDeadError,",
      "  DeltaCrdtRuntime,",
      "  MAX_DIGEST_BYTES,",
      "  MAX_INPUT_BYTES,",
      "  WasmErrorCode,",
      "  type AwOrSetHandle,",
      "  type FugueTextHandle,",
      "  type LwwMapHandle,",
      "  type MvRegisterHandle,",
      "  type StabilityTrackerHandle,",
      "  type WasmErrorCodeValue,",
      '} from "delta-crdt-prop";',
      "",
      "export async function verifyConsumerTypes(",
      "  wasmBytes: BufferSource,",
      "): Promise<string> {",
      "  const code: WasmErrorCodeValue = WasmErrorCode.ResourceLimit;",
      '  const err = new DeltaCrdtError(code, "smoke");',
      '  const dead = new DeltaCrdtInstanceDeadError("smoke", err);',
      "  const limits: readonly [number, number] = [",
      "    MAX_INPUT_BYTES,",
      "    MAX_DIGEST_BYTES,",
      "  ];",
      "  const rt = await DeltaCrdtRuntime.instantiate(wasmBytes);",
      "  const s: AwOrSetHandle = rt.createAwOrSet();",
      "  const r: MvRegisterHandle = rt.createMvRegister();",
      "  const m: LwwMapHandle = rt.createLwwMap();",
      "  const f: FugueTextHandle = rt.createFugueText();",
      "  const t: StabilityTrackerHandle = rt.createStabilityTracker([1n]);",
      "  try {",
      "    void dead;",
      "    void limits;",
      '    s.insert(1n, "a");',
      '    r.write(1n, "b");',
      '    m.put(1n, "k", "v", 1n);',
      '    f.insertText(1n, 0, "ok");',
      "    t.observe(1n, f.stabilityReport(1n));",
      "    return f.toText();",
      "  } finally {",
      "    s.free();",
      "    r.free();",
      "    m.free();",
      "    f.free();",
      "    t.free();",
      "  }",
      "}",
      "",
    ].join("\n");
    await writeFile(smokeTsPath, smokeTsSource, "utf8");

    const tscBin = join(TS_DIR, "node_modules", ".bin", "tsc");
    execFileSync(
      tscBin,
      [
        "--noEmit",
        "--module",
        "NodeNext",
        "--moduleResolution",
        "NodeNext",
        "--target",
        "ES2022",
        "--strict",
        "--skipLibCheck",
        smokeTsPath,
      ],
      {
        cwd: consumerDir,
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
      },
    );
  });
});
