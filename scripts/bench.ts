import { copyFileSync, existsSync, mkdirSync } from "node:fs";
import { dirname, normalize, resolve } from "node:path";

export type SuiteName = "3d" | "2d" | "sim" | "browser";

export const DEFAULT_SUITES: readonly SuiteName[] = ["3d", "2d", "sim"];
export const ALL_SUITES: readonly SuiteName[] = ["3d", "2d", "sim", "browser"];

export const SUITE_CASES: Record<SuiteName, readonly string[]> = {
  "3d": [
    "opaque-overdraw",
    "opaque-occlusion",
    "many-lights-pcss",
    "shadow-cascades-instanced",
    "dynamic-gi-interior",
    "reflections-transparent-fog",
    "skinned-post-fx",
    "skinned-post-fx-untimed",
  ],
  "2d": ["2d-ui-panel-text", "2d-lit-shadows"],
  sim: ["sim-physics-world", "sim-net-virtual"],
  browser: ["browser-baseline"],
};

export const BENCH_USAGE =
  "usage: bun scripts/tasks.ts bench [--suite 3d|2d|sim|browser] [--case <substring>] " +
  "[--frames <count>] [--warmup <count>] [--size <WxH>] [--browser] [--skip-build] " +
  "[--output <path.json>] [--compare <before.json> [<after.json>]]";

export type BenchOptions = {
  suites: SuiteName[];
  cases: string[];
  frames?: number;
  warmup?: number;
  size?: [number, number];
  browser: boolean;
  skipBuild: boolean;
  output?: string;
  compareBefore?: string;
  compareAfter?: string;
};

export type AdapterInfo = {
  name: string;
  backend: string;
  device_type?: string;
  timestamps?: boolean;
  hardware_ray_tracing?: boolean;
};

export type BenchCase = {
  name: string;
  suite: SuiteName;
  wall_ms: number;
  frames?: number;
  warmup?: number;
  steps?: number;
  ticks?: number;
  timed?: boolean;
  // 3D & browser GPU metrics
  gpu_supported?: boolean;
  gpu_measured_frames?: number;
  gpu_median_ms?: number | null;
  gpu_p95_ms?: number | null;
  passes_ms?: Record<string, number>;
  // Frame & CPU timings
  frame_wall_median_ms?: number;
  frame_wall_p95_ms?: number;
  frame_median_ms?: number;
  frame_p95_ms?: number;
  cpu_scene_median_ms?: number;
  cpu_render_median_ms?: number;
  cpu_finish_median_ms?: number;
  cpu_encode_median_ms?: number;
  cpu_encode_p95_ms?: number;
  cpu_total_p95_ms?: number;
  cpu_median_ms?: number;
  cpu_p95_ms?: number;
  // Counters
  draws?: number;
  camera_draws?: number;
  blended_draws?: number;
  cascade_draws?: number;
  local_shadow_draws?: number;
  gpu_writes_per_frame?: number;
  upload_bytes_per_frame?: number;
  buffers_created?: number;
  steady_non_churn_buffers_created?: number;
  sprites_per_frame?: number;
  // Sim metrics
  us_per_step_median?: number;
  us_per_step_p95?: number;
  us_per_tick_median?: number;
  us_per_tick_p95?: number;
  contacts?: number;
  impacts?: number;
  query_hits?: number;
  bytes_delivered?: number;
  messages_delivered?: number;
  replayed_inputs?: number;
  reliable_events?: number;
};

export type BenchReport = {
  schema: 1;
  git_commit: string | null;
  timestamp: string;
  platform: {
    os: string;
    arch: string;
  };
  adapter: AdapterInfo | null;
  wall_ms: number;
  suites: SuiteName[];
  cases: BenchCase[];
};

export function parseSize(raw: string): [number, number] {
  const parts = raw.split("x");
  if (parts.length !== 2) {
    throw new Error(`--size needs WxH within 1..4096, got "${raw}"`);
  }
  const w = Number(parts[0]);
  const h = Number(parts[1]);
  if (!Number.isInteger(w) || !Number.isInteger(h) || w < 1 || h < 1 || w > 4096 || h > 4096) {
    throw new Error(`--size needs WxH within 1..4096, got "${raw}"`);
  }
  return [w, h];
}

export function isDocsPath(filePath: string): boolean {
  const normalized = normalize(filePath).replace(/\\/g, "/");
  return normalized === "docs" || normalized.startsWith("docs/") || normalized.includes("/docs/");
}

export function parseBenchArgs(args: string[]): BenchOptions {
  const explicitSuites: SuiteName[] = [];
  const cases: string[] = [];
  let frames: number | undefined;
  let warmup: number | undefined;
  let size: [number, number] | undefined;
  let browser = false;
  let skipBuild = false;
  let output: string | undefined;
  let compareBefore: string | undefined;
  let compareAfter: string | undefined;

  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i];
    if (arg === "--suite") {
      const value = args[++i];
      if (!value || !ALL_SUITES.includes(value as SuiteName)) {
        throw new Error(`--suite requires one of ${ALL_SUITES.join("|")}`);
      }
      if (!explicitSuites.includes(value as SuiteName)) {
        explicitSuites.push(value as SuiteName);
      }
    } else if (arg === "--case") {
      const value = args[++i];
      if (!value || value.startsWith("-")) {
        throw new Error("--case requires a substring");
      }
      cases.push(value);
    } else if (arg === "--frames") {
      const raw = args[++i];
      const value = Number(raw);
      if (!raw || !Number.isInteger(value) || value < 1) {
        throw new Error("--frames must be a positive integer");
      }
      frames = value;
    } else if (arg === "--warmup") {
      const raw = args[++i];
      const value = Number(raw);
      if (!raw || !Number.isInteger(value) || value < 0) {
        throw new Error("--warmup must be a non-negative integer");
      }
      warmup = value;
    } else if (arg === "--size") {
      const raw = args[++i];
      if (!raw) throw new Error("--size requires WxH");
      size = parseSize(raw);
    } else if (arg === "--browser") {
      browser = true;
    } else if (arg === "--skip-build") {
      skipBuild = true;
    } else if (arg === "--output") {
      const raw = args[++i];
      if (!raw || raw.startsWith("-")) throw new Error("--output requires a path");
      if (isDocsPath(raw)) {
        throw new Error("benchmark reports must not be written into docs/ (use target/...)");
      }
      output = raw;
    } else if (arg === "--compare") {
      const before = args[++i];
      if (!before || before.startsWith("-")) {
        throw new Error("--compare requires <before.json> [<after.json>]");
      }
      compareBefore = before;
      if (i + 1 < args.length && !args[i + 1].startsWith("-")) {
        compareAfter = args[++i];
      }
    } else if (arg === "--help" || arg === "-h") {
      throw new Error(BENCH_USAGE);
    } else {
      throw new Error(`unknown option "${arg}"; ${BENCH_USAGE}`);
    }
  }

  let suites: SuiteName[];
  if (explicitSuites.length > 0) {
    suites = [...explicitSuites];
    if (browser && !suites.includes("browser")) suites.push("browser");
  } else {
    suites = [...DEFAULT_SUITES];
    if (browser) suites.push("browser");
  }

  if (suites.includes("browser") && frames !== undefined && (frames < 60 || frames > 3600)) {
    throw new Error("--frames must be in 60..3600 when running the browser suite");
  }

  return {
    suites,
    cases,
    frames,
    warmup,
    size,
    browser,
    skipBuild,
    output,
    compareBefore,
    compareAfter,
  };
}

export function selectSuitesForCases(suites: SuiteName[], cases: string[]): SuiteName[] {
  if (cases.length === 0) return suites;
  const matched = suites.filter((suite) =>
    SUITE_CASES[suite].some((name) => cases.some((pat) => name.includes(pat))),
  );
  if (matched.length === 0) {
    throw new Error(`no benchmark cases in [${suites.join(", ")}] match --case ${cases.join(", ")}`);
  }
  return matched;
}

export function percentile(values: number[], share: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const index = Math.min(sorted.length - 1, Math.max(0, Math.round((sorted.length - 1) * share)));
  return sorted[index];
}

export function caseCpuMs(c: BenchCase): number | null {
  if (c.suite === "3d") {
    if (typeof c.cpu_render_median_ms === "number" && typeof c.cpu_finish_median_ms === "number") {
      return c.cpu_render_median_ms + c.cpu_finish_median_ms + (c.cpu_scene_median_ms ?? 0);
    }
    return null;
  }
  if (c.suite === "2d" || c.suite === "browser") {
    return typeof c.cpu_encode_median_ms === "number" ? c.cpu_encode_median_ms : null;
  }
  if (c.suite === "sim") {
    return typeof c.cpu_median_ms === "number" ? c.cpu_median_ms : null;
  }
  return null;
}

export function caseGpuOrFrameMs(c: BenchCase): number | null {
  if (typeof c.gpu_median_ms === "number") return c.gpu_median_ms;
  if (typeof c.frame_median_ms === "number") return c.frame_median_ms;
  if (typeof c.frame_wall_median_ms === "number") return c.frame_wall_median_ms;
  return null;
}

export function formatSignedDelta(before: number, after: number, unit: "ms" | "us" | "bytes" | "count"): string {
  const diff = after - before;
  const sign = diff >= 0 ? "+" : "";
  const pct = before > 0 ? ((diff / before) * 100) : 0;
  const pctStr = before > 0 ? `${diff >= 0 ? "+" : ""}${pct.toFixed(1)}%` : "n/a";
  if (unit === "ms") {
    return `${sign}${diff.toFixed(3)}ms (${pctStr})`;
  }
  if (unit === "us") {
    return `${sign}${diff.toFixed(1)}us (${pctStr})`;
  }
  if (unit === "bytes") {
    return `${sign}${Math.round(diff)}B (${pctStr})`;
  }
  return `${sign}${diff.toFixed(1)} (${pctStr})`;
}

export function formatSummaryTable(report: BenchReport): string {
  const lines: string[] = [];
  const adapterDesc = report.adapter
    ? report.adapter.name
      ? `${report.adapter.name} (${report.adapter.backend})`
      : report.adapter.backend
    : "CPU only";
  lines.push(
    `SGL Bench (${report.platform.os}/${report.platform.arch}) — ${adapterDesc} — suites: ${report.suites.join(", ")}`,
  );
  lines.push(
    `${"case".padEnd(30)} ${"suite".padEnd(7)} ${"gpu/frame".padStart(10)} ${"p95".padStart(10)} ${"cpu_med".padStart(10)} ${"draws".padStart(7)} ${"upload".padStart(12)} ${"wall".padStart(8)}`,
  );
  lines.push("-".repeat(102));

  for (const c of report.cases) {
    const primary = caseGpuOrFrameMs(c);
    const p95 =
      typeof c.gpu_p95_ms === "number"
        ? c.gpu_p95_ms
        : typeof c.frame_p95_ms === "number"
          ? c.frame_p95_ms
          : typeof c.cpu_p95_ms === "number"
            ? c.cpu_p95_ms
            : typeof c.frame_wall_p95_ms === "number"
              ? c.frame_wall_p95_ms
              : null;
    const cpu = caseCpuMs(c);

    let primaryStr = "-";
    let p95Str = "-";
    let cpuStr = "-";
    if (c.suite === "sim") {
      const medUs = c.us_per_step_median ?? c.us_per_tick_median;
      const p95Us = c.us_per_step_p95 ?? c.us_per_tick_p95;
      primaryStr = "-";
      p95Str = typeof p95Us === "number" ? `${p95Us.toFixed(1)}us` : "-";
      cpuStr = typeof medUs === "number" ? `${medUs.toFixed(1)}us` : "-";
    } else {
      primaryStr = typeof primary === "number" ? `${primary.toFixed(3)}ms` : "-";
      p95Str = typeof p95 === "number" ? `${p95.toFixed(3)}ms` : "-";
      cpuStr = typeof cpu === "number" ? `${cpu.toFixed(3)}ms` : "-";
    }

    const drawsStr = typeof c.draws === "number" ? String(c.draws) : "-";
    const uploadStr =
      typeof c.upload_bytes_per_frame === "number"
        ? `${Math.round(c.upload_bytes_per_frame)}B/${(c.gpu_writes_per_frame ?? 0).toFixed(0)}w`
        : "-";
    const wallStr = `${(c.wall_ms / 1000).toFixed(2)}s`;

    lines.push(
      `${c.name.padEnd(30)} ${c.suite.padEnd(7)} ${primaryStr.padStart(10)} ${p95Str.padStart(10)} ${cpuStr.padStart(10)} ${drawsStr.padStart(7)} ${uploadStr.padStart(12)} ${wallStr.padStart(8)}`,
    );
  }
  lines.push("-".repeat(102));
  lines.push(`Total benchmark execution wall time: ${(report.wall_ms / 1000).toFixed(2)}s`);
  return lines.join("\n");
}

export function formatComparisonTable(before: BenchReport, after: BenchReport): string {
  const lines: string[] = [];
  const beforeCommit = before.git_commit ? before.git_commit.slice(0, 8) : "unknown";
  const afterCommit = after.git_commit ? after.git_commit.slice(0, 8) : "unknown";
  lines.push(`SGL Bench Comparison: ${beforeCommit} → ${afterCommit}`);
  lines.push(
    `${"case".padEnd(30)} ${"metric".padEnd(10)} ${"before".padStart(11)} ${"after".padStart(11)} ${"delta".padStart(22)}`,
  );
  lines.push("-".repeat(88));

  const beforeMap = new Map(before.cases.map((c) => [c.name, c]));
  const afterMap = new Map(after.cases.map((c) => [c.name, c]));
  const orderedNames = [
    ...after.cases.map((c) => c.name),
    ...before.cases.map((c) => c.name).filter((n) => !afterMap.has(n)),
  ];

  for (const name of orderedNames) {
    const b = beforeMap.get(name);
    const a = afterMap.get(name);
    if (!b || !a) {
      lines.push(`${name.padEnd(30)} ${b ? "(removed)" : "(added)"}`);
      continue;
    }

    if (a.suite === "sim") {
      const bUs = b.us_per_step_median ?? b.us_per_tick_median ?? 0;
      const aUs = a.us_per_step_median ?? a.us_per_tick_median ?? 0;
      lines.push(
        `${name.padEnd(30)} ${"cpu_med".padEnd(10)} ${(bUs.toFixed(1) + "us").padStart(11)} ${(aUs.toFixed(1) + "us").padStart(11)} ${formatSignedDelta(bUs, aUs, "us").padStart(22)}`,
      );
      continue;
    }

    const bGpu = caseGpuOrFrameMs(b);
    const aGpu = caseGpuOrFrameMs(a);
    if (bGpu !== null && aGpu !== null) {
      const metric = typeof a.gpu_median_ms === "number" ? "gpu_med" : "frame_med";
      lines.push(
        `${name.padEnd(30)} ${metric.padEnd(10)} ${(bGpu.toFixed(3) + "ms").padStart(11)} ${(aGpu.toFixed(3) + "ms").padStart(11)} ${formatSignedDelta(bGpu, aGpu, "ms").padStart(22)}`,
      );
    }

    const bCpu = caseCpuMs(b);
    const aCpu = caseCpuMs(a);
    if (bCpu !== null && aCpu !== null) {
      lines.push(
        `${"".padEnd(30)} ${"cpu_med".padEnd(10)} ${(bCpu.toFixed(3) + "ms").padStart(11)} ${(aCpu.toFixed(3) + "ms").padStart(11)} ${formatSignedDelta(bCpu, aCpu, "ms").padStart(22)}`,
      );
    }

    if (typeof b.upload_bytes_per_frame === "number" && typeof a.upload_bytes_per_frame === "number") {
      lines.push(
        `${"".padEnd(30)} ${"upload_B".padEnd(10)} ${(Math.round(b.upload_bytes_per_frame) + "B").padStart(11)} ${(Math.round(a.upload_bytes_per_frame) + "B").padStart(11)} ${formatSignedDelta(b.upload_bytes_per_frame, a.upload_bytes_per_frame, "bytes").padStart(22)}`,
      );
    }
    if (typeof b.gpu_writes_per_frame === "number" && typeof a.gpu_writes_per_frame === "number") {
      lines.push(
        `${"".padEnd(30)} ${"writes".padEnd(10)} ${b.gpu_writes_per_frame.toFixed(1).padStart(11)} ${a.gpu_writes_per_frame.toFixed(1).padStart(11)} ${formatSignedDelta(b.gpu_writes_per_frame, a.gpu_writes_per_frame, "count").padStart(22)}`,
      );
    }

    // Top pass-group deltas (up to 4 largest pass groups).
    if (b.passes_ms && a.passes_ms) {
      const passNames = new Set([...Object.keys(b.passes_ms), ...Object.keys(a.passes_ms)]);
      const ranked = [...passNames]
        .map((p) => ({
          name: p,
          b: b.passes_ms?.[p] ?? 0,
          a: a.passes_ms?.[p] ?? 0,
        }))
        .sort((x, y) => Math.max(y.b, y.a) - Math.max(x.b, x.a))
        .slice(0, 4);
      for (const p of ranked) {
        const label = `  ${p.name.slice(0, 26)}`;
        lines.push(
          `${label.padEnd(30)} ${"pass".padEnd(10)} ${(p.b.toFixed(3) + "ms").padStart(11)} ${(p.a.toFixed(3) + "ms").padStart(11)} ${formatSignedDelta(p.b, p.a, "ms").padStart(22)}`,
        );
      }
    }
  }

  return lines.join("\n");
}

// -----------------------------------------------------------------------------
// Build & execution orchestration (sequential only, D-54)

const BENCH_BIN_DIR = `${process.env.CARGO_TARGET_DIR ?? "target"}/bench-bin`;
const MEASURE_DIR = process.env.SGL_BROWSER_MEASURE_DIR ?? "target/browser-measure";
const MEASURE_PROFILE = "web";

const NATIVE_PACKAGES: Record<"3d" | "2d" | "sim", { pkg: string; binName: string }> = {
  "3d": { pkg: "sgl-3d-examples", binName: "sgl-3d-bench" },
  "2d": { pkg: "sgl-2d-examples", binName: "sgl-2d-bench" },
  sim: { pkg: "sgl-physics-examples", binName: "sgl-physics-bench" },
};

function binPathFor(suite: "3d" | "2d" | "sim"): string {
  const ext = process.platform === "win32" ? ".exe" : "";
  return resolve(BENCH_BIN_DIR, `${NATIVE_PACKAGES[suite].binName}${ext}`);
}

function buildNativeSuite(suite: "3d" | "2d" | "sim"): string {
  const { pkg } = NATIVE_PACKAGES[suite];
  const proc = Bun.spawnSync(
    ["cargo", "build", "--release", "-p", pkg, "--example", "bench", "--message-format=json-render-diagnostics"],
    { stdout: "pipe", stderr: "inherit" },
  );
  if (proc.exitCode !== 0) {
    throw new Error(`cargo build failed for ${pkg} --example bench (exit ${proc.exitCode})`);
  }
  let executable: string | undefined;
  for (const line of proc.stdout.toString().split("\n")) {
    if (!line.trim()) continue;
    try {
      const msg = JSON.parse(line) as {
        reason?: string;
        target?: { name?: string; kind?: string[] };
        executable?: string | null;
      };
      if (
        msg.reason === "compiler-artifact" &&
        msg.target?.name === "bench" &&
        msg.target.kind?.includes("example") &&
        typeof msg.executable === "string"
      ) {
        executable = msg.executable;
      }
    } catch {
      // Non-JSON diagnostic line; ignore.
    }
  }
  if (!executable) {
    throw new Error(`cargo build did not report an executable for ${pkg} --example bench`);
  }
  mkdirSync(BENCH_BIN_DIR, { recursive: true });
  const dest = binPathFor(suite);
  copyFileSync(executable, dest);
  return dest;
}

function runNativeSuite(
  suite: "3d" | "2d" | "sim",
  executable: string,
  opts: BenchOptions,
): { adapter?: AdapterInfo; wall_ms: number; cases: BenchCase[] } {
  const argv = [executable, "--json"];
  for (const pat of opts.cases) {
    argv.push("--case", pat);
  }
  if (suite !== "sim") {
    if (opts.frames !== undefined) argv.push("--frames", String(opts.frames));
    if (opts.warmup !== undefined) argv.push("--warmup", String(opts.warmup));
    if (opts.size) argv.push("--size", `${opts.size[0]}x${opts.size[1]}`);
  } else if (opts.frames !== undefined) {
    argv.push("--frames", String(opts.frames));
  }

  const proc = Bun.spawnSync(argv, { stdout: "pipe", stderr: "inherit" });
  if (proc.exitCode !== 0) {
    throw new Error(`${suite} benchmark exited with code ${proc.exitCode}`);
  }
  const stdout = proc.stdout.toString().trim();
  const parsed = JSON.parse(stdout) as {
    adapter?: AdapterInfo;
    wall_ms: number;
    cases: BenchCase[];
  };
  return parsed;
}

function buildBrowserSuite(): void {
  if (!Bun.which("wasm-bindgen")) {
    throw new Error(
      "wasm-bindgen CLI is missing; install matching version with `cargo install wasm-bindgen-cli --version <ver> --locked`",
    );
  }
  const targetDir = process.env.CARGO_TARGET_DIR ?? "target";
  const steps: string[][] = [
    ["bun", "install", "--frozen-lockfile"],
    [
      "cargo",
      "build",
      "--profile",
      MEASURE_PROFILE,
      "-p",
      "sgl-3d-examples",
      "--example",
      "browser_baseline",
      "--target",
      "wasm32-unknown-unknown",
    ],
    [
      "wasm-bindgen",
      "--target",
      "web",
      "--out-dir",
      MEASURE_DIR,
      `${targetDir}/wasm32-unknown-unknown/${MEASURE_PROFILE}/examples/browser_baseline.wasm`,
    ],
  ];
  for (const argv of steps) {
    const res = Bun.spawnSync(argv, { stdout: "inherit", stderr: "inherit" });
    if (res.exitCode !== 0) {
      throw new Error(`browser bench build failed: ${argv.join(" ")}`);
    }
  }
}

async function runBrowserSuite(
  opts: BenchOptions,
): Promise<{ adapter?: AdapterInfo; wall_ms: number; benchCase: BenchCase }> {
  const { runMeasurement, validateBaseline } = await import("../browser/measurement");
  const frames = opts.frames ?? 120;
  const width = opts.size?.[0] ?? 0;
  const height = opts.size?.[1] ?? 0;
  const started = performance.now();
  const result = await runMeasurement({
    page: "baseline",
    dist: MEASURE_DIR,
    query: `frames=${frames}&local_shadows=1&capture=0&width=${width}&height=${height}`,
  });
  const wallMs = performance.now() - started;
  if (result.errors.length > 0) {
    throw new Error(`browser benchmark errors:\n${result.errors.join("\n")}`);
  }
  const raw = JSON.parse(result.report) as {
    frames: number;
    warmup_frames: number;
    adapter?: AdapterInfo;
    cpu_encode?: { median_ms: number; p95_ms: number };
    frame_complete_wall?: { median_ms: number; p95_ms: number };
    camera_draws?: { max: number };
    blended_draws?: { max: number };
    gpu?: {
      supported: boolean;
      measured_frames: number;
      total?: { median_ms: number; p95_ms: number } | null;
      passes?: Record<string, { median_ms: number }>;
    };
  };
  validateBaseline(raw);

  const passesMs: Record<string, number> = {};
  if (raw.gpu?.passes) {
    for (const [name, stats] of Object.entries(raw.gpu.passes)) {
      if (typeof stats?.median_ms === "number") {
        passesMs[name] = stats.median_ms;
      }
    }
  }

  const benchCase: BenchCase = {
    name: "browser-baseline",
    suite: "browser",
    frames: raw.frames,
    warmup: raw.warmup_frames,
    wall_ms: Math.round(wallMs * 100) / 100,
    gpu_supported: raw.gpu?.supported ?? false,
    gpu_measured_frames: raw.gpu?.measured_frames ?? 0,
    gpu_median_ms: raw.gpu?.total?.median_ms ?? null,
    gpu_p95_ms: raw.gpu?.total?.p95_ms ?? null,
    passes_ms: passesMs,
    cpu_encode_median_ms: raw.cpu_encode?.median_ms ?? 0,
    cpu_encode_p95_ms: raw.cpu_encode?.p95_ms ?? 0,
    frame_median_ms: raw.frame_complete_wall?.median_ms ?? 0,
    frame_p95_ms: raw.frame_complete_wall?.p95_ms ?? 0,
    draws: (raw.camera_draws?.max ?? 0) + (raw.blended_draws?.max ?? 0),
    camera_draws: raw.camera_draws?.max ?? 0,
    blended_draws: raw.blended_draws?.max ?? 0,
  };

  return {
    adapter: raw.adapter,
    wall_ms: wallMs,
    benchCase,
  };
}

function currentGitCommit(): string | null {
  const proc = Bun.spawnSync(["git", "rev-parse", "HEAD"], { stdout: "pipe", stderr: "pipe" });
  if (proc.exitCode !== 0) return null;
  const sha = proc.stdout.toString().trim();
  return sha.length > 0 ? sha : null;
}

export async function runBench(args: string[]): Promise<void> {
  const opts = parseBenchArgs(args);

  // Two-file compare mode: diff two saved reports without running benchmarks.
  if (opts.compareBefore && opts.compareAfter) {
    const before = (await Bun.file(opts.compareBefore).json()) as BenchReport;
    const after = (await Bun.file(opts.compareAfter).json()) as BenchReport;
    console.log(formatComparisonTable(before, after));
    return;
  }

  const suitesToRun = selectSuitesForCases(opts.suites, opts.cases);
  const nativeSuites = suitesToRun.filter((s): s is "3d" | "2d" | "sim" => s !== "browser");
  const runBrowser = suitesToRun.includes("browser");

  // Phase 1: build sequentially before timing benchmark execution.
  const executables = new Map<"3d" | "2d" | "sim", string>();
  for (const suite of nativeSuites) {
    const dest = binPathFor(suite);
    if (opts.skipBuild) {
      if (!existsSync(dest)) {
        throw new Error(
          `--skip-build requested but ${dest} does not exist; run once without --skip-build first`,
        );
      }
      executables.set(suite, dest);
    } else {
      executables.set(suite, buildNativeSuite(suite));
    }
  }
  if (runBrowser && !opts.skipBuild) {
    buildBrowserSuite();
  }

  // Phase 2: execute suites strictly sequentially (D-54).
  const execStart = performance.now();
  const cases: BenchCase[] = [];
  let adapter: AdapterInfo | null = null;

  for (const suite of nativeSuites) {
    const exe = executables.get(suite)!;
    const res = runNativeSuite(suite, exe, opts);
    if (!adapter && res.adapter) adapter = res.adapter;
    cases.push(...res.cases);
  }
  if (runBrowser) {
    const res = await runBrowserSuite(opts);
    if (!adapter && res.adapter) adapter = res.adapter;
    cases.push(res.benchCase);
  }

  const wallMs = Math.round((performance.now() - execStart) * 100) / 100;
  const report: BenchReport = {
    schema: 1,
    git_commit: currentGitCommit(),
    timestamp: new Date().toISOString(),
    platform: {
      os: process.platform,
      arch: process.arch,
    },
    adapter,
    wall_ms: wallMs,
    suites: suitesToRun,
    cases,
  };

  if (opts.output) {
    const parent = dirname(opts.output);
    if (parent && parent !== ".") {
      mkdirSync(parent, { recursive: true });
    }
    await Bun.write(opts.output, JSON.stringify(report, null, 2) + "\n");
  }

  console.log(formatSummaryTable(report));

  if (opts.compareBefore) {
    const before = (await Bun.file(opts.compareBefore).json()) as BenchReport;
    console.log("");
    console.log(formatComparisonTable(before, report));
  }
}
