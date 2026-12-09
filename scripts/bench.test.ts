import { describe, expect, test } from "bun:test";

import {
  type BenchReport,
  formatComparisonTable,
  formatSignedDelta,
  formatSummaryTable,
  isDocsPath,
  parseBenchArgs,
  parseSize,
  percentile,
  selectSuitesForCases,
} from "./bench";

const sampleBefore: BenchReport = {
  schema: 1,
  git_commit: "11111111aaaa",
  timestamp: "2026-01-01T00:00:00.000Z",
  platform: { os: "darwin", arch: "arm64" },
  adapter: { name: "Test GPU", backend: "Metal", timestamps: true },
  wall_ms: 18_420.5,
  suites: ["3d", "2d", "sim"],
  cases: [
    {
      name: "opaque-overdraw",
      suite: "3d",
      wall_ms: 2100.0,
      gpu_supported: true,
      gpu_measured_frames: 96,
      gpu_median_ms: 4.5,
      gpu_p95_ms: 5.0,
      passes_ms: {
        "depth prepass": 0.8,
        opaque: 2.2,
        "ambient occlusion": 0.9,
        taa: 0.6,
      },
      cpu_scene_median_ms: 0.02,
      cpu_render_median_ms: 0.48,
      cpu_finish_median_ms: 0.1,
      draws: 48,
      gpu_writes_per_frame: 14,
      upload_bytes_per_frame: 16_384,
      buffers_created: 0,
    },
    {
      name: "2d-ui-panel-text",
      suite: "2d",
      wall_ms: 420.0,
      cpu_encode_median_ms: 0.35,
      frame_median_ms: 1.2,
      frame_p95_ms: 1.5,
    },
    {
      name: "sim-physics-world",
      suite: "sim",
      wall_ms: 180.0,
      us_per_step_median: 250.0,
      us_per_step_p95: 310.0,
      cpu_median_ms: 0.25,
      cpu_p95_ms: 0.31,
    },
  ],
};

const sampleAfter: BenchReport = {
  ...sampleBefore,
  git_commit: "22222222bbbb",
  wall_ms: 15_900.0,
  cases: [
    {
      ...sampleBefore.cases[0],
      gpu_median_ms: 3.6,
      gpu_p95_ms: 4.0,
      passes_ms: {
        "depth prepass": 0.7,
        opaque: 1.7,
        "ambient occlusion": 0.6,
        taa: 0.6,
      },
      cpu_render_median_ms: 0.38,
      gpu_writes_per_frame: 10,
      upload_bytes_per_frame: 12_288,
    },
    {
      ...sampleBefore.cases[1],
      cpu_encode_median_ms: 0.3,
      frame_median_ms: 1.0,
      frame_p95_ms: 1.3,
    },
    {
      ...sampleBefore.cases[2],
      us_per_step_median: 225.0,
      us_per_step_p95: 270.0,
      cpu_median_ms: 0.225,
      cpu_p95_ms: 0.27,
    },
  ],
};

describe("parseBenchArgs", () => {
  test("defaults to 3d, 2d, and sim without browser", () => {
    const opts = parseBenchArgs([]);
    expect(opts.suites).toEqual(["3d", "2d", "sim"]);
    expect(opts.cases).toEqual([]);
    expect(opts.browser).toBe(false);
    expect(opts.skipBuild).toBe(false);
  });

  test("parses suite, case, frames, warmup, size, browser, output, and two-file compare", () => {
    const opts = parseBenchArgs([
      "--suite",
      "3d",
      "--case",
      "opaque",
      "--frames",
      "120",
      "--warmup",
      "16",
      "--size",
      "1280x720",
      "--browser",
      "--skip-build",
      "--output",
      "target/bench.json",
      "--compare",
      "target/a.json",
      "target/b.json",
    ]);
    expect(opts.suites).toEqual(["3d", "browser"]);
    expect(opts.cases).toEqual(["opaque"]);
    expect(opts.frames).toBe(120);
    expect(opts.warmup).toBe(16);
    expect(opts.size).toEqual([1280, 720]);
    expect(opts.browser).toBe(true);
    expect(opts.skipBuild).toBe(true);
    expect(opts.output).toBe("target/bench.json");
    expect(opts.compareBefore).toBe("target/a.json");
    expect(opts.compareAfter).toBe("target/b.json");
  });

  test("accepts single-file compare followed by another flag", () => {
    const opts = parseBenchArgs(["--compare", "target/before.json", "--suite", "sim"]);
    expect(opts.compareBefore).toBe("target/before.json");
    expect(opts.compareAfter).toBeUndefined();
    expect(opts.suites).toEqual(["sim"]);
  });

  test("rejects invalid flags and docs/ output paths", () => {
    expect(() => parseBenchArgs(["--suite", "invalid"])).toThrow();
    expect(() => parseBenchArgs(["--frames", "0"])).toThrow();
    expect(() => parseBenchArgs(["--warmup", "-1"])).toThrow();
    expect(() => parseBenchArgs(["--size", "0x1080"])).toThrow();
    expect(() => parseBenchArgs(["--suite", "browser", "--frames", "30"])).toThrow();
    expect(() => parseBenchArgs(["--output", "docs/bench.json"])).toThrow();
    expect(() => parseBenchArgs(["--bogus"])).toThrow();
    expect(isDocsPath("docs/report.json")).toBe(true);
    expect(isDocsPath("target/bench.json")).toBe(false);
    expect(parseSize("1920x1080")).toEqual([1920, 1080]);
  });
});

describe("suite selection and percentiles", () => {
  test("filters suites by --case substring and errors on no match", () => {
    expect(selectSuitesForCases(["3d", "2d", "sim"], ["opaque"])).toEqual(["3d"]);
    expect(selectSuitesForCases(["3d", "2d", "sim"], ["2d-"])).toEqual(["2d"]);
    expect(selectSuitesForCases(["3d", "2d", "sim"], ["sim-"])).toEqual(["sim"]);
    expect(() => selectSuitesForCases(["3d", "2d"], ["nonexistent"])).toThrow();
  });

  test("computes median and p95 accurately", () => {
    const values = Array.from({ length: 100 }, (_, i) => i + 1);
    expect(percentile(values, 0.5)).toBe(51);
    expect(percentile(values, 0.95)).toBe(95);
    expect(percentile([], 0.5)).toBe(0);
  });
});

describe("report formatting and comparison", () => {
  test("JSON round-trip preserves schema and summary table includes all cases", () => {
    const roundTripped = JSON.parse(JSON.stringify(sampleBefore)) as BenchReport;
    expect(roundTripped.schema).toBe(1);
    expect(roundTripped.cases.length).toBe(3);

    const summary = formatSummaryTable(roundTripped);
    expect(summary).toContain("opaque-overdraw");
    expect(summary).toContain("2d-ui-panel-text");
    expect(summary).toContain("sim-physics-world");
    expect(summary).toContain("4.500ms");
    expect(summary).toContain("250.0us");
  });

  test("comparison table prints signed ms, us, bytes, and % deltas plus top passes", () => {
    expect(formatSignedDelta(4.5, 3.6, "ms")).toBe("-0.900ms (-20.0%)");
    expect(formatSignedDelta(250, 225, "us")).toBe("-25.0us (-10.0%)");

    const diff = formatComparisonTable(sampleBefore, sampleAfter);
    expect(diff).toContain("11111111 → 22222222");
    expect(diff).toContain("opaque-overdraw");
    expect(diff).toContain("-0.900ms (-20.0%)");
    expect(diff).toContain("-4096B (-25.0%)");
    expect(diff).toContain("-4.0 (-28.6%)");
    expect(diff).toContain("opaque");
    expect(diff).toContain("ambient occlusion");
    expect(diff).toContain("2d-ui-panel-text");
    expect(diff).toContain("sim-physics-world");
    expect(diff).toContain("-25.0us (-10.0%)");
  });
});
