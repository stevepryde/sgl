// The browser lane (testing.md 5): sgl-velox's WebGPU smoke, built by
// `bun scripts/tasks.ts check-browser`, runs on `sgl_webgpu` in headless
// Chromium under Playwright. Every check must report `ok`, and the page must
// log no error. Uses the `chromium` channel for the GPU's WebGPU adapter, as
// `browser/sgl3d.test.ts` explains.
import { expect, test } from "bun:test";
import { chromium } from "playwright";

const HOST = "127.0.0.1";
const DIST = process.env.SGL_BROWSER_PROBE_DIR ?? "target/browser-probe";
const CHECKS = [
  "sky",
  "moving foreground",
  "direct and indirect light",
  "shadow invalidation",
  "odd dimension resize",
  "bgra and srgb encoding",
  "tour water reflection",
];

const PAGE_HTML = `<!doctype html>
<meta charset="utf-8">
<title>sgl-velox browser smoke</title>
<link rel="icon" href="data:,">
<pre id="report">running…</pre>
<script type="module">
  import init, { run } from "./velox_browser.js";
  const out = document.getElementById("report");
  try {
    await init();
    const report = await run();
    out.textContent = report;
    window.__sglReport = report;
  } catch (error) {
    out.textContent = \`FAIL init: \${error}\`;
    window.__sglReport = \`FAIL init: \${error}\\n\`;
  }
</script>
`;

function servePage() {
  const types: Record<string, string> = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript",
    ".wasm": "application/wasm",
  };
  return Bun.serve({
    hostname: HOST,
    port: 0,
    async fetch(request) {
      const path = new URL(request.url).pathname;
      if (path === "/") {
        return new Response(PAGE_HTML, { headers: { "content-type": types[".html"] } });
      }
      if (!/^\/(?:snippets\/[a-zA-Z0-9_-]+\/)?[a-zA-Z0-9_]+\.(js|wasm)$/.test(path)) {
        return new Response("not found", { status: 404 });
      }
      const body = Bun.file(`${DIST}${path}`);
      if (!(await body.exists())) return new Response("not found", { status: 404 });
      const type = types[path.slice(path.lastIndexOf("."))] ?? types[".html"];
      return new Response(body, { headers: { "content-type": type } });
    },
  });
}

test(
  "sgl-velox passes its WebGPU smoke checks on sgl_webgpu in headless Chromium",
  async () => {
    let server: ReturnType<typeof servePage> | undefined;
    let browser: Awaited<ReturnType<typeof chromium.launch>> | undefined;
    try {
      server = servePage();
      browser = await chromium.launch({ channel: "chromium" });
      const page = await browser.newPage();
      const errors: string[] = [];
      page.on("pageerror", (error) => errors.push(`page error: ${error.stack ?? error}`));
      page.on("crash", () => errors.push("page crash: Chromium renderer crashed"));
      page.on("console", (message) => {
        if (message.type() === "warning") console.log(`console warning: ${message.text()}`);
        if (message.type() === "error") errors.push(`console error: ${message.text()}`);
      });
      await page.goto(`http://${HOST}:${server.port}/`);
      const deadline = Date.now() + 60_000;
      let report: string | null = null;
      while (report === null) {
        if (Date.now() > deadline) {
          throw new Error(
            `the sgl-velox smoke test never reported${errors.length ? `:\n${errors.join("\n")}` : ""}`,
          );
        }
        report = await page.evaluate(
          () => (window as unknown as { __sglReport?: string }).__sglReport ?? null,
        );
        if (report === null) await new Promise((resolve) => setTimeout(resolve, 200));
      }
      console.log(report.trimEnd());
      const lines = report.trim().split("\n");
      expect(lines.filter((line) => line.startsWith("FAIL"))).toEqual([]);
      for (const check of CHECKS) {
        expect(lines.some((line) => line.startsWith(`ok ${check}:`)), check).toBe(true);
      }
      expect(errors).toEqual([]);
    } finally {
      await browser?.close();
      server?.stop(true);
    }
  },
  90_000,
);
