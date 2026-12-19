import { expect, test } from "bun:test";
import { chromium } from "playwright";

const dist = process.env.SGL_BROWSER_PROBE_DIR ?? "target/browser-probe";

test("Web Audio plays only the selected stereo frames across pitch changes", async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    await page.route("http://localhost/**", (route) => {
      const path = new URL(route.request().url()).pathname;
      if (path === "/") return route.fulfill({ contentType: "text/html", body: "<!doctype html>" });
      return route.fulfill({ path: dist + path });
    });
    await page.goto("http://localhost/");
    const results = await page.evaluate(async () => {
      let context: Renderer;
      class Renderer extends OfflineAudioContext {
        decoding!: Promise<AudioBuffer>;
        limiter!: DynamicsCompressorNode;
        constructor() {
          super(2, 12, 48000);
          context = this;
        }
        // The offline clock starts only after the graph is assembled.
        get state(): AudioContextState { return "running"; }
        close() { return Promise.resolve(); }
        decodeAudioData(data: ArrayBuffer) {
          return this.decoding = super.decodeAudioData(data);
        }
        createDynamicsCompressor() {
          return this.limiter = super.createDynamicsCompressor();
        }
        createBufferSource() {
          const source = super.createBufferSource();
          // Tap the source before the low-pass and limiter change its samples.
          source.connect(this.destination);
          return source;
        }
      }
      Object.defineProperty(window, "AudioContext", { value: Renderer });
      const module = await import(location.origin + "/browser_audio.js");
      await module.default();
      const render = async (loop: boolean, singleFrame = false) => {
        const probe = new module.Probe(singleFrame ? 44100 : 48000);
        try {
          await context.decoding.catch(() => {});
          // Let the Rust decode continuation process the rejected promise
          // before playback reads the replacement revision.
          await new Promise((resolve) => setTimeout(resolve, 0));
          probe.play(loop, singleFrame);
          context.limiter.disconnect();
          const audio = await context.startRendering();
          return [Array.from(audio.getChannelData(0)), Array.from(audio.getChannelData(1))];
        } finally {
          probe.free();
        }
      };
      return [await render(false), await render(true), await render(false, true), await render(true, true)];
    });
    // Start halfway through the hit. The following hit begins at -1 on
    // the left, so reading it during interpolation would give -0.25.
    const silence = Array(8).fill(0);
    expect(results[0]).toEqual([
      [0.5, 0.5, 0.5, 0.5, ...silence],
      [-0.75, -0.75, -0.75, -0.75, ...silence],
    ]);
    expect(results[1]).toEqual([
      [0.5, 0.5, 0.5, 0.3125, 0.125, 0.1875, 0.25, 0.375, 0.5, 0.5, 0.5, 0.3125],
      [-0.75, -0.75, -0.75, -0.5, -0.25, -0.375, -0.5, -0.625, -0.75, -0.75, -0.75, -0.5],
    ]);
    // A pitched 44.1 kHz hit on a 48 kHz output must last just one frame.
    const tail = Array(11).fill(0);
    expect(results[2]).toEqual([[0.125, ...tail], [-0.25, ...tail]]);
    expect(results[3]).toEqual([Array(12).fill(0.125), Array(12).fill(-0.25)]);
  } finally {
    await browser.close();
  }
}, 10_000);
