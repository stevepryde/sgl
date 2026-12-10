// Writes crates/sgl-audio/src/hrtf_kemar.bin: the head-related impulse
// responses sgl-audio's native binaural mode filters each ear with
// (crates/sgl-audio/src/hrtf.rs).
//
// The source is the diffuse-field equalized set of Gardner and Martin's KEMAR
// measurements (MIT Media Lab, 1994, https://sound.media.mit.edu/resources/KEMAR.html,
// diffuse.tar.Z; crates/sgl-audio/src/LICENSE-mit-kemar.txt): 368 positions
// from -40 to 90 degrees elevation and 0 to 180 degrees azimuth (clockwise
// from ahead), each a pair of 128-sample left and right responses at 44.1 kHz,
// 16-bit big-endian, interleaved left first. The set is symmetric, so a source
// at azimuth 360 - a takes position a's responses with the ears swapped.
//
// Each response is made minimum phase (real cepstrum, 4096-point transforms),
// which keeps its magnitude response and drops its onset delay: sgl-audio
// restores the interaural delay from Woodworth's spherical-head formula. The
// first 64 samples are kept, the last 8 faded out by a half Hann window, and
// the whole set scaled so that each ear's energy averages 1 over the measured
// sphere (every position weighted by the solid angle it stands for).
//
// Output: little-endian f32, row by row from -40 degrees up, positions by
// ascending azimuth, each the left then the right ear's 64 samples.
//
// Usage: bun scripts/kemar-hrtf.ts
import { writeFile } from "node:fs/promises";
import { resolve } from "node:path";

if (Bun.argv.length > 2) throw new Error("usage: bun scripts/kemar-hrtf.ts");

const SOURCE = "https://sound.media.mit.edu/resources/KEMAR/diffuse.tar.Z";
const RESPONSE_SAMPLES = 128;
const TAPS = 64;
const FADE = 8;
const FFT_SIZE = 4096;
/** Elevation in degrees and measurements around the full circle (hrtfdoc Table 1). */
const ROWS: [number, number][] = [
  [-40, 56], [-30, 60], [-20, 72], [-10, 72], [0, 72], [10, 72], [20, 72],
  [30, 60], [40, 56], [50, 45], [60, 36], [70, 24], [80, 12], [90, 1],
];

async function fetchTar(): Promise<Map<string, Uint8Array>> {
  const response = await fetch(SOURCE);
  if (!response.ok) throw new Error(`${SOURCE}: HTTP ${response.status}`);
  // gzip decompresses Unix compress (.Z) streams.
  const gzip = Bun.spawn(["gzip", "-dc"], { stdin: new Uint8Array(await response.arrayBuffer()), stdout: "pipe" });
  const tar = new Uint8Array(await new Response(gzip.stdout).arrayBuffer());
  if ((await gzip.exited) !== 0) throw new Error("gzip -dc failed");
  const files = new Map<string, Uint8Array>();
  for (let offset = 0; offset + 512 <= tar.length;) {
    const header = tar.subarray(offset, offset + 512);
    const name = new TextDecoder().decode(header.subarray(0, 100)).replace(/\0.*$/s, "");
    if (name === "") break;
    const size = parseInt(new TextDecoder().decode(header.subarray(124, 136)).replace(/\0.*$/s, "").trim(), 8);
    files.set(name.replace(/^\.\//, ""), tar.slice(offset + 512, offset + 512 + size));
    offset += 512 + Math.ceil(size / 512) * 512;
  }
  return files;
}

function fft(re: Float64Array, im: Float64Array, inverse: boolean): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const angle = ((inverse ? 2 : -2) * Math.PI) / len;
    const wr = Math.cos(angle);
    const wi = Math.sin(angle);
    for (let i = 0; i < n; i += len) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k;
        const b = a + len / 2;
        const br = re[b] * cr - im[b] * ci;
        const bi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - br;
        im[b] = im[a] - bi;
        re[a] += br;
        im[a] += bi;
        const next = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = next;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

/** The minimum-phase response with `response`'s magnitude, by the real cepstrum. */
function minimumPhase(response: number[]): Float64Array {
  const re = new Float64Array(FFT_SIZE);
  const im = new Float64Array(FFT_SIZE);
  response.forEach((sample, i) => (re[i] = sample));
  fft(re, im, false);
  let peak = 0;
  for (let i = 0; i < FFT_SIZE; i++) peak = Math.max(peak, Math.hypot(re[i], im[i]));
  // A floor 100 dB below the peak keeps the logarithm of a deep null finite.
  const floor = peak * 1e-5;
  for (let i = 0; i < FFT_SIZE; i++) {
    re[i] = Math.log(Math.max(Math.hypot(re[i], im[i]), floor));
    im[i] = 0;
  }
  fft(re, im, true);
  // Fold the cepstrum onto its causal half.
  for (let i = 1; i < FFT_SIZE / 2; i++) re[i] *= 2;
  for (let i = FFT_SIZE / 2 + 1; i < FFT_SIZE; i++) re[i] = 0;
  im.fill(0);
  fft(re, im, false);
  for (let i = 0; i < FFT_SIZE; i++) {
    const magnitude = Math.exp(re[i]);
    const phase = im[i];
    re[i] = magnitude * Math.cos(phase);
    im[i] = magnitude * Math.sin(phase);
  }
  fft(re, im, true);
  return re;
}

function kernel(response: number[]): number[] {
  const full = minimumPhase(response);
  return Array.from({ length: TAPS }, (_, i) => {
    const fadeIndex = i - (TAPS - FADE);
    const fade = fadeIndex < 0 ? 1 : 0.5 * (1 + Math.cos((Math.PI * (fadeIndex + 1)) / (FADE + 1)));
    return full[i] * fade;
  });
}

const files = await fetchTar();
const kernels: { left: number[]; right: number[]; weight: number }[] = [];
for (const [elevation, count] of ROWS) {
  const radians = (degrees: number) => (degrees * Math.PI) / 180;
  const band = Math.sin(radians(Math.min(elevation + 5, 90))) - Math.sin(radians(elevation - 5));
  const half = Math.floor(count / 2);
  for (let i = 0; i <= half; i++) {
    const azimuth = String(Math.round((i * 360) / count)).padStart(3, "0");
    const name = `diffuse/elev${elevation}/H${elevation}e${azimuth}a.dat`;
    const bytes = files.get(name);
    if (!bytes || bytes.length !== RESPONSE_SAMPLES * 4) throw new Error(`missing or short ${name}`);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const ear = (channel: number) =>
      Array.from({ length: RESPONSE_SAMPLES }, (_, n) => view.getInt16(4 * n + 2 * channel, false) / 32768);
    // Positions strictly between 0 and 180 degrees also stand for their mirror image.
    const mirrored = i > 0 && 2 * i !== count ? 2 : 1;
    kernels.push({ left: kernel(ear(0)), right: kernel(ear(1)), weight: (mirrored * band) / count });
  }
}
if (kernels.length !== 368) throw new Error(`expected 368 positions, read ${kernels.length}`);

const energy = (samples: number[]) => samples.reduce((sum, sample) => sum + sample * sample, 0);
let weighted = 0;
let total = 0;
for (const { left, right, weight } of kernels) {
  weighted += weight * (energy(left) + energy(right)) * 0.5;
  total += weight;
}
const scale = 1 / Math.sqrt(weighted / total);

const out = new Float32Array(kernels.length * 2 * TAPS);
kernels.forEach(({ left, right }, position) => {
  left.forEach((sample, i) => (out[(position * 2) * TAPS + i] = sample * scale));
  right.forEach((sample, i) => (out[(position * 2 + 1) * TAPS + i] = sample * scale));
});
const bytes = new Uint8Array(out.length * 4);
const view = new DataView(bytes.buffer);
out.forEach((sample, i) => view.setFloat32(4 * i, sample, true));
const destination = resolve(import.meta.dir, "../crates/sgl-audio/src/hrtf_kemar.bin");
await writeFile(destination, bytes);
console.log(`wrote ${destination} (${bytes.length} bytes, scale ${scale.toFixed(6)})`);
