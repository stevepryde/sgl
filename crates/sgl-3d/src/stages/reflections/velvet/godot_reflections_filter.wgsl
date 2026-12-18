// WGSL port of Godot Engine's
// servers/rendering/renderer_rd/shaders/effects/screen_space_reflection_filter.glsl
// (https://github.com/godotengine/godot, revision
// ed1daf0bf001b61586d9930840f2f1394092c079, 4.7.2-stable), MIT licensed
// (LICENSE-godot.txt). Modified: translated to WGSL; push constants are a
// uniform; the destination is RGBA16F; a tap's weight takes the confidence
// its encoding holds (godot_reflections_tone_map.wgsl, D-120), where
// Godot's alpha is that confidence; tightened the workgroup tile to the exact
// 14x14 support (row-major LDS) and unrolled the 7-tap Gaussian with compile-time
// constant weights to avoid dynamic private-array indexing on Metal.

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var dest: texture_storage_2d<rgba16float, write>;

struct Params {
	screen_size: vec2<i32>,
	mip_level: u32,
	pad: i32,
}
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var source_sampler: sampler;

// 8x8 output tile + 3-texel radius on each side = 14x14 input support (196 texels)
// and 8x14 horizontal intermediate support (112 texels). Full FP32 storage preserves
// bilinearly interpolated HDR tone-map confidence (D-120); reusing `cache` in-place
// for the horizontal output keeps workgroup memory at 3,136 B (< 4 KB).
const TILE_IN_DIM: u32 = 14u;
const TILE_IN_TEXELS: u32 = TILE_IN_DIM * TILE_IN_DIM;
// Four passes of 64 invocations cover 196 <= 256 input texels (AR-12).
const TILE_LOAD_PASSES: u32 = 4u;

var<workgroup> cache: array<vec4<f32>, TILE_IN_TEXELS>;

// Godot's symmetric separable seven-tap Gaussian kernel.
const W0: f32 = 0.07130343198685299;
const W1: f32 = 0.1315141208431224;
const W2: f32 = 0.18987923288883812;
const W3: f32 = 0.21460642856237303;

fn tap_weight(c: vec4<f32>, min_w: f32) -> f32 {
	return mix(min_w, 1.0, ssr_confidence(c));
}

fn apply_gaus_horz(lx: u32, row: u32, min_w: f32) -> vec4<f32> {
	let base = row * TILE_IN_DIM + lx;
	let c0 = cache[base + 0u];
	let c1 = cache[base + 1u];
	let c2 = cache[base + 2u];
	let c3 = cache[base + 3u];
	let c4 = cache[base + 4u];
	let c5 = cache[base + 5u];
	let c6 = cache[base + 6u];

	let w0 = W0 * tap_weight(c0, min_w);
	let w1 = W1 * tap_weight(c1, min_w);
	let w2 = W2 * tap_weight(c2, min_w);
	let w3 = W3 * tap_weight(c3, min_w);
	let w4 = W2 * tap_weight(c4, min_w);
	let w5 = W1 * tap_weight(c5, min_w);
	let w6 = W0 * tap_weight(c6, min_w);

	let c = c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3 + c4 * w4 + c5 * w5 + c6 * w6;
	let w = w0 + w1 + w2 + w3 + w4 + w5 + w6;
	return select(vec4<f32>(0.0), c / w, w > 0.0);
}

fn apply_gaus_vert(lx: u32, ly: u32, min_w: f32) -> vec4<f32> {
	let base = ly * 8u + lx;
	let c0 = cache[base + 0u];
	let c1 = cache[base + 8u];
	let c2 = cache[base + 16u];
	let c3 = cache[base + 24u];
	let c4 = cache[base + 32u];
	let c5 = cache[base + 40u];
	let c6 = cache[base + 48u];

	let w0 = W0 * tap_weight(c0, min_w);
	let w1 = W1 * tap_weight(c1, min_w);
	let w2 = W2 * tap_weight(c2, min_w);
	let w3 = W3 * tap_weight(c3, min_w);
	let w4 = W2 * tap_weight(c4, min_w);
	let w5 = W1 * tap_weight(c5, min_w);
	let w6 = W0 * tap_weight(c6, min_w);

	let c = c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3 + c4 * w4 + c5 * w5 + c6 * w6;
	let w = w0 + w1 + w2 + w3 + w4 + w5 + w6;
	return select(vec4<f32>(0.0), c / w, w > 0.0);
}

fn get_sample(pixel_pos: vec2<i32>, size: vec2<f32>) -> vec4<f32> {
	return textureSampleLevel(source, source_sampler, (vec2<f32>(pixel_pos) + 0.5) / size, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(
	@builtin(global_invocation_id) global_id: vec3<u32>,
	@builtin(local_invocation_id) local_id: vec3<u32>,
	@builtin(workgroup_id) workgroup_id: vec3<u32>,
	@builtin(local_invocation_index) local_idx: u32,
) {
	let global = vec2<i32>(global_id.xy);
	let origin = vec2<i32>(workgroup_id.xy) * 8 - 3;
	let size = vec2<f32>(params.screen_size);
	let min_w = clamp(f32(params.mip_level) * 0.2, 0.0, 1.0);

	for (var pass_idx = 0u; pass_idx < TILE_LOAD_PASSES; pass_idx++) {
		let idx = local_idx + pass_idx * 64u;
		if (idx < TILE_IN_TEXELS) {
			let tx = i32(idx % TILE_IN_DIM);
			let ty = i32(idx / TILE_IN_DIM);
			cache[idx] = get_sample(origin + vec2<i32>(tx, ty), size);
		}
	}

	workgroupBarrier();

	let lx = local_id.x;
	let ly = local_id.y;
	let h0 = apply_gaus_horz(lx, ly, min_w);
	var h1 = vec4<f32>(0.0);
	if (ly < 6u) {
		h1 = apply_gaus_horz(lx, ly + 8u, min_w);
	}

	workgroupBarrier();

	cache[ly * 8u + lx] = h0;
	if (ly < 6u) {
		cache[(ly + 8u) * 8u + lx] = h1;
	}

	workgroupBarrier();

	if (any(global >= params.screen_size)) {
		return;
	}

	textureStore(dest, global, apply_gaus_vert(lx, ly, min_w));
}
