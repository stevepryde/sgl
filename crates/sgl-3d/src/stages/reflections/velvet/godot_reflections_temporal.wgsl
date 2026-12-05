// Accumulates Godot's traced reflections over frames before its roughness
// filter. Godot's trace is deterministic, but TAA's jitter moves its depth,
// normal and radiance inputs every frame, so a thin bright hit appears at
// different pixels and the Gaussian mips spread each into a blob larger than
// TAA's neighbourhood. Wicked Engine's (revision
// 2ff1d9e7b36091d6edf9f823af77e6bc9af20e3b, MIT, see LICENSE-wicked.txt)
// shaders/ssr_temporalCS.hlsl, through temporal_reprojection.wgsl, as world
// rays accumulate. Modified: at Godot's traced size, on its tone-mapped
// premultiplied colour and confidence; no variance output; receiver depth is
// Godot's hi-z mip 0 and the pass keeps its own depth history; motion is at
// the traced size, from the pixel whose depth and normal-roughness the
// downsample kept at half resolution; pixels Godot does not trace (sky,
// roughness >= ROUGHNESS_CUTOFF) pass through. The result is written once,
// to the first level of the history half this frame writes: Godot's
// roughness filter builds its mip chain there and the resolve reads it, and
// the next frame accumulates over that level.
struct TemporalParams {
	// This frame's clip position to the previous frame's, neither with its
	// frame's jitter (TemporalView::reprojection).
	reprojection: mat4x4<f32>,
	// Traced width, height, 1/width, 1/height.
	size: vec4<f32>,
	// The previous reversed-Z infinite projection's near plane.
	previous_near: f32,
	// This frame's near plane.
	near: f32,
	// TEMPORAL_CONTINUES while history continues; clear, it resets.
	flags: u32,
	padding: u32,
	// Previous-minus-current raster jitter in +y-down UV space, for depth disocclusion.
	jitter_delta: vec2<f32>,
	padding_jitter: vec2<f32>,
}
const TEMPORAL_CONTINUES: u32 = 1u;
@group(0) @binding(0) var temporal_current: texture_2d<f32>;
@group(0) @binding(1) var temporal_history: texture_2d<f32>;
@group(0) @binding(2) var reprojection: texture_2d<f32>;
@group(0) @binding(3) var motion: texture_2d<f32>;
@group(0) @binding(4) var depth: texture_2d<f32>;
@group(0) @binding(5) var temporal_depth_history: texture_2d<f32>;
@group(0) @binding(6) var normal_roughness: texture_2d<f32>;
@group(0) @binding(7) var linear_sampler: sampler;
@group(0) @binding(8) var<uniform> params: TemporalParams;
@group(0) @binding(9) var history_output: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var depth_output: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
	let p = vec2<i32>(id.xy);
	if (any(vec2<f32>(id.xy) >= params.size.xy)) {
		return;
	}
	let z = textureLoad(depth, p, 0).x;
	textureStore(depth_output, p, vec4<f32>(z));
	let c = textureLoad(temporal_current, p, 0);
	let traced = z > 0.0 && textureLoad(normal_roughness, p, 0).w < ROUGHNESS_CUTOFF;
	if ((params.flags & TEMPORAL_CONTINUES) == 0u || !traced) {
		textureStore(history_output, p, c);
		return;
	}
	let view = TemporalView(params.reprojection, params.size, params.previous_near, params.near, params.jitter_delta);
	// SGL3D motion of the pixel whose depth `z` is.
	let moved = textureLoad(motion, p, 0);
	let accumulated = temporal_accumulate(view, p, c, moved, textureLoad(reprojection, p, 0).x, z);
	textureStore(history_output, p, max(accumulated.color, vec4<f32>(0.0)));
}
