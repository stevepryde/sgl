// WGSL port of Godot Engine's
// servers/rendering/renderer_rd/shaders/effects/screen_space_reflection_resolve.glsl
// (resolve_half) and of the SSR sampling in
// servers/rendering/renderer_rd/shaders/forward_clustered/scene_forward_clustered.glsl
// (resolve_full) (https://github.com/godotengine/godot, revision
// ed1daf0bf001b61586d9930840f2f1394092c079, 4.7.2-stable), MIT licensed
// (LICENSE-godot.txt). Modified: translated to WGSL; the normal-roughness
// buffers hold perceptual roughness directly, without Godot's dynamic-object
// encoding; the mip level is R32F; at full size, Godot's forward pass samples
// the mip chain where resolve_full writes it once for SGL3D's composition.
// Half-resolution UVs use the allocated texture dimensions, including odd sizes.
// Resolve neighborhoods use floor-based texel centers at the top/left borders,
// retaining interior weights, and clamp color and metadata together at all borders.
// The inverse tone map is godot_reflections_tone_map.wgsl's, which decodes the
// confidence with the radiance (D-120) and keeps a trace value that rounded
// to 1.0 in RGBA16F finite (#322). resolve_half writes nothing but 0 for a
// pixel the trace does not trace (the sky, roughness at or above
// ROUGHNESS_CUTOFF), whose reflection composition and the receivers take
// none of, before it reads its four samples; Godot's resolves every pixel.

// SGL3D's surface depth, which the half-size depth was taken from.
@group(0) @binding(0) var source_depth: texture_depth_2d;
@group(0) @binding(1) var source_normal_roughness: texture_2d<f32>;
@group(0) @binding(2) var source_depth_half: texture_2d<f32>;
@group(0) @binding(3) var source_normal_roughness_half: texture_2d<f32>;
@group(0) @binding(4) var source_color: texture_2d<f32>;
@group(0) @binding(5) var source_mip_level: texture_2d<f32>;
@group(0) @binding(6) var output_color: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var linear_sampler: sampler;

// Each 8x8 full-resolution workgroup reads only 6x6 = 36 unique half-resolution
// texels. Cooperatively cache them in workgroup memory and skip empty tiles.
const HALF_TILE_DIM: u32 = 6u;
const HALF_TILE_TEXELS: u32 = HALF_TILE_DIM * HALF_TILE_DIM;

var<workgroup> tile_any_active: atomic<u32>;
var<workgroup> tile_active_uniform: u32;
var<workgroup> tile_color: array<vec4<f32>, HALF_TILE_TEXELS>;
var<workgroup> tile_normal_rough: array<vec4<lpfloat>, HALF_TILE_TEXELS>;
var<workgroup> tile_depth: array<f32, HALF_TILE_TEXELS>;

fn load_half_tile_texel(half_origin: vec2<i32>, local_idx: u32) {
	if (local_idx >= HALF_TILE_TEXELS) {
		return;
	}
	let half_size = vec2<i32>(textureDimensions(source_color));
	let tx = i32(local_idx % HALF_TILE_DIM);
	let ty = i32(local_idx / HALF_TILE_DIM);
	let sample_pos = clamp(half_origin + vec2<i32>(tx, ty), vec2<i32>(0), half_size - 1);
	let sample_depth = textureLoad(source_depth_half, sample_pos, 0).x;
	let sample_normal_roughness = textureLoad(source_normal_roughness_half, sample_pos, 0);
	let sample_roughness = sample_normal_roughness.w;
	// Untraced blocks are absent support. A traced miss, in contrast,
	// must contribute its zero confidence to the weighted average.
	if (sample_depth == 0.0 || sample_roughness >= ROUGHNESS_CUTOFF) {
		tile_depth[local_idx] = -1.0;
		tile_color[local_idx] = vec4<f32>(0.0);
		tile_normal_rough[local_idx] = vec4<lpfloat>(0.0);
	} else {
		let sample_normal = normalize(sample_normal_roughness.xyz * 2.0 - 1.0);
		let uv = (vec2<f32>(sample_pos) + 0.5) / vec2<f32>(half_size);
		let mip_level = textureLoad(source_mip_level, sample_pos, 0).x * 14.0;
		tile_depth[local_idx] = sample_depth;
		tile_normal_rough[local_idx] = vec4<lpfloat>(vec4<f32>(sample_normal, sample_roughness));
		// Invert the tone mapping we applied in the main trace pass.
		tile_color[local_idx] = ssr_inverse_tone_map(textureSampleLevel(source_color, linear_sampler, uv, mip_level));
	}
}

fn eval_cached_sample(
	depth: f32,
	normal: vec3<f32>,
	roughness: f32,
	idx: u32,
	color: ptr<function, vec4<f32>>,
	weight: ptr<function, f32>,
) {
	let sample_depth = tile_depth[idx];
	if (sample_depth < 0.0) {
		*color = vec4<f32>(0.0);
		*weight = 0.0;
		return;
	}
	let nr = vec4<f32>(tile_normal_rough[idx]);
	*color = tile_color[idx];

	const DEPTH_FACTOR = 2048.0;
	const NORMAL_FACTOR = 32.0;
	const ROUGHNESS_FACTOR = 16.0;

	let depth_diff = abs(depth - sample_depth);
	let weight_depth = exp(-depth_diff * DEPTH_FACTOR);

	let normal_diff = clamp(1.0 - dot(normal, nr.xyz), 0.0, 1.0);
	let weight_normal = exp(-normal_diff * NORMAL_FACTOR);

	let roughness_diff = abs(roughness - nr.w);
	let weight_roughness = exp(-roughness_diff * ROUGHNESS_FACTOR);

	*weight = weight_depth * weight_normal * weight_roughness;
}

@compute @workgroup_size(8, 8, 1)
fn resolve_half(
	@builtin(global_invocation_id) global_id: vec3<u32>,
	@builtin(workgroup_id) workgroup_id: vec3<u32>,
	@builtin(local_invocation_index) local_idx: u32,
) {
	let pixel_pos = vec2<i32>(global_id.xy);
	let screen_size = vec2<i32>(textureDimensions(output_color));
	let in_bounds = all(pixel_pos < screen_size);

	if (local_idx == 0u) {
		atomicStore(&tile_any_active, 0u);
	}
	workgroupBarrier();

	var depth = 0.0;
	var normal = vec3<f32>(0.0);
	var roughness = ROUGHNESS_CUTOFF;
	var is_active = false;

	if (in_bounds) {
		depth = textureLoad(source_depth, pixel_pos, 0);
		if (depth != 0.0) {
			let normal_roughness = textureLoad(source_normal_roughness, pixel_pos, 0);
			roughness = normal_roughness.w;
			if (roughness < ROUGHNESS_CUTOFF) {
				normal = normalize(normal_roughness.xyz * 2.0 - 1.0);
				is_active = true;
			}
		}
		if (!is_active) {
			textureStore(output_color, pixel_pos, vec4<f32>(0.0));
		}
	}

	if (is_active) {
		atomicStore(&tile_any_active, 1u);
	}
	workgroupBarrier();

	if (local_idx == 0u) {
		tile_active_uniform = atomicLoad(&tile_any_active);
	}
	if (workgroupUniformLoad(&tile_active_uniform) == 0u) {
		return;
	}

	// Cooperatively fetch and inverse-tone-map the 6x6 half-res support once per tile.
	let half_origin = vec2<i32>(workgroup_id.xy) * 4 - 1;
	load_half_tile_texel(half_origin, local_idx);
	workgroupBarrier();

	if (!is_active) {
		return;
	}

	// Convert the full-resolution pixel center to half-resolution texel centers.
	let half_tex_coord = (vec2<f32>(pixel_pos) + 0.5) * 0.5 - 0.5;
	let base_pixel = vec2<i32>(floor(half_tex_coord));
	let bilinear_weights = fract(half_tex_coord);
	let base_local = vec2<u32>(base_pixel - half_origin);
	let row0 = base_local.y * HALF_TILE_DIM + base_local.x;
	let row1 = row0 + HALF_TILE_DIM;

	var color0: vec4<f32>;
	var color1: vec4<f32>;
	var color2: vec4<f32>;
	var color3: vec4<f32>;
	var weight0: f32;
	var weight1: f32;
	var weight2: f32;
	var weight3: f32;

	eval_cached_sample(depth, normal, roughness, row0, &color0, &weight0);
	eval_cached_sample(depth, normal, roughness, row0 + 1u, &color1, &weight1);
	eval_cached_sample(depth, normal, roughness, row1, &color2, &weight2);
	eval_cached_sample(depth, normal, roughness, row1 + 1u, &color3, &weight3);

	weight0 *= (1.0 - bilinear_weights.x) * (1.0 - bilinear_weights.y);
	weight1 *= bilinear_weights.x * (1.0 - bilinear_weights.y);
	weight2 *= (1.0 - bilinear_weights.x) * bilinear_weights.y;
	weight3 *= bilinear_weights.x * bilinear_weights.y;

	var result_color = color0 * weight0 + color1 * weight1 + color2 * weight2 + color3 * weight3;
	let result_weight = weight0 + weight1 + weight2 + weight3;
	if (result_weight > 0.0) {
		result_color /= result_weight;
	} else {
		result_color = vec4<f32>(0.0);
	}

	textureStore(output_color, pixel_pos, result_color);
}

// scene_forward_clustered.glsl's "process ssr" at full size
// (SCREEN_SPACE_EFFECTS_FLAGS_RESOLVE_SSR): the mip chain at the pixel's mip
// level, with the trace pass's tone mapping inverted. Premultiplied alpha.
@compute @workgroup_size(8, 8, 1)
fn resolve_full(@builtin(global_invocation_id) global_id: vec3<u32>) {
	let pixel_pos = vec2<i32>(global_id.xy);
	let screen_size = vec2<f32>(textureDimensions(output_color));

	if (any(vec2<f32>(pixel_pos) >= screen_size)) {
		return;
	}

	let screen_uv = (vec2<f32>(pixel_pos) + 0.5) / screen_size;
	var ssr_mip_level = textureLoad(source_mip_level, pixel_pos, 0).x;
	ssr_mip_level *= 14.0;
	let ssr = ssr_inverse_tone_map(textureSampleLevel(source_color, linear_sampler, screen_uv, ssr_mip_level));

	textureStore(output_color, pixel_pos, ssr);
}
