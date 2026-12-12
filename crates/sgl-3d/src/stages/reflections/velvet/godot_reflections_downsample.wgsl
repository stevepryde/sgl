// WGSL port of Godot Engine's
// servers/rendering/renderer_rd/shaders/effects/screen_space_reflection_downsample.glsl
// (https://github.com/godotengine/godot, revision
// ed1daf0bf001b61586d9930840f2f1394092c079, 4.7.2-stable), MIT licensed
// (LICENSE-godot.txt). Modified: translated to WGSL; the odd-size shader
// variants are branches on the source size; the source depth is SGL3D's
// surface depth itself (infinite reversed-Z, the sky 0, as Godot's), with no
// copy of it between; the normal-roughness buffer is RGBA16F; SGL3D's motion (screen motion, depth motion and its validity) is
// copied from the same pixel as the depth and normal-roughness, for the
// temporal pass. Select a traceable pixel where possible (Crystal, DFX-58),
// independently of the conservative nearest depth the hierarchy needs.

@group(0) @binding(0) var source_depth: texture_depth_2d;
@group(0) @binding(1) var source_normal_roughness: texture_2d<f32>;
@group(0) @binding(2) var dest_depth: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var dest_normal_roughness: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var source_motion: texture_2d<f32>;
@group(0) @binding(5) var dest_motion: texture_storage_2d<rgba16float, write>;

@group(0) @binding(6) var dest_receiver_depth: texture_storage_2d<r32float, write>;

// Even dimensions use 2 samples, odd dimensions cover the overlapping
// third texel of Godot's downsample. A one-pixel axis has only one sample.
const MAX_EXTENT: i32 = 3;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
	let pixel_pos = vec2<i32>(global_id.xy);
	if (any(pixel_pos >= vec2<i32>(textureDimensions(dest_depth)))) {
		return;
	}

	let size = vec2<i32>(textureDimensions(source_depth));
	let extent = min(size, vec2<i32>(2) + size % vec2<i32>(2));
	var winner = pixel_pos * 2;
	var receiver_depth = 0.0;
	var normal_roughness = vec4<f32>(0.0, 0.0, 0.0, 1.0);
	var blocker_depth = 0.0;
	var eligible = false;
	for (var y = 0; y < MAX_EXTENT; y++) {
		if (y >= extent.y) { break; }
		for (var x = 0; x < MAX_EXTENT; x++) {
			if (x >= extent.x) { break; }
			let p = pixel_pos * 2 + vec2<i32>(x, y);
			let depth = textureLoad(source_depth, p, 0);
			blocker_depth = max(blocker_depth, depth);
			if (depth == 0.0 || (eligible && depth <= receiver_depth)) { continue; }
			let surface = textureLoad(source_normal_roughness, p, 0);
			let traceable = surface.w < ROUGHNESS_CUTOFF;
			if (traceable || (!eligible && depth > receiver_depth)) {
				winner = p;
				receiver_depth = depth;
				normal_roughness = surface;
				eligible = traceable;
			}
		}
	}
	textureStore(dest_depth, pixel_pos, vec4<f32>(blocker_depth));
	textureStore(dest_receiver_depth, pixel_pos, vec4<f32>(receiver_depth));
	textureStore(dest_normal_roughness, pixel_pos, normal_roughness);
	textureStore(dest_motion, pixel_pos, textureLoad(source_motion, winner, 0));
}
