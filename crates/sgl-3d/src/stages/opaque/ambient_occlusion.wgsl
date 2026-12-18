// XeGTAO, Copyright (C) 2016-2021 Intel Corporation, SPDX-License-Identifier: MIT.
// FP32 math with XE_GTAO_COMPUTE_BENT_NORMALS; exact authority and platform
// differences: ambient_occlusion/README.md.
// Pure kernels: xegtao_kernels.wgsl.
struct Params {
    view: mat4x4<f32>,
    size: vec2<u32>,
    pixel_size: vec2<f32>,
    depth_unpack: vec2<f32>,
    ndc_mul: vec2<f32>,
    ndc_add: vec2<f32>,
    radius: f32,
    slices: u32,
    steps: u32,
    noise_index: u32,
}
// The most slices and steps a pixel takes, XeGTAO's Ultra preset, so its
// loops end whatever the parameters say.
const MOST_SLICES: u32 = 9u;
const MOST_STEPS: u32 = 3u;
// True for targets >= 16x16 whose pyramid mip extents exactly equal p.size >> mip,
// allowing branch-free hardware point/clamp sampling; false falls back to bounded
// integer mip loads for tiny (< 16px) targets.
override USE_SAMPLER: bool = true;
// True for Medium/High/Ultra (2+, 3+, 9+ slices) at >= 16x16: lockstep
// half-width alternating-parity checkerboard evaluation with full-resolution
// depth edges and bilateral reconstruction in denoise/temporal.
override CHECKERBOARD: bool = false;
// True for Low (1 slice) at >= 16x16: evaluates one visible receiver per 2x2
// block (alternating nearest/farthest linear depth by block parity, excluding
// sky; adapted from DiligentFX SSAO_ComputeDownsampledDepth.fx, Apache-2.0)
// into ceil(W/2) x ceil(H/2) working and bent targets for depth/normal-aware
// bilateral reconstruction in temporal.wgsl. Tiny (< 16px) targets stay
// full-rate with both flags false.
override HALF_RES: bool = false;
// XeGTAO's "move center pixel slightly towards camera" (XeGTAO.hlsli
// 279-284), for the working depth's format: 0.99999 over R32Float, 0.9992
// over R16Float, whose step is up to 2^-10 of the depth.
override DEPTH_BIAS: f32 = 0.99999;
// XeGTAO's default sample distribution (XeGTAO.h 109,
// XE_GTAO_DEFAULT_SAMPLE_DISTRIBUTION_POWER): "small crevices more
// important than big surfaces".
const SAMPLE_DISTRIBUTION_POWER: f32 = 2.0;
const PI: f32 = 3.1415926535897932384626433832795;
// The Hilbert curve's tile, texels across: hilbert_lut's extent.
const HILBERT_WIDTH: u32 = 64u;
// The view depth the working depth gives the sky (view_depth's clamp, the
// largest half float). A surface past it reads as sky too: the clamp
// already made the two one depth.
const SKY_VIEW_DEPTH: f32 = 65504.0;
// The least length a normal projected into a slice's plane is divided by. A
// normal along the slice's axis projects to nothing, and 0/0 is NaN, which
// WGSL lets a compiler assume never happens; that slice then counts only
// the 0.05 its projected length is raised to below, whatever its angle.
const LEAST_PROJECTED_LENGTH: f32 = 1e-6;
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var raw_depth: texture_depth_2d;
@group(0) @binding(2) var input_depth: texture_2d<f32>;
// The working depth's mips: r32float as written here, r16float where the
// device stores to it (`depth_format` in ambient_occlusion.rs).
@group(0) @binding(3) var output_depth0: texture_storage_2d<r32float, write>;
@group(0) @binding(4) var normals: texture_2d<f32>;
@group(0) @binding(5) var output_ao: texture_storage_2d<r32uint, write>;
@group(0) @binding(6) var input_ao: texture_2d<u32>;
@group(0) @binding(7) var output_depth1: texture_storage_2d<r32float, write>;
@group(0) @binding(8) var output_depth2: texture_storage_2d<r32float, write>;
@group(0) @binding(9) var output_depth3: texture_storage_2d<r32float, write>;
@group(0) @binding(10) var output_depth4: texture_storage_2d<r32float, write>;
@group(0) @binding(11) var hilbert_lut: texture_2d<u32>;
@group(0) @binding(12) var depth_sampler: sampler;
// The main pass's world-space bent normal (`pack4x8snorm`, 0 where none),
// beside `output_ao` and at its coordinates.
@group(0) @binding(13) var output_bent: texture_storage_2d<r32uint, write>;
fn sat(x:f32)->f32 { return clamp(x,0.0,1.0); }
fn bounded(q:vec2<i32>,size:vec2<u32>)->vec2<i32> { return clamp(q,vec2(0),vec2<i32>(size)-1); }
fn mip_size(mip:u32)->vec2<u32> { return max(vec2(1u),p.size >> vec2(mip)); }
fn depth_at(q:vec2<i32>,mip:u32)->f32 {
    return textureLoad(input_depth,bounded(q,mip_size(mip)),i32(mip)).x;
}
fn position(uv:vec2<f32>,z:f32)->vec3<f32> { return vec3((p.ndc_mul*uv+p.ndc_add)*z,z); }
fn view_depth(q:vec2<u32>)->f32 {
    let d=textureLoad(raw_depth,vec2<i32>(min(q,p.size-1u)),0);
    var z=SKY_VIEW_DEPTH;
    if d>0.0 {
        z=p.depth_unpack.x/(p.depth_unpack.y-d);
    }
    // Upstream ClampDepth uses #ifdef XE_GTAO_USE_HALF_FLOAT_PRECISION,
    // even when the selected FP32 mode defines that macro to zero.
    return clamp(z,0.0,SKY_VIEW_DEPTH);
}
fn filter_depth(d:vec4<f32>)->f32 {
    let weights=xegtao_depth_filter_weights(d,max(max(d.x,d.y),max(d.z,d.w)),p.radius);
    return dot(weights,d)/dot(weights,vec4(1.0));
}
// A parent's second child per axis: 1, or 0 where the child mip is one texel
// across there and the second child clamps onto the first, as loads clamp.
fn second_child(parent:vec2<u32>,child_mip:u32)->vec2<u32> {
    return min(parent*2u+1u,mip_size(child_mip)-1u)-parent*2u;
}
var<workgroup> scratch_depths:array<array<f32,8>,8>;
// XeGTAO_PrefilterDepths16x16 for mips 0-3: each 8x8 group filters a 16x16
// tile. Mip 4 would be a fifth storage texture, past WebGPU's default four
// per stage, so prefilter_depth4 writes it.
@compute @workgroup_size(8,8)
fn prefilter_depths(@builtin(global_invocation_id) id:vec3<u32>,@builtin(local_invocation_id) group_thread_id:vec3<u32>) {
    // MIP 0: the full-resolution view-space depth.
    let base_coord=id.xy;
    let pix_coord=base_coord*2u;
    let depth0=view_depth(pix_coord+vec2(0u,0u));
    let depth1=view_depth(pix_coord+vec2(1u,0u));
    let depth2=view_depth(pix_coord+vec2(0u,1u));
    let depth3=view_depth(pix_coord+vec2(1u,1u));
    store_depth0(pix_coord+vec2(0u,0u),depth0);
    store_depth0(pix_coord+vec2(1u,0u),depth1);
    store_depth0(pix_coord+vec2(0u,1u),depth2);
    store_depth0(pix_coord+vec2(1u,1u),depth3);
    // MIP 1: view_depth clamps the children as loads do.
    let dm1=filter_depth(vec4(depth0,depth1,depth2,depth3));
    if all(base_coord<mip_size(1u)) {
        textureStore(output_depth1,base_coord,vec4(dm1,0.0,0.0,0.0));
    }
    scratch_depths[group_thread_id.x][group_thread_id.y]=dm1;
    workgroupBarrier();
    // MIP 2
    if all(group_thread_id.xy%vec2(2u)==vec2(0u)) && all(base_coord/2u<mip_size(2u)) {
        let dm2=filter_scratch(group_thread_id.xy,1u,second_child(base_coord/2u,1u));
        textureStore(output_depth2,base_coord/2u,vec4(dm2,0.0,0.0,0.0));
        scratch_depths[group_thread_id.x][group_thread_id.y]=dm2;
    }
    workgroupBarrier();
    // MIP 3
    if all(group_thread_id.xy%vec2(4u)==vec2(0u)) && all(base_coord/4u<mip_size(3u)) {
        let dm3=filter_scratch(group_thread_id.xy,2u,second_child(base_coord/4u,2u));
        textureStore(output_depth3,base_coord/4u,vec4(dm3,0.0,0.0,0.0));
    }
}
fn store_depth0(q:vec2<u32>,z:f32) {
    if all(q<p.size) {
        textureStore(output_depth0,q,vec4(z,0.0,0.0,0.0));
    }
}
// The children a mip-1+ scratch texel at `at` filters, `stride` apart.
fn filter_scratch(at:vec2<u32>,stride:u32,second:vec2<u32>)->f32 {
    let far=at+second*stride;
    let in_tl=scratch_depths[at.x][at.y];
    let in_tr=scratch_depths[far.x][at.y];
    let in_bl=scratch_depths[at.x][far.y];
    let in_br=scratch_depths[far.x][far.y];
    return filter_depth(vec4(in_tl,in_tr,in_bl,in_br));
}
// Mip 4 from mip 3 (input_depth), XeGTAO's last DepthMIPFilter step.
@compute @workgroup_size(8,8)
fn prefilter_depth4(@builtin(global_invocation_id) id:vec3<u32>) {
    if any(id.xy>=mip_size(4u)) { return; }
    let s=vec2<i32>(id.xy*2u);
    let size3=mip_size(3u);
    let d=vec4(textureLoad(input_depth,bounded(s,size3),0).x,textureLoad(input_depth,bounded(s+vec2(1,0),size3),0).x,textureLoad(input_depth,bounded(s+vec2(0,1),size3),0).x,textureLoad(input_depth,bounded(s+vec2(1,1),size3),0).x);
    textureStore(output_depth4,id.xy,vec4(filter_depth(d),0.0,0.0,0.0));
}
fn noise(q: vec2<u32>) -> vec2<f32> {
    // Under half-resolution evaluation, index by 2x2 block coordinate. Under
    // checkerboard evaluation, index by half-width pair coordinate so
    // alternating parity frames see the full R2 sequence without even/odd
    // bias (a 2D Hilbert curve is bipartite: (x+y)&1 == hilbert&1).
    var cell = q;
    if HALF_RES {
        cell = q >> vec2(1u);
    } else if CHECKERBOARD {
        cell = vec2(q.x >> 1u, q.y);
    }
    return xegtao_noise(textureLoad(hilbert_lut, cell % vec2(HILBERT_WIDTH), 0).x, p.noise_index);
}
// Minimax approximation of F(c) = acos(c) - c * sqrt(1 - c^2) over [-1, 1],
// exploiting F(-c) = PI - F(c) and F(x) = (1 - x)^(3/2) * P3(x) for x in [0, 1].
// Max absolute error < 5.5e-6 across [-1, 1] using one sqrt per component and
// zero cos()/sin()/acos() calls.
fn horizon_f(c: vec2<f32>) -> vec2<f32> {
    let x = min(abs(c), vec2(1.0));
    let u = vec2(1.0) - x;
    let poly = ((0.0112143 * x - 0.0518781) * x + 0.3558676) * x + 1.5708018;
    let fx = u * sqrt(u) * poly;
    return select(vec2(PI) - fx, fx, c >= vec2(0.0));
}
// Exact nearest depth-pyramid mip for `clamp(log2(r_px) - 3.30, 0.0, 4.0)`
// without an SFU `log2`: mip k -> k+1 crosses at 2^(k + 3.8), so scaling by
// 2^(-3.8) aligns transitions to integer IEEE-754 exponents.
fn depth_mip(r_px: f32) -> f32 {
    let scaled = r_px * 0.071793647;
    let exp = i32((bitcast<u32>(scaled) >> 23u) & 255u) - 126;
    return f32(clamp(exp, 0, 4));
}
fn sample_depth_mip(uv: vec2<f32>, mip_f: f32) -> f32 {
    if USE_SAMPLER {
        return textureSampleLevel(input_depth, depth_sampler, uv, mip_f).x;
    }
    let mip = u32(mip_f);
    let size = mip_size(mip);
    return depth_at(vec2<i32>(floor(uv * vec2<f32>(size))), mip);
}
fn apply_step(
    horizon: vec2<f32>,
    low: vec2<f32>,
    center: vec3<f32>,
    center_ray: vec2<f32>,
    view_vec: vec3<f32>,
    step_ray: vec2<f32>,
    z0: f32,
    z1: f32,
    falloff_mul: f32,
) -> vec2<f32> {
    let delta0 = vec3((center_ray + step_ray) * z0, z0) - center;
    let delta1 = vec3((center_ray - step_ray) * z1, z1) - center;
    let d0_sq = dot(delta0, delta0);
    let d1_sq = dot(delta1, delta1);
    let inv0 = inverseSqrt(max(d0_sq, 1e-20));
    let inv1 = inverseSqrt(max(d1_sq, 1e-20));
    let dist = vec2(d0_sq * inv0, d1_sq * inv1);
    let weight = saturate(dist * falloff_mul + (1.0 / 0.615));
    let sample_horizon = vec2(dot(delta0, view_vec) * inv0, dot(delta1, view_vec) * inv1);
    return max(horizon, mix(low, sample_horizon, weight));
}
// XeGTAO_RotFromToMatrix (XeGTAO.hlsli 211-243; Moller and Hughes 1999)
// applied to `x`, for its one use: from (0, 0, -1) to `to`. Identity past
// upstream's 1 - 0.0003 threshold, as upstream.
fn rotate_from_view_axis(to: vec3<f32>, x: vec3<f32>) -> vec3<f32> {
    let e = -to.z;
    let v = vec3(to.y, -to.x, 0.0);
    let h = 1.0 / (1.0 + e);
    let rotated = e * x + cross(v, x) + (h * dot(v, x)) * v;
    return select(rotated, x, abs(e) > 1.0 - 0.0003);
}
// One pixel's XeGTAO result: its packed working word and its world-space
// bent normal (`pack4x8snorm`, 0 where degenerate).
struct Evaluated {
    word: u32,
    bent: u32,
}
// Evaluates XeGTAO's horizon integral for one surface pixel `id` at view depth
// `z_raw`, returning its packed working word (visibility + `packed` edges) and
// its bent normal.
fn evaluate_ao(id: vec2<u32>, z_raw: f32, packed: u32) -> Evaluated {
    let q = vec2<i32>(id);
    let z = z_raw * DEPTH_BIAS;
    let uv = (vec2<f32>(id) + 0.5) * p.pixel_size;
    let center_ray = p.ndc_mul * uv + p.ndc_add;
    let center = vec3(center_ray * z, z);
    let view_vec = normalize(-center);
    let world_normal = gbuffer_base_normal(textureLoad(normals, q, 0));
    let rh_normal = (p.view * vec4(world_normal, 0.0)).xyz;
    let normal = vec3(rh_normal.xy, -rh_normal.z);
    let n_dot_v = dot(normal, view_vec);
    let n_dot_v_sq = n_dot_v * n_dot_v;
    let n_ortho_xy = normal.xy - view_vec.xy * n_dot_v;
    let radius = p.radius * 1.457;
    let falloff_mul = -1.0 / (0.615 * radius);
    let ndc_pixel = p.ndc_mul * p.pixel_size;
    let screen_radius = radius / (z * ndc_pixel.x);
    var visibility = saturate((10.0 - screen_radius) * 0.01) * 0.5;
    let local_noise = noise(id);
    let slices = min(p.slices, MOST_SLICES);
    let steps = min(p.steps, MOST_STEPS);
    let inv_slices = 1.0 / f32(slices);
    let inv_steps = 1.0 / f32(steps);
    let r_step = inv_steps * inv_steps * screen_radius;
    let delta_phi = PI * inv_slices;
    let phi0 = local_noise.x * delta_phi;
    var dir = vec2(cos(phi0), sin(phi0));
    let rot = vec2(cos(delta_phi), sin(delta_phi));
    let step_phi = f32(steps) * 0.6180339887498948482;
    var slice_noise = local_noise.y;
    // Algorithm 2's bent normal (XeGTAO.hlsli 547-561) in the slices' shared
    // frame, whose view axis is (0, 0, -1): one rotation after the loop
    // replaces upstream's rotation a slice, as rotation is linear.
    var bent = vec3(0.0);
    for (var slice = 0u; slice < slices; slice++) {
        // Orthonormal slice basis (view_vec, ortho / |ortho|, axis):
        // |ortho|^2 = 1 - (dir . view_vec.xy)^2,
        // projected = (n . view_vec) * view_vec + (dot(dir, n_ortho_xy) / |ortho|) * ortho_unit.
        let dv = dot(dir, view_vec.xy);
        let inv_ortho = inverseSqrt(max(1.0 - dv * dv, 1e-12));
        let p_o = dot(dir, n_ortho_xy) * inv_ortho;
        let projected_length_sq = n_dot_v_sq + p_o * p_o;
        let inv_proj = inverseSqrt(max(projected_length_sq, LEAST_PROJECTED_LENGTH * LEAST_PROJECTED_LENGTH));
        let projected_length = projected_length_sq * inv_proj;
        let cos_norm = saturate(n_dot_v * inv_proj);
        let sin_norm = select(sign(p_o), clamp(p_o * inv_proj, -1.0, 1.0), n_dot_v >= 0.0);
        // cos(n + pi/2) = -sin(n), cos(n - pi/2) = +sin(n).
        let low = vec2(-sin_norm, sin_norm);
        var horizon = low;
        let dir_screen = vec2(dir.x, -dir.y);
        if steps == 2u {
            let u0 = fract(slice_noise);
            let u1 = 1.0 + fract(slice_noise + step_phi);
            let r0 = u0 * u0 * r_step + XEGTAO_PIXEL_TOO_CLOSE;
            let r1 = u1 * u1 * r_step + XEGTAO_PIXEL_TOO_CLOSE;
            let o0 = round(dir_screen * r0);
            let o1 = round(dir_screen * r1);
            let uv0 = o0 * p.pixel_size;
            let uv1 = o1 * p.pixel_size;
            let m0 = depth_mip(r0);
            let m1 = depth_mip(r1);
            let z0a = sample_depth_mip(uv + uv0, m0);
            let z1a = sample_depth_mip(uv - uv0, m0);
            let z0b = sample_depth_mip(uv + uv1, m1);
            let z1b = sample_depth_mip(uv - uv1, m1);
            horizon = apply_step(horizon, low, center, center_ray, view_vec, o0 * ndc_pixel, z0a, z1a, falloff_mul);
            horizon = apply_step(horizon, low, center, center_ray, view_vec, o1 * ndc_pixel, z0b, z1b, falloff_mul);
        } else if steps == 3u {
            let u0 = fract(slice_noise);
            let u1 = 1.0 + fract(slice_noise + step_phi);
            let u2 = 2.0 + fract(slice_noise + 2.0 * step_phi);
            let r0 = u0 * u0 * r_step + XEGTAO_PIXEL_TOO_CLOSE;
            let r1 = u1 * u1 * r_step + XEGTAO_PIXEL_TOO_CLOSE;
            let r2 = u2 * u2 * r_step + XEGTAO_PIXEL_TOO_CLOSE;
            let o0 = round(dir_screen * r0);
            let o1 = round(dir_screen * r1);
            let o2 = round(dir_screen * r2);
            let uv0 = o0 * p.pixel_size;
            let uv1 = o1 * p.pixel_size;
            let uv2 = o2 * p.pixel_size;
            let m0 = depth_mip(r0);
            let m1 = depth_mip(r1);
            let m2 = depth_mip(r2);
            let z0a = sample_depth_mip(uv + uv0, m0);
            let z1a = sample_depth_mip(uv - uv0, m0);
            let z0b = sample_depth_mip(uv + uv1, m1);
            let z1b = sample_depth_mip(uv - uv1, m1);
            let z0c = sample_depth_mip(uv + uv2, m2);
            let z1c = sample_depth_mip(uv - uv2, m2);
            horizon = apply_step(horizon, low, center, center_ray, view_vec, o0 * ndc_pixel, z0a, z1a, falloff_mul);
            horizon = apply_step(horizon, low, center, center_ray, view_vec, o1 * ndc_pixel, z0b, z1b, falloff_mul);
            horizon = apply_step(horizon, low, center, center_ray, view_vec, o2 * ndc_pixel, z0c, z1c, falloff_mul);
        } else {
            var step_n = slice_noise;
            for (var step = 0u; step < steps; step++) {
                let u = f32(step) + fract(step_n);
                step_n += step_phi;
                let r_px = u * u * r_step + XEGTAO_PIXEL_TOO_CLOSE;
                let mip_f = depth_mip(r_px);
                let offset_px = round(dir_screen * r_px);
                let offset_uv = offset_px * p.pixel_size;
                let z0 = sample_depth_mip(uv + offset_uv, mip_f);
                let z1 = sample_depth_mip(uv - offset_uv, mip_f);
                horizon = apply_step(horizon, low, center, center_ray, view_vec, offset_px * ndc_pixel, z0, z1, falloff_mul);
            }
        }
        // Algebraic horizon integral:
        // arc0 + arc1 = 0.5 * (cos_norm * (2 - c0^2 - c1^2) + sin_norm * (F(c1) - F(c0)))
        // where c1 = horizon.x, c0 = horizon.y, F(c) = acos(c) - c * sqrt(1 - c^2).
        let f_vals = horizon_f(horizon);
        let arc = 0.5 * (cos_norm * (2.0 - dot(horizon, horizon)) + sin_norm * (f_vals.x - f_vals.y));
        let weight = mix(projected_length, 1.0, 0.05);
        visibility += weight * arc;
        // Upstream's t0 and t1 with h1 = acos(horizon.x), h0 = -acos(horizon.y)
        // and n = sign * acos(cos_norm), by angle sums and triple angles from
        // the cosines, as the integral above avoids acos.
        let ch = horizon;
        let root = sqrt(max(vec2(0.0), vec2(1.0) - ch * ch));
        let sh = vec2(root.x, -root.y);
        let cosine_cubes = dot(ch * ch, ch);
        let sine_cubes = dot(sh * sh, sh);
        let t0 = (cos_norm * sine_cubes + sin_norm * (4.0 + cosine_cubes - 3.0 * (ch.x + ch.y))) / 3.0;
        let t1 = (cos_norm * (2.0 - cosine_cubes) + sin_norm * sine_cubes) / 3.0;
        bent += weight * vec3(dir * t0, -t1);
        dir = vec2(dir.x * rot.x - dir.y * rot.y, dir.x * rot.y + dir.y * rot.x);
        slice_noise += 0.6180339887498948482;
    }
    visibility = max(0.03, pow(max(0.0, visibility * inv_slices), 2.2));
    // To world space through the view's rotation transposed, from this pass's
    // positive-depth view space.
    let view_bent = rotate_from_view_axis(view_vec, bent);
    let rotation = mat3x3(p.view[0].xyz, p.view[1].xyz, p.view[2].xyz);
    let world_bent = unit_or_zero(vec3(view_bent.xy, -view_bent.z) * rotation);
    return Evaluated(pack_working(working_visibility(visibility), packed), pack_bent(world_bent));
}
// 18x10 mip-0 depth tile (720 B): used as 10x10 for full-rate 8x8 tiles and
// 18x10 for checkerboard 16x8 pixel-pair tiles.
var<workgroup> main_depth_tile: array<f32, 180>;

fn pair_edges(index: u32, z: f32) -> u32 {
    return xegtao_pack_edges(xegtao_edges(z, vec4(
        main_depth_tile[index - 1u], main_depth_tile[index + 1u],
        main_depth_tile[index - 18u], main_depth_tile[index + 18u],
    )));
}
// 2x2 half-resolution representative block candidate count (AR-12).
const HALF_BLOCK_CANDIDATES: u32 = 4u;

@compute @workgroup_size(8, 8)
fn main_pass(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    if HALF_RES {
        let half_size = (p.size + vec2(1u)) >> vec2(1u);
        if any(id.xy >= half_size) { return; }
        let base = id.xy * 2u;
        let want_far = ((id.x + id.y) & 1u) != 0u;
        var has_surface = false;
        var best_z = 0.0;
        var best_offset = 0u;
        var best_coord = base;
        // Fixed 2x2 block scan in raster order (0,0), (1,0), (0,1), (1,1) (AR-12):
        // alternating nearest/farthest non-sky receiver by fixed block parity.
        for (var idx = 0u; idx < HALF_BLOCK_CANDIDATES; idx++) {
            let dx = idx & 1u;
            let dy = idx >> 1u;
            let c = base + vec2(dx, dy);
            if all(c < p.size) {
                let z = textureLoad(input_depth, vec2<i32>(c), 0).x;
                if z < SKY_VIEW_DEPTH {
                    let nearer = z < best_z;
                    let farther = z > best_z;
                    let better = !has_surface || select(nearer, farther, want_far);
                    if better {
                        has_surface = true;
                        best_z = z;
                        best_offset = idx;
                        best_coord = c;
                    }
                }
            }
        }
        let q_half = vec2<i32>(id.xy);
        if !has_surface {
            textureStore(
                output_ao,
                q_half,
                vec4(pack_half_working(working_visibility(1.0), 0u) | WORKING_SKY, 0u, 0u, 0u),
            );
            textureStore(output_bent, q_half, vec4(0u));
            return;
        }
        let evaluated = evaluate_ao(best_coord, best_z, best_offset);
        textureStore(output_ao, q_half, vec4(evaluated.word, 0u, 0u, 0u));
        textureStore(output_bent, q_half, vec4(evaluated.bent, 0u, 0u, 0u));
    } else {
        let tid = lid.y * 8u + lid.x;
        if CHECKERBOARD {
            let max_xy = vec2<i32>(p.size) - 1;
            let tile_origin = vec2<i32>(i32(wid.x * 16u) - 1, i32(wid.y * 8u) - 1);
            let i0 = tid;
            main_depth_tile[i0] = textureLoad(input_depth, clamp(tile_origin + vec2<i32>(i32(i0 % 18u), i32(i0 / 18u)), vec2(0), max_xy), 0).x;
            let i1 = tid + 64u;
            main_depth_tile[i1] = textureLoad(input_depth, clamp(tile_origin + vec2<i32>(i32(i1 % 18u), i32(i1 / 18u)), vec2(0), max_xy), 0).x;
            if tid < 52u {
                let i2 = tid + 128u;
                main_depth_tile[i2] = textureLoad(input_depth, clamp(tile_origin + vec2<i32>(i32(i2 % 18u), i32(i2 / 18u)), vec2(0), max_xy), 0).x;
            }
        } else {
            let tile_origin = vec2<i32>(wid.xy * 8u) - vec2(1, 1);
            let t0 = vec2<i32>(i32(tid % 10u), i32(tid / 10u));
            main_depth_tile[tid] = depth_at(tile_origin + t0, 0u);
            if tid < 36u {
                let idx2 = tid + 64u;
                let t1 = vec2<i32>(i32(idx2 % 10u), i32(idx2 / 10u));
                main_depth_tile[idx2] = depth_at(tile_origin + t1, 0u);
            }
        }
        // Every invocation loads the tile before out-of-bounds lanes can return.
        workgroupBarrier();
        if CHECKERBOARD {
            let base_x = id.x * 2u;
            let y = id.y;
            if base_x >= p.size.x || y >= p.size.y { return; }
            let left = (lid.y + 1u) * 18u + lid.x * 2u + 1u;
            let depths = vec2(main_depth_tile[left], main_depth_tile[left + 1u]);
            let edges = vec2(pair_edges(left, depths.x), pair_edges(left + 1u, depths.y));
            let sky = depths >= vec2(SKY_VIEW_DEPTH);
            // A disconnected receiver cannot borrow from its neighbours. Use the
            // pair's one search there first, and never spend it on sky.
            let priority = select(select(vec2(1u), vec2(2u), edges == vec2(0u)), vec2(0u), sky);
            let alternate = (y + p.noise_index) & 1u;
            let side = select(u32(priority.y > priority.x), alternate, priority.x == priority.y);
            let parity = select(0u, side, base_x + 1u < p.size.x);
            let skipped = 1u - parity;
            let open_sky = pack_working(working_visibility(1.0), 0u) | WORKING_SKY;
            let skip_word = select(pack_working(0u, edges[skipped]), open_sky, sky[skipped]);
            var active_word = open_sky;
            var active_bent = 0u;
            if !sky[parity] {
                let evaluated = evaluate_ao(vec2(base_x + parity, y), depths[parity], edges[parity]);
                active_word = evaluated.word;
                active_bent = evaluated.bent;
            }
            // Pack both pixels of the horizontal pair into one coalesced R32Uint
            // store at `(id.x, y)`, halving `working` write and read bandwidth.
            let pair_word = pack_checker_pair(active_word, skip_word, parity);
            textureStore(output_ao, vec2<i32>(i32(id.x), i32(y)), vec4(pair_word, 0u, 0u, 0u));
            // The pair's one bent normal, its active pixel's.
            textureStore(output_bent, vec2<i32>(i32(id.x), i32(y)), vec4(active_bent, 0u, 0u, 0u));
            return;
        }
        if any(id.xy >= p.size) { return; }
        let q = vec2<i32>(id.xy);
        let center_idx = (lid.y + 1u) * 10u + (lid.x + 1u);
        let z = main_depth_tile[center_idx];
        // Nothing at the sky is occluded: it takes full visibility without a
        // search, and no edges, as DiligentFX's SSAO skips background pixels
        // (ambient_occlusion/README.md). Its mark keeps the denoiser from
        // blending it into a surface.
        if z >= SKY_VIEW_DEPTH {
            textureStore(output_ao, q, vec4(pack_working(working_visibility(1.0), 0u) | WORKING_SKY, 0u, 0u, 0u));
            textureStore(output_bent, q, vec4(0u));
            return;
        }
        let edges = xegtao_edges(
            z,
            vec4(
                main_depth_tile[center_idx - 1u],
                main_depth_tile[center_idx + 1u],
                main_depth_tile[center_idx - 10u],
                main_depth_tile[center_idx + 10u],
            ),
        );
        let packed = xegtao_pack_edges(edges);
        let evaluated = evaluate_ao(id.xy, z, packed);
        textureStore(output_ao, q, vec4(evaluated.word, 0u, 0u, 0u));
        textureStore(output_bent, q, vec4(evaluated.bent, 0u, 0u, 0u));
    }
}
fn working_at(q: vec2<i32>) -> u32 {
    let c = bounded(q, p.size);
    if CHECKERBOARD {
        let pair = textureLoad(input_ao, vec2(c.x >> 1, c.y), 0).x;
        return unpack_checker_side(pair, u32(c.x & 1));
    }
    return textureLoad(input_ao, c, 0).x;
}
// 18x10 working-word tile for an 8x8 workgroup filtering 16x8 pixels + 1px halo (720 B).
var<workgroup> denoise_tile: array<u32, 180>;
// XeGTAO_Denoise: each invocation filters two horizontally adjacent pixels
// from the shared 18x10 LDS tile (~2.81 global loads/thread instead of 12).
@compute @workgroup_size(8, 8)
fn denoise(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tile_origin = vec2<i32>(i32(wid.x * 16u) - 1, i32(wid.y * 8u) - 1);
    let tid = lid.y * 8u + lid.x;
    let i0 = tid;
    denoise_tile[i0] = working_at(tile_origin + vec2<i32>(i32(i0 % 18u), i32(i0 / 18u)));
    let i1 = tid + 64u;
    denoise_tile[i1] = working_at(tile_origin + vec2<i32>(i32(i1 % 18u), i32(i1 / 18u)));
    if tid < 52u {
        let i2 = tid + 128u;
        denoise_tile[i2] = working_at(tile_origin + vec2<i32>(i32(i2 % 18u), i32(i2 / 18u)));
    }
    workgroupBarrier();
    let pix_coord_base = vec2<i32>(id.xy * vec2(2u, 1u));
    if any(vec2<u32>(pix_coord_base) >= p.size) { return; }
    let q = pix_coord_base;
    let r0 = lid.y * 18u + lid.x * 2u;
    let r1 = r0 + 18u;
    let r2 = r1 + 18u;
    let above = vec4(denoise_tile[r0], denoise_tile[r0 + 1u], denoise_tile[r0 + 2u], denoise_tile[r0 + 3u]);
    let middle = vec4(denoise_tile[r1], denoise_tile[r1 + 1u], denoise_tile[r1 + 2u], denoise_tile[r1 + 3u]);
    let below = vec4(denoise_tile[r2], denoise_tile[r2 + 1u], denoise_tile[r2 + 2u], denoise_tile[r2 + 3u]);
    let first = denoise_pixel(middle.y, vec4(middle.x, middle.z, above.y, below.y),
        vec4(above.x, above.z, below.x, below.z));
    textureStore(output_ao, q, vec4(first, 0u, 0u, 0u));
    if u32(q.x + 1) < p.size.x {
        let second = denoise_pixel(middle.z, vec4(middle.y, middle.w, above.z, below.z),
            vec4(above.y, above.w, below.y, below.w));
        textureStore(output_ao, q + vec2(1, 0), vec4(second, 0u, 0u, 0u));
    }
}

fn denoise_pixel(center: u32, cardinal: vec4<u32>, corners: vec4<u32>) -> u32 {
    if (center & WORKING_SKY) != 0u { return 255u; }
    if (center & WORKING_UNSET) != 0u {
        return skipped_visibility(cardinal, skipped_weights(center, cardinal));
    }
    return evaluated_visibility(center, cardinal, corners, evaluated_weights(center, cardinal, corners));
}
