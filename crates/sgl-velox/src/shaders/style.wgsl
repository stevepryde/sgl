// SPDX-License-Identifier: MIT OR Apache-2.0
// Scene::style replaces these functions. No entry points or bindings are
// required from the game. Use only the inputs available in the calling pass.

// Material callbacks. 'mat' is (variant, alpha cutoff, parameter 0, parameter 1).
fn displace(v: Vertex) -> vec3f { return v.p; }
fn finish_surface(input: MaterialSurface, ctx: SurfaceContext) -> MaterialSurface {
    var s = input;
    s.base_color *= ctx.instance;
    return s;
}
fn transmission() -> vec3f { return vec3f(0.); }
fn ambient_scale(p: vec3f) -> f32 { return 1.; }
fn finish_light(input: vec3f, s: MaterialSurface, p: vec3f, view: vec3f, rough: f32) -> vec3f {
    return input;
}
// Variant 1 receives the secondary mirror or the ocean reflection.
fn mirrored_surface() -> bool { return mat.x == 1.; }

// Environment and irradiance callbacks.
fn sky_layer(base: vec3f, ray: vec3f) -> vec3f { return base; }
fn atmosphere(ctx: EffectContext) -> vec3f { return vec3f(0.); }
fn extra_irradiance(p: vec3f) -> vec3f { return vec3f(0.); }
fn pulse(e: Emitter) -> f32 { return 1.; }

// Ocean callbacks. The default coast field covers the dense square and
// encodes distances from 0 to 16 metres. A white texel means open water.
fn coast_distance(x: vec2f) -> f32 {
    return 16. * textureSampleLevel(coast, linear, (x - water_origin) / 96., 0.).x;
}
fn swell_at(x: vec2f) -> f32 { return .2; }
fn local_wave(x: vec2f, t: f32) -> vec3f { return vec3f(0.); }
fn churn_at(x: vec2f) -> f32 { return 16.; }
fn whitewash(x: vec2f, t: f32, swell: f32, dist: f32) -> f32 { return 0.; }

// A soft billboard with premultiplication left to the blend stage.
fn sprite_color(v: Particle) -> vec4f {
    return vec4f(v.color.rgb, v.color.a * saturate(1. - dot(v.uv, v.uv)));
}
