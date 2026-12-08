// Instanced sprite shader (AR-6, R-6).
//
// A static unit quad (0,0)..(1,1) is expanded per-instance into a world-space
// textured quad by a 2x3 affine. The fragment stage samples the bound page
// (nearest or linear, `SpritePass::set_filter`) and applies the modulate
// color (straight alpha) to it, for the pipeline's (src = One,
// dst = OneMinusSrcAlpha) premultiplied blend.
//
// Pages hold **premultiplied** texels (`SpritePass` premultiplies the
// game's straight-alpha pixels on upload), so linear filtering averages
// coverage-weighted colors and a transparent texel never darkens its
// neighbour's edge. Under `LightingSpace::Linear` pages are
// `Rgba8UnormSrgb`: the hardware decodes each texel to linear before
// filtering, and the stored bytes are the linear premultiplied color
// re-encoded, so a sample is linear premultiplied.
//
// Two fragment entry points share the vertex stage:
// - fs_main: single-target (the screen/UI channel — bypasses lighting). It
//   works in gamma (D-11): a linear page's texel is re-encoded first
//   (`PAGE_LINEAR`), and onto an sRGB target its result is decoded for the
//   store to encode again (`TARGET_SRGB`).
// - fs_scene: the world channel's MRT scene pass (R-6/PR-4). Besides the
//   albedo it writes:
//   * a screen-space **normal** target: the sprite's normal map decoded
//     (+R along its image's right, +G up its image) and turned onto the
//     screen (y-down) along the instance's `normal_axes`, which follow its
//     rotation, flips and any negative scale, re-encoded to [0,1] and
//     premultiplied by alpha — so translucent sprites lerp their normal over
//     what's below. Sprites without a normal map write the flat +Z
//     encoding.
//   * a **mask** target: rgb = the sprite's light-mask layers (1/2/4) and
//     a = the "has normal map" weight, both premultiplied by alpha — giving
//     the light pass fractional per-pixel layer coverage and normal weight.
//   The texel arrives in the pipeline's space (gamma, or linear from an
//   sRGB page) and so does the modulate.
//
// Flips are folded on the CPU into the per-instance UV rect (uv_min/uv_max
// may arrive swapped per axis) and the normal axes, so there is no flip
// attribute here.
//
// Every page sample goes through `page_uv`: the interpolated UV clamped to
// half a texel inside the instance's UV rect. Interior fragments sample
// exactly where they would unclamped (a 1:1 sprite stays texel-exact), while
// an edge fragment under linear sampling can never blend in the
// neighbouring atlas entry or padding. Under nearest sampling the clamp
// never changes which texel is read. A rect narrower than a texel on an
// axis samples its midpoint there, kept on the centers of the texels it
// touches.
//
// Shapes: an instance with shape.x > 0 is a signed-distance rounded rect
// instead of a textured quad (`shape_rgba`). Its UV rect carries the quad's
// local pixel extent (-e..e, centered), so `uv` interpolates to the local
// point; shape = (half width, half height, corner radius, border width) in
// those pixels. The edge coverage ramp is one target pixel wide (screen
// derivatives of the distance), the fill is `color`, the inner border band
// `border_color`, both premultiplied like the textured path. Every entry
// point samples and takes derivatives unconditionally (uniform control
// flow) and only then selects, so textured instances are unchanged. On the
// world channel a shape writes the flat normal and its light mask.
//
// Two more modes ride on shape.x for textured instances (sprite.rs
// `MODE_UNDERLAY`, `MODE_SOLID`):
// - shape.x = -1: the sprite is composited over an **underlay**, the alpha
//   of the page `shape.yz` (page UV) away from each sample, tinted
//   `border_color`. One quad then draws what two stacked sprites would: a
//   glyph over its baked outline. The underlay writes the flat normal.
// - shape.x = -2: the page texel is replaced by opaque white, so the
//   instance is its color alone and may be drawn with any page bound.

struct Camera {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera;

// Whether the page view decodes sRGB (`LightingSpace::Linear` pages), so a
// texel arrives linear premultiplied instead of gamma premultiplied.
override PAGE_LINEAR: bool = false;
// Whether fs_main's target encodes sRGB on store (an `*Srgb` format), so it
// writes linear premultiplied values for the store to encode.
override TARGET_SRGB: bool = false;

@group(1) @binding(0) var page_tex: texture_2d<f32>;
@group(1) @binding(1) var page_samp: sampler;
// The page's companion normal map (same placement as the diffuse page; a
// 1×1 dummy when the page has no normals — only sampled with misc.w = 0).
@group(1) @binding(2) var page_normal_tex: texture_2d<f32>;

struct VertexInput {
    // Static unit-quad corner, in [0,1]^2.
    @location(0) corner: vec2<f32>,
};

struct InstanceInput {
    // Affine columns (rotation * size) + translation, in the channel's camera
    // coordinates (pixels; or the world camera's units on the world channel).
    @location(1) model_x: vec2<f32>,
    @location(2) model_y: vec2<f32>,
    @location(3) translation: vec2<f32>,
    // UV sub-rect in normalized page coords (either end may be the smaller
    // one when the sprite is flipped).
    @location(4) uv_min: vec2<f32>,
    @location(5) uv_max: vec2<f32>,
    // RGBA modulate (straight alpha), in the pipeline's color space.
    @location(6) color: vec4<f32>,
    // rgb = light-mask layer bits (1/2/4), w = has-normal-map flag (R-6).
    @location(7) misc: vec4<f32>,
    // x > 0: a shape's half size, radius, border. x = 0: a sprite. x = -1:
    // a sprite over an underlay yz away in page UV. x = -2: a flat quad.
    @location(8) shape: vec4<f32>,
    // Shape border or underlay RGBA (straight alpha).
    @location(9) border_color: vec4<f32>,
    // Where the normal map's +X (xy) and +Y (zw) point on the screen,
    // y-down: unit vectors (sprite.rs `normal_axes`).
    @location(10) normal_axes: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) misc: vec4<f32>,
    @location(3) @interpolate(flat) shape: vec4<f32>,
    @location(4) @interpolate(flat) border_color: vec4<f32>,
    // The instance's UV rect (uv_min, uv_max), for `page_uv`.
    @location(5) @interpolate(flat) uv_rect: vec4<f32>,
    @location(6) @interpolate(flat) normal_axes: vec4<f32>,
};

@vertex
fn vs_main(vert: VertexInput, inst: InstanceInput) -> VertexOutput {
    let local = vert.corner;
    let world = vec2<f32>(
        inst.model_x.x * local.x + inst.model_y.x * local.y + inst.translation.x,
        inst.model_x.y * local.x + inst.model_y.y * local.y + inst.translation.y,
    );

    var out: VertexOutput;
    out.clip_pos = camera.view_proj * vec4<f32>(world, 0.0, 1.0);
    out.uv = mix(inst.uv_min, inst.uv_max, local);
    out.color = inst.color;
    out.misc = inst.misc;
    out.shape = inst.shape;
    out.border_color = inst.border_color;
    out.uv_rect = vec4<f32>(inst.uv_min, inst.uv_max);
    out.normal_axes = inst.normal_axes;
    return out;
}

// The page UV to sample: `in.uv` kept half a texel inside the instance's UV
// rect (whose ends may be swapped by flips). Where the rect is narrower than
// a texel that range is empty, so the rect's midpoint is used, kept on the
// centers of the texels the rect touches: a sample never reaches a texel
// outside the rect.
fn page_uv(in: VertexOutput) -> vec2<f32> {
    let dims = vec2<f32>(textureDimensions(page_tex));
    let half = 0.5 / dims;
    let lo = min(in.uv_rect.xy, in.uv_rect.zw);
    let hi = max(in.uv_rect.xy, in.uv_rect.zw);
    let mid = clamp(
        (lo + hi) * 0.5,
        (floor(lo * dims) + 0.5) / dims,
        (ceil(hi * dims) - 0.5) / dims,
    );
    let narrow = lo + half > hi - half;
    return clamp(in.uv, select(lo + half, mid, narrow), select(hi - half, mid, narrow));
}

// Premultiplied color of a shape instance at its local point `in.uv`.
// Called in uniform control flow (it takes derivatives) for every instance;
// the result is only used when `in.shape.x > 0`.
fn shape_rgba(in: VertexOutput) -> vec4<f32> {
    let half = in.shape.xy;
    let r = clamp(in.shape.z, 0.0, min(half.x, half.y));
    let q = abs(in.uv) - half + vec2<f32>(r);
    let d = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
    // Local pixels per target pixel along the distance gradient.
    let aa = max(length(vec2<f32>(dpdx(d), dpdy(d))), 1e-6);
    let outer = clamp(0.5 - d / aa, 0.0, 1.0);
    let b = in.shape.w;
    let inner = select(1.0, clamp(0.5 - (d + b) / aa, 0.0, 1.0), b > 0.0);
    let fill = vec4<f32>(in.color.rgb * in.color.a, in.color.a);
    let edge = vec4<f32>(in.border_color.rgb * in.border_color.a, in.border_color.a);
    return mix(edge, fill, inner) * outer;
}

// The page texel of a textured instance: opaque white for a flat quad
// (shape.x = -2), which then never depends on the bound page.
fn sprite_texel(in: VertexOutput, sampled: vec4<f32>) -> vec4<f32> {
    return select(sampled, vec4<f32>(1.0), in.shape.x == -2.0);
}

// The premultiplied underlay of an instance with shape.x = -1 at page UV
// `uv`: its color through the alpha of the texel shape.yz away. Zero for
// every other instance. The sample names its level, so it may sit in a
// branch and costs other instances nothing.
fn underlay_rgba(in: VertexOutput, uv: vec2<f32>) -> vec4<f32> {
    if in.shape.x != -1.0 {
        return vec4<f32>(0.0);
    }
    let a = textureSampleLevel(page_tex, page_samp, uv + in.shape.yz, 0.0).a
        * in.border_color.a;
    return vec4<f32>(in.border_color.rgb * a, a);
}

// IEC 61966-2-1 decode and encode (the functions the letterbox blit and
// composite use).
fn srgb_to_linear3(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn linear_to_srgb3(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

// A premultiplied color's straight rgb, clamped to [0, 1]; zero where it is
// fully transparent.
fn unpremultiply(c: vec4<f32>) -> vec3<f32> {
    let straight = clamp(c.rgb / max(c.a, 1e-6), vec3<f32>(0.0), vec3<f32>(1.0));
    return select(vec3<f32>(0.0), straight, c.a > 0.0);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let uv = page_uv(in);
    var texel = sprite_texel(in, textureSample(page_tex, page_samp, uv));
    let shape = shape_rgba(in);
    if PAGE_LINEAR {
        texel = vec4<f32>(linear_to_srgb3(unpremultiply(texel)) * texel.a, texel.a);
    }
    // The straight-alpha modulate over the premultiplied texel, over the
    // underlay where the instance has one.
    var sprite = vec4<f32>(texel.rgb * in.color.rgb * in.color.a, texel.a * in.color.a);
    sprite += (1.0 - sprite.a) * underlay_rgba(in, uv);
    var out = select(sprite, shape, in.shape.x > 0.0);
    if TARGET_SRGB {
        out = vec4<f32>(srgb_to_linear3(unpremultiply(out)) * out.a, out.a);
    }
    return out;
}

// --- World-channel MRT scene pass (R-6) --------------------------------------

struct SceneOutput {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) mask: vec4<f32>,
};

// The MRT outputs for a premultiplied page `texel` sampled at `uv` (already
// in the pipeline's color space): premultiplied albedo, screen-space normal,
// light mask.
fn scene_output(in: VertexOutput, uv: vec2<f32>, texel: vec4<f32>) -> SceneOutput {
    let a = texel.a * in.color.a;

    var out: SceneOutput;
    out.albedo = vec4<f32>(texel.rgb * in.color.rgb * in.color.a, a);

    // Screen-space normal: decode the map, turn its X and Y onto the
    // screen along the sprite's axes, re-encode; flat +Z where the instance
    // has no normal map. Sampled unconditionally (uniform control flow),
    // selected by the flag.
    let nm = textureSample(page_normal_tex, page_samp, uv).rgb * 2.0 - vec3<f32>(1.0);
    let turned = in.normal_axes.xy * nm.x + in.normal_axes.zw * nm.y;
    let mapped = vec3<f32>(turned, nm.z) * 0.5 + vec3<f32>(0.5);
    let enc = mix(vec3<f32>(0.5, 0.5, 1.0), mapped, in.misc.w);
    out.normal = vec4<f32>(enc * a, a);

    // Light-layer coverage + normal weight, premultiplied.
    out.mask = vec4<f32>(in.misc.rgb, in.misc.w) * a;
    return out;
}

// The MRT outputs for a shape: its premultiplied color as albedo, the flat
// normal and its light-mask layers, both weighted by coverage.
fn shape_scene_output(in: VertexOutput, rgba: vec4<f32>) -> SceneOutput {
    let a = rgba.a;
    var out: SceneOutput;
    out.albedo = rgba;
    out.normal = vec4<f32>(vec3<f32>(0.5, 0.5, 1.0) * a, a);
    out.mask = vec4<f32>(in.misc.rgb * a, 0.0);
    return out;
}

@fragment
fn fs_scene(in: VertexOutput) -> SceneOutput {
    let uv = page_uv(in);
    let texel = sprite_texel(in, textureSample(page_tex, page_samp, uv));
    var out = scene_output(in, uv, texel);
    let shape = shape_rgba(in);
    if in.shape.x > 0.0 {
        return shape_scene_output(in, shape);
    }
    // The underlay shows through what the sprite leaves uncovered, with
    // the flat normal and the instance's light layers.
    let under = (1.0 - out.albedo.a) * underlay_rgba(in, uv);
    out.albedo += under;
    out.normal += vec4<f32>(vec3<f32>(0.5, 0.5, 1.0) * under.a, under.a);
    out.mask += vec4<f32>(in.misc.rgb * under.a, 0.0);
    return out;
}
