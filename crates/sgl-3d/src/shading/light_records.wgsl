// The scene-light records every view shades from (group 0's `lights`, at
// each light's identity index) and each light's shadow in the local-light
// shadow atlas (group 0's `local_shadows`). Rust mirrors: shading/lights.rs;
// the layout test compares the two.
// Whether the pipeline evaluates spot light cones and spot shadow maps: off
// while the scene holds no spot lights (`LitConstants::spot_lights`), letting
// the backend strip `local_shadow_spot_soft` from fragment shaders.
override spot_lights_enabled:bool=true;
// One point, spot or rectangle light. A point or spot light's shading reads
// its first four rows and, for its shadow, its sixth; a rectangle's the
// first six. A spot's cookie (light_cookie.wgsl) reads its last two, which
// are zero for a light without one.
struct Light {
 position:vec3<f32>,
 // Filament's falloff: one over the squared range.
 inverse_square_range:f32,
 // Linear RGB times intensity per steradian; a rectangle's luminance.
 color:vec3<f32>,
 // Godot's light_specular: the scale of the light's specular lobes.
 specular:f32,
 // A spot light's unit direction or a rectangle's unit normal; zero for a
 // point light.
 direction:vec3<f32>,
 range:f32,
 // Filament's spot scale and offset; 0 and 1 leave a point light and a
 // rectangle whole.
 spot_scale:f32,
 spot_offset:f32,
 // LIGHT_PUNCTUAL or LIGHT_RECT.
 shape:u32,
 // Godot's volumetric_fog_energy: the scale of its light in the fog.
 fog_energy:f32,
 // A rectangle's half width along its width's axis (Bevy's RectLight right
 // times half its width), and half its height along Bevy's up, the width's
 // axis crossed with its normal.
 half_width:vec3<f32>,
 half_height:f32,
 // Godot's shadow_opacity: how dark its shadow is, 0 to 1
 // (shadow_sampling.wgsl's shadow_opacity_visibility).
 shadow_opacity:f32,
 // LIGHT_* bits.
 flags:u32,
 // A point or spot light's radius in metres (LightShape's radius): its
 // highlights spread over its sphere (pbr_sized_light), and a ray toward the
 // light ends at a point of it; zero for a rectangle, whose rays end on its
 // face.
 radius:f32,
 // A spot's cookie's place in the decal atlas, in atlas UV: offset in xy,
 // size in zw; all zero for a light without one.
 cookie_rect:vec4<f32>,
 // A cookied spot's unit right axis: its direction crossed with the
 // cookie's up (LightCookie::up).
 cookie_right:vec3<f32>,
 // A cookied spot's outer cone's cotangent, which fits its projector square
 // to the cone.
 cookie_cotangent:f32,
}
// A rectangle's half height along its height's axis: its width's axis
// crossed with its normal (Bevy's RectLight up).
fn light_rect_half_height(rect:Light)->vec3<f32> {
 return normalize(cross(rect.half_width,rect.direction))*rect.half_height;
}
// A scene light's shadow in the local-light shadow atlas, at its identity's
// index in group 0's `local_shadows`: its faces' places in the atlas and
// how a point projects into them. A cube has six faces around its light
// (View::local_shadow_face), a spot one (View::spot_shadow).
struct LocalShadow {
 // A spot face's reversed-Z projection, from the world, out to the range.
 clip_from_world:mat4x4<f32>,
 // Each face's top-left corner in atlas UV: face 2i in xy, 2i+1 in zw.
 corners:array<vec4<f32>,3>,
 // A face's size in atlas UV.
 size:f32,
 // The near plane of the faces' projections, in metres.
 near:f32,
 // World metres per atlas texel at a metre along a face's axis.
 texel_scale:f32,
 // LOCAL_SHADOW_NONE, LOCAL_SHADOW_CUBE, LOCAL_SHADOW_SPOT or LOCAL_SHADOW_UNAVAILABLE.
 kind:u32,
 // 1 while its static layers hold its static casters; 0 for a light that
 // moved this frame, whose faces hold every caster.
 layers:u32,
 // The faces drawn, bit i for face i (View::local_shadow_face's order for
 // a cube). A face not drawn keeps whatever its slot last held, and is
 // read as holding no caster.
 faces:u32,
 padding:array<u32,2>,
}
// Light.shape: a point or spot light, and a rectangle.
const LIGHT_PUNCTUAL:u32=0u;
const LIGHT_RECT:u32=1u;
// Light.flags: the light casts a shadow (Light::casts_shadow). The camera's
// surfaces, captures and ray hits take a light's shadow from its shadow
// record. Voxel lighting uses the same flag for structural visibility.
const LIGHT_CASTS_SHADOW:u32=1u;
// Light.flags: voxel GI gathers direct illumination from this light (Light::emits_into_gi).
const LIGHT_EMITS_INTO_GI:u32=2u;
// LocalShadow.kind: a light without a shadow, one with six cube faces, and
// a spot with one face.
const LOCAL_SHADOW_NONE:u32=0u;
const LOCAL_SHADOW_CUBE:u32=1u;
const LOCAL_SHADOW_SPOT:u32=2u;
// A requested shadow map outside the view or beyond atlas capacity.
const LOCAL_SHADOW_UNAVAILABLE:u32=3u;
