// The view's first active directional light (shading::uniforms::PrimarySunUniform),
// composed into both Frame (uniforms.wgsl) and HdrEffectFrame (hdr_effect_pass.wgsl).
struct PrimarySun {
 // Unit world-space direction toward the light; zero with no active light.
 sun_dir:vec3<f32>,
 // Linear RGB normal-incidence illuminance (color * illuminance, after
 // atmospheric transmission under a procedural sky); zero with no active light.
 sun_color:vec3<f32>,
}
