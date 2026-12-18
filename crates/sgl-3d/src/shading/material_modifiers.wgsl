// Raster only. Rust mirror in shading::material.
struct MaterialModifiers {
 scale:f32,
 strength:f32,
 fade_start:f32,
 fade_end:f32,
 triplanar:u32,
 wetness:f32,
 porosity:f32,
 padding:u32,
}
@group(2) @binding(25) var<uniform> modifiers:MaterialModifiers;
