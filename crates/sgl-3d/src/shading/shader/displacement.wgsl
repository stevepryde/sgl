// The same packed rest stream and context as the current raster evaluation.
struct SglRayJob {
 model:mat4x4f,
 instance:vec4f,
 time:f32,
 phase:f32,
 mesh:u32,
 vertices:u32,
 count:u32,
 triangles:u32,
 table:u32,
 bound:f32,
}
@group(0) @binding(0) var<uniform> sgl_job:SglRayJob;
@group(0) @binding(1) var<storage,read_write> sgl_words:array<u32>;

fn sgl_vec4(at:u32)->vec4f {
 return bitcast<vec4f>(vec4u(sgl_words[at],sgl_words[at+1u],sgl_words[at+2u],sgl_words[at+3u]));
}
fn sgl_point(at:u32)->vec3f {
 return bitcast<vec3f>(vec3u(sgl_words[at],sgl_words[at+1u],sgl_words[at+2u]));
}
