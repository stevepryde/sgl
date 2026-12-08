// The scene's packed vertex (the architecture's Vertex encoding): eight words
// in the ray source. Rust owner and encoder: shading::packed_vertex. A
// reader loads the words and decodes them here: the position is three f32;
// each 16-bit pair holds its first value in the low half.
//
// The UVs, colour and lightmap UV decode as Godot b130438's
// _unpack_vertex_attributes does (MIT, see LICENSE-godot.txt;
// servers/rendering/renderer_rd/shaders/forward_clustered/scene_forward_clustered.glsl);
// the tangent frame as Filament ef1a133's toTangentFrame does
// (shaders/src/common_math.glsl 159-174; Apache-2.0, see
// LICENSE-filament.txt), from its three smallest components and the index
// of the largest (D-180).
const PACKED_VERTEX_WORDS:u32=8u;
const PACKED_VERTEX_POSITION:u32=0u;
const PACKED_VERTEX_FRAME:u32=3u;
const PACKED_VERTEX_FRAME_CHART:u32=4u;
const PACKED_VERTEX_UV:u32=5u;
const PACKED_VERTEX_COLOR:u32=6u;
const PACKED_VERTEX_LIGHTMAP_UV:u32=7u;
// A vertex's frame: its normal, and its tangent with the bitangent's
// handedness in w (bitangent = cross(normal, tangent) * w).
struct PackedFrame {
 normal:vec3<f32>,
 tangent:vec4<f32>,
}
// A kept component of a frame's quaternion: 15 bits across +-1/sqrt(2)
// (0..=32766, so 0 and +-1/sqrt(2) are exact), the range of any component
// but the largest.
fn packed_vertex_frame_component(bits:u32)->f32 {
 return clamp(f32(bits&0x7fffu)*(2./32766.)-1.,-1.,1.)*0.70710678118654752;
}
// The frame of a vertex's `frame` and `frame_chart` words: the unit
// quaternion whose rotation's columns are its tangent, bitangent and normal,
// its largest component, left out and positive, rebuilt as the one that
// makes it unit; the handedness is bit 15 of `frame_chart`. Products and
// one square root, no sine or cosine.
fn packed_vertex_frame(frame:u32,frame_chart:u32)->PackedFrame {
 let kept=vec3(packed_vertex_frame_component(frame),packed_vertex_frame_component(frame>>15u),packed_vertex_frame_component(frame_chart));
 let largest=sqrt(max(1.-dot(kept,kept),0.));
 let at=frame>>30u;
 var q=vec4(kept,largest);
 if at==0u {
  q=vec4(largest,kept);
 } else if at==1u {
  q=vec4(kept.x,largest,kept.yz);
 } else if at==2u {
  q=vec4(kept.xy,largest,kept.z);
 }
 let normal=vec3(0.,0.,1.)+vec3(2.,-2.,-2.)*q.x*q.zwx+vec3(2.,2.,-2.)*q.y*q.wzy;
 let tangent=vec3(1.,0.,0.)+vec3(-2.,2.,-2.)*q.y*q.yxw+vec3(-2.,2.,2.)*q.z*q.zwx;
 return PackedFrame(normal,vec4(tangent,select(-1.,1.,(frame_chart&0x8000u)!=0u)));
}
// The lightmap chart's index in its mesh's table.
fn packed_vertex_chart(frame_chart:u32)->u32 {
 return frame_chart>>16u;
}
// The UV of `uv` across its mesh's rectangle `rect` (min in xy, extent in
// zw).
fn packed_vertex_uv(uv:u32,rect:vec4<f32>)->vec2<f32> {
 return rect.xy+unpack2x16unorm(uv)*rect.zw;
}
// The linear colour and alpha of `color`, whose colour is sRGB-encoded.
fn packed_vertex_color(color:u32)->vec4<f32> {
 let encoded=unpack4x8unorm(color);
 return vec4(srgb_to_linear(encoded.rgb),encoded.a);
}
fn packed_vertex_lightmap_uv(lightmap_uv:u32)->vec2<f32> {
 return unpack2x16unorm(lightmap_uv);
}
