// Octahedral unit-vector encoding from Bevy b56fc29d3016e641754765244b5ba3f9cc504671,
// crates/bevy_pbr/src/render/utils.wgsl (MIT, see LICENSE-bevy.txt).
// Modified: signed coordinates for float storage (no UNORM remap),
// octahedral_decode_signed, clamp in place of saturate. The G-buffer's
// normals and tangents (gbuffer.wgsl) and the ambient visibility's bent
// normal (ambient_visibility.wgsl) take it.
// Cigolle et al. 2014, "A Survey of Efficient Representations for Independent
// Unit Vectors", https://jcgt.org/published/0003/02/01/paper.pdf.
fn octahedral_encode(v:vec3<f32>)->vec2<f32> {
 let n=v/(abs(v.x)+abs(v.y)+abs(v.z));
 let wrap=(1.-abs(n.yx))*select(vec2(-1.),vec2(1.),n.xy>vec2(0.));
 return select(wrap,n.xy,n.z>=0.);
}
fn octahedral_decode(v:vec2<f32>)->vec3<f32> {
 var n=vec3(v,1.-abs(v.x)-abs(v.y));
 let t=clamp(-n.z,0.,1.);
 n=vec3(n.xy+select(vec2(t),vec2(-t),n.xy>=vec2(0.)),n.z);
 return normalize(n);
}
