// SGL3D's surface (the Surface contract, specs/sgl3d-architecture.md: the
// receiver layer where a receiver is nearer than the opaque surface, else the
// G-buffer) as the normal and material Crystal SSR traces from
// (traced_inputs.rs). It reads the surface's depth and motion as they are.
@group(0) @binding(0) var stable_normal:texture_2d<f32>;
@group(0) @binding(1) var stable_material:texture_2d<f32>;
@group(0) @binding(2) var stable_f0:texture_2d<f32>;
@group(0) @binding(3) var surface_depth:texture_depth_2d;
@group(0) @binding(4) var opaque_depth:texture_depth_2d;
@group(0) @binding(5) var surface_receivers:texture_2d<f32>;
// The planar coverage mask (planar_coverage.wgsl): where a planar
// reflector's surface is the surface, its reflection is the reflector's
// picture, which the planar method writes over the effect's result.
@group(0) @binding(6) var reflector_coverage:texture_2d<f32>;
// The world normal in [-1, 1] (pNormalBufferSRV, read as .xyz) of the lobe
// the surface traces, the coat of a coated surface, else the base, and that
// lobe's perceptual roughness in alpha (pMaterialBufferSRV, RoughnessChannel
// 3, IsRoughnessPerceptual): the G-buffer's 8-bit unorm or the receiver
// layer's binary16, kept in binary16 so DiligentFX's traced test (roughness
// <= threshold, DFX-62) takes no second 8-bit quantization. The roughness is
// negative where no lobe is traced (DFX-71): the sky, an unlit surface and a
// planar reflector's. The normal stays, as a ray that hits the surface reads
// it.
@group(0) @binding(7) var traced_normal_roughness:texture_storage_2d<rgba16float,write>;
@compute @workgroup_size(8,8) fn pack_traced_inputs(@builtin(global_invocation_id) id:vec3<u32>) {
 if any(id.xy>=textureDimensions(traced_normal_roughness)) {
  return;
 }
 let p=vec2<i32>(id.xy);
 let d=textureLoad(surface_depth,p,0);
 var packed=vec4(0.,0.,0.,-1.);
 if d>0. {
  let opaque=textureLoad(opaque_depth,p,0);
  let f0=textureLoad(stable_f0,p,0);
  let lobe=gbuffer_surface_lobe(d,opaque,textureLoad(surface_receivers,p,0),textureLoad(stable_normal,p,0),textureLoad(stable_material,p,0),f0);
  // A receiver is always lit; only an opaque surface records f0's flag.
  let lit=gbuffer_under_receiver(d,opaque) || gbuffer_lit(f0);
  let traced=lit && planar_coverage_place(reflector_coverage,p)==0u;
  packed=vec4(lobe.normal,select(-1.,lobe.roughness,traced));
 }
 textureStore(traced_normal_roughness,p,packed);
}
