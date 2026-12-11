// SGL3D's surface (the Surface contract, specs/sgl3d-architecture.md: the
// receiver layer where a receiver is nearer than the opaque surface, else the
// G-buffer) as the inputs of DiligentFX's effects (post_fx.rs).
@group(0) @binding(0) var stable_normal:texture_2d<f32>;
@group(0) @binding(1) var stable_material:texture_2d<f32>;
@group(0) @binding(2) var stable_f0:texture_2d<f32>;
@group(0) @binding(3) var stable_motion:texture_2d<f32>;
@group(0) @binding(4) var surface_depth:texture_depth_2d;
// x near plane, y the effect's far plane (metres).
@group(0) @binding(5) var<uniform> planes:vec4<f32>;
@group(0) @binding(6) var opaque_depth:texture_depth_2d;
@group(0) @binding(7) var surface_receivers:texture_2d<f32>;
// The planar coverage mask (planar_coverage.wgsl): where a planar
// reflector's surface is the surface, its reflection is the reflector's
// picture, which the planar method writes over the effect's result.
@group(0) @binding(8) var reflector_coverage:texture_2d<f32>;
// A frame Crystal SSR runs in (fs_main).
struct Inputs {
 // Depth under the effect's finite-far reversed projection (pDepthBufferSRV).
 @builtin(frag_depth) depth:f32,
 // World normal in [-1, 1] (pNormalBufferSRV, read as .xyz), and the
 // perceptual roughness in alpha (pMaterialBufferSRV, RoughnessChannel 3,
 // IsRoughnessPerceptual). The roughness is the G-buffer's (8-bit unorm) or
 // the receiver layer's (binary16), or 1, kept in binary16 so DiligentFX's
 // traced test (roughness <= threshold, DFX-62) takes no second 8-bit
 // quantization.
 @location(0) normal_roughness:vec4<f32>,
 // NDC current - previous position in xy, and the G-buffer's depth motion
 // (previous - current positive view depth in metres, the effect camera's
 // view z) and its validity in zw (pMotionVectorsSRV).
 @location(1) motion:vec4<f32>,
}
// SGL3D's infinite reversed-Z depth is near / z; the same z under a far
// plane F is (F d - near) / (F - near). Beyond F (the sky included) is the
// far plane.
fn inputs_depth(d:f32)->f32 {
 return max((planes.y*d-planes.x)/(planes.y-planes.x),0.);
}
// SGL3D motion is current - previous UV (+y down); Diligent's is NDC
// (+y up) and the shaders scale it by F3NDC_XYZ_TO_UVD_SCALE (0.5, -0.5).
fn inputs_motion(p:vec2<i32>)->vec4<f32> {
 let motion=textureLoad(stable_motion,p,0);
 return vec4(motion.xy*vec2(2.,-2.),motion.zw);
}
// Both are drawn with the vertex entry fullscreen_vs.
@fragment fn fs_main(@builtin(position) position:vec4<f32>)->Inputs {
 let p=vec2<i32>(position.xy);
 let d=textureLoad(surface_depth,p,0);
 // The traced lobe: the coat of a coated surface, else the base. Its
 // perceptual roughness on an unlit surface, 1, is never traced
 // (IsReflectionSample: roughness <= RoughnessThreshold < 1).
 let lobe=gbuffer_surface_lobe(d,textureLoad(opaque_depth,p,0),textureLoad(surface_receivers,p,0),textureLoad(stable_normal,p,0),textureLoad(stable_material,p,0),textureLoad(stable_f0,p,0));
 // A planar reflector's surface is not traced either: it takes that
 // roughness.
 let roughness=select(lobe.roughness,1.,planar_coverage_place(reflector_coverage,p)!=0u);
 return Inputs(inputs_depth(d),vec4(lobe.normal,roughness),inputs_motion(p));
}
// A frame without Crystal SSR: TAA reads the G-buffer's motion itself
// (TemporalAntiAliasingAttribs::motion_scale), so the depth alone.
@fragment fn fs_temporal(@builtin(position) position:vec4<f32>)->@builtin(frag_depth) f32 {
 return inputs_depth(textureLoad(surface_depth,vec2<i32>(position.xy),0));
}
