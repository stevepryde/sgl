// One normal layer (MATERIAL_NORMAL_LAYERS; content::material::NormalLayer):
// the material's normal map drawn `scale` times per unit of its UVs, moving
// `cycles` whole repeats of the map along U and V each animation period, its
// slopes taken at `strength` with the material's normal_scale. Rust mirror:
// shading::material::NormalLayerUniform.
struct NormalLayer {
 cycles:vec2<f32>,
 scale:f32,
 strength:f32,
}
// A material's values as the GPU reads them: group 2's uniform
// (bind_material.wgsl) and the first words of its record in the scene's ray
// source (scene_rays.wgsl). Rust mirror: shading::material::MaterialUniform,
// packed from the typed SurfaceMaterial. Flags are MATERIAL_* bits, and
// its maps in effect MATERIAL_MAP_* bits in a word of their own.
struct Material {
 base:vec4<f32>,
 emission:vec3<f32>,
 environment_scale:f32,
 metallic:f32,
 roughness:f32,
 coat:f32,
 coat_roughness:f32,
 normal_scale:f32,
 bump_scale:f32,
 anisotropy_strength:f32,
 anisotropy_rotation:f32,
 alpha_cutoff:f32,
 visibility_group:u32,
 flags:u32,
 // glTF's occlusionTexture.strength, with MATERIAL_MAP_PACKED_OCCLUSION or
 // MATERIAL_MAP_OCCLUSION (material_occlusion).
 occlusion_strength:f32,
 // KHR_materials_ior's F0 times KHR_materials_specular's specular colour
 // factor, and its specular strength factor (material_specular,
 // material_dielectric_f0).
 specular_f0:vec3<f32>,
 specular:f32,
 normal_layers:array<NormalLayer,2>,
 maps:u32,
 // glTF's clearcoatNormalTexture.scale, with MATERIAL_MAP_COAT_NORMAL.
 coat_normal_scale:f32,
 // KHR_materials_iridescence's film: its strength (0 none), IOR and
 // thinnest and thickest thickness in nanometres.
 iridescence:f32,
 iridescence_ior:f32,
 iridescence_thickness:vec2<f32>,
 // Where its first sixteen map bindings sample (map_uv.wgsl): a bit, by
 // MATERIAL_SLOT_*, for each on the second UV set, and from
 // MAP_UV_TRANSFORMED_SHIFT for each whose transform is not the identity;
 // the rest are in the word of the map bindings past them
 // (material_more_map_*).
 map_uv_bits:u32,
 toon_shadow:u32,
 // KHR_materials_volume's Beer-Lambert attenuation coefficient per metre on
 // each channel, -ln(attenuation colour) / attenuation distance, finite
 // (shading::material::attenuation_coefficient), and
 // KHR_materials_transmission's factor, with MATERIAL_TRANSMISSIVE
 // (transmission.wgsl).
 attenuation:vec3<f32>,
 transmission:f32,
 // Its volume's thickness in the mesh's units, 0 for a thin wall; its IOR as
 // KHR_materials_ior writes it, 0 for an infinite one, which refraction
 // alone reads (F0 is specular_f0's); and KHR_materials_dispersion's 20 over
 // the Abbe number.
 thickness:f32,
 ior:f32,
 dispersion:f32,
 toon_rim:u32,
 // KHR_materials_sheen's linear colour (0 none) and perceptual roughness.
 sheen:vec3<f32>,
 sheen_roughness:f32,
 // KHR_materials_diffuse_transmission's colour, and the share of the light
 // the base diffuses that it passes to its other side (0 none).
 diffuse_transmission_color:vec3<f32>,
 diffuse_transmission:f32,
 // The first sixteen map bindings' sampler states (sampler_state.wgsl), a
 // byte by MATERIAL_SLOT_*, four to a word (material_map_sampler); the rest
 // are in the word of the map bindings past them.
 map_samplers:vec4<u32>,
}
const MATERIAL_UNLIT:u32=1u;
const MATERIAL_DOUBLE_SIDED:u32=2u;
// Its alpha mode: masked or blended; neither is opaque. A blended one may
// receive the frame's screen-space reflections (AlphaMode::Blend).
const MATERIAL_ALPHA_MASK:u32=32u;
const MATERIAL_ALPHA_BLEND:u32=64u;
const MATERIAL_RECEIVES_SCREEN_SPACE_REFLECTIONS:u32=128u;
// It draws its normal map as two scrolling layers (normal_layers).
const MATERIAL_NORMAL_LAYERS:u32=256u;
// Global illumination gathers the light it gives off itself, its emission
// and an unlit material's whole colour (SurfaceMaterial::emits_into_gi).
const MATERIAL_EMITS_INTO_GI:u32=512u;
// A blended material whose alpha fades its diffuse and emitted light alone,
// its specular keeping full strength (AlphaMode::Blend's keeps_specular):
// Filament's transparent blending, where without it alpha fades all of its
// light, Filament's fade (geometry.wgsl, blended_color).
const MATERIAL_KEEPS_SPECULAR:u32=1024u;
// A transmissive material (SurfaceMaterial::transmission above 0), drawn
// with the blended surfaces whatever its alpha mode, which rays pass through.
const MATERIAL_TRANSMISSIVE:u32=2048u;
const MATERIAL_TOON:u32=4096u;
// Its maps in effect (shading::bind::group2::MaterialMap::bit): those it
// was added with whose binding the device binds, a bump map only without a
// normal map, and an occlusion map either in the red channel of its
// metallic-roughness map (ORM packing, MATERIAL_MAP_PACKED_OCCLUSION) or
// in its own binding (MATERIAL_MAP_OCCLUSION). A map whose white texel is
// not its neutral (the normal, bump and clearcoat normal maps, the
// anisotropy direction) is read only with its bit, on the raster and ray
// paths alike; every other map's white texel leaves its factor alone, and
// the occlusion and specular maps are sampled only with their bits, so a
// material without them takes no sample for them.
const MATERIAL_MAP_BASE:u32=1u;
const MATERIAL_MAP_METALLIC_ROUGHNESS:u32=2u;
const MATERIAL_MAP_PACKED_OCCLUSION:u32=4u;
const MATERIAL_MAP_EMISSION:u32=8u;
const MATERIAL_MAP_NORMAL:u32=16u;
const MATERIAL_MAP_BUMP:u32=32u;
const MATERIAL_MAP_ANISOTROPY:u32=64u;
const MATERIAL_MAP_CLEARCOAT:u32=128u;
const MATERIAL_MAP_COAT_ROUGHNESS:u32=256u;
const MATERIAL_MAP_COAT_NORMAL:u32=512u;
const MATERIAL_MAP_IRIDESCENCE:u32=1024u;
const MATERIAL_MAP_IRIDESCENCE_THICKNESS:u32=2048u;
const MATERIAL_MAP_TRANSMISSION:u32=4096u;
const MATERIAL_MAP_THICKNESS:u32=8192u;
const MATERIAL_MAP_SHEEN_COLOR:u32=16384u;
const MATERIAL_MAP_SHEEN_ROUGHNESS:u32=32768u;
const MATERIAL_MAP_DIFFUSE_TRANSMISSION:u32=65536u;
const MATERIAL_MAP_DIFFUSE_TRANSMISSION_COLOR:u32=131072u;
const MATERIAL_MAP_OCCLUSION:u32=262144u;
const MATERIAL_MAP_SPECULAR:u32=524288u;
const MATERIAL_MAP_SPECULAR_COLOR:u32=1048576u;
// Each map binding's slot: its index in shading::bind::group2::MAP_BINDINGS,
// which names its byte of map_samplers, its bits of map_uv_bits and its bit
// of material_shader_sampled_maps (material_sampling.wgsl). The
// relief binding holds the normal map, else the bump map; the
// metallic-roughness binding its packed occlusion too.
const MATERIAL_SLOT_BASE:u32=0u;
const MATERIAL_SLOT_METALLIC_ROUGHNESS:u32=1u;
const MATERIAL_SLOT_EMISSION:u32=2u;
const MATERIAL_SLOT_RELIEF:u32=3u;
const MATERIAL_SLOT_ANISOTROPY:u32=4u;
const MATERIAL_SLOT_CLEARCOAT:u32=5u;
const MATERIAL_SLOT_COAT_ROUGHNESS:u32=6u;
const MATERIAL_SLOT_COAT_NORMAL:u32=7u;
const MATERIAL_SLOT_IRIDESCENCE:u32=8u;
const MATERIAL_SLOT_IRIDESCENCE_THICKNESS:u32=9u;
const MATERIAL_SLOT_TRANSMISSION:u32=10u;
const MATERIAL_SLOT_THICKNESS:u32=11u;
const MATERIAL_SLOT_SHEEN_COLOR:u32=12u;
const MATERIAL_SLOT_SHEEN_ROUGHNESS:u32=13u;
const MATERIAL_SLOT_DIFFUSE_TRANSMISSION:u32=14u;
const MATERIAL_SLOT_DIFFUSE_TRANSMISSION_COLOR:u32=15u;
const MATERIAL_SLOT_OCCLUSION:u32=16u;
const MATERIAL_SLOT_SPECULAR:u32=17u;
const MATERIAL_SLOT_SPECULAR_COLOR:u32=18u;
// How many map bindings there are.
const MATERIAL_SLOTS:u32=19u;
// Map binding `slot`'s sampler state in a record's map_samplers, one of its
// first sixteen.
fn material_map_sampler(samplers:vec4<u32>,slot:u32)->u32 {
 return (samplers[slot/4u]>>(8u*(slot%4u)))&255u;
}
// The word of the map bindings past the record's sixteen, from
// MATERIAL_FIRST_MORE_SLOT (an occlusion map of its own and the specular
// maps): for each a bit for the second UV set, one from
// MATERIAL_MORE_MAPS_TRANSFORMED_SHIFT for a transform and its sampler
// state's byte from MATERIAL_MORE_MAPS_SAMPLER_SHIFT. Rust owner:
// shading::material::more_maps. Group 2's material_bindings.more_maps and
// the ray record's SCENE_MATERIAL_MORE_MAPS hold it. Only those maps'
// samples read it.
const MATERIAL_FIRST_MORE_SLOT:u32=16u;
const MATERIAL_MORE_MAPS_TRANSFORMED_SHIFT:u32=3u;
const MATERIAL_MORE_MAPS_SAMPLER_SHIFT:u32=8u;
fn material_more_map_on_uv1(word:u32,slot:u32)->bool {
 return ((word>>(slot-MATERIAL_FIRST_MORE_SLOT))&1u)!=0u;
}
fn material_more_map_transformed(word:u32,slot:u32)->bool {
 return ((word>>(slot-MATERIAL_FIRST_MORE_SLOT+MATERIAL_MORE_MAPS_TRANSFORMED_SHIFT))&1u)!=0u;
}
fn material_more_map_sampler(word:u32,slot:u32)->u32 {
 return (word>>(MATERIAL_MORE_MAPS_SAMPLER_SHIFT+8u*(slot-MATERIAL_FIRST_MORE_SLOT)))&255u;
}
// The share of ambient light that reaches a texel of material `m` whose
// occlusion map reads `texel`: with MATERIAL_MAP_PACKED_OCCLUSION or
// MATERIAL_MAP_OCCLUSION its red channel at occlusion_strength, as glTF 2.0
// (3.9.3) defines it, 1 + strength * (texel - 1); else all of it. The
// caller passes the metallic-roughness map's texel where the occlusion is
// packed there, as it does where the material has no occlusion map of its
// own, and the occlusion map's own texel where it has one, so packed and
// absent occlusion take one test and no sample.
fn material_occlusion(m:Material,texel:vec4<f32>)->f32 {
 if (m.maps&(MATERIAL_MAP_PACKED_OCCLUSION|MATERIAL_MAP_OCCLUSION))==0u {
  return 1.;
 }
 return mix(1.,texel.r,m.occlusion_strength);
}
// Material `m`'s transmission and its volume's thickness at texels
// `transmission` and `thickness` of its transmission and thickness maps:
// KHR_materials_transmission's factor times the first's red channel, and
// KHR_materials_volume's times the second's green, as three.js r185 reads
// them (src/nodes/accessors/MaterialNode.js, TRANSMISSION and THICKNESS;
// commit 2431a09f, MIT, stages/post/smaa/LICENSE-three.txt). White, which an
// absent map reads, is each one's neutral.
fn material_transmission(m:Material,transmission:vec4<f32>)->f32 {
 return m.transmission*transmission.r;
}
fn material_thickness(m:Material,thickness:vec4<f32>)->f32 {
 return m.thickness*thickness.g;
}
// Material `m`'s specular strength at a texel whose specular map reads
// `texel` (white without one): its factor times the alpha channel, as
// KHR_materials_specular defines specularTexture and three.js r187 reads it
// (MaterialNode.SPECULAR_INTENSITY). The dielectric's F90, and the scale of
// its F0 (material_dielectric_f0).
fn material_specular(m:Material,texel:vec4<f32>)->f32 {
 return m.specular*texel.a;
}
// Material `m`'s dielectric reflectance at normal incidence at a texel
// whose specular colour map reads `color` (white without one; its RGB
// decoded from sRGB) and whose specular strength is `specular`
// (material_specular): the IOR's F0 times the colour factor and the map's
// RGB, at most 1, times the strength, as KHR_materials_specular defines it
// (min(f0_ior * specularColor, 1) * specular) and three.js r187 takes it
// (MeshPhysicalNodeMaterial.setupSpecular). Metallic mixes it toward the
// base, so a metal takes none of it (surface_f0).
fn material_dielectric_f0(m:Material,color:vec4<f32>,specular:f32)->vec3<f32> {
 return min(m.specular_f0*color.rgb,vec3(1.))*specular;
}
// The reflectance at normal incidence of a dielectric of index of
// refraction `ior` seen from air, ((ior − 1) / (ior + 1))², 1 for the
// record's 0, an infinite one: shading::material::ior_f0's twin.
fn material_ior_f0(ior:f32)->f32 {
 if ior==0. {
  return 1.;
 }
 let r=1.-2./(ior+1.);
 return r*r;
}
// Material `m`'s dielectric reflectance at normal incidence
// (material_dielectric_f0) at a texel whose specular colour map reads
// `color`, at the IOR `ior` and specular strength `specular` its shader
// gives a fragment (shader_contract.wgsl's MaterialSurface): the record's at
// its own IOR, else its specular colour's tint of its IOR's F0 at `ior`,
// untinted where its IOR reflects nothing, times the map's RGB.
fn material_surface_f0(m:Material,color:vec4<f32>,ior:f32,specular:f32)->vec3<f32> {
 if ior==m.ior {
  return material_dielectric_f0(m,color,specular);
 }
 let recorded=material_ior_f0(m.ior);
 let tint=select(vec3(1.),m.specular_f0/max(recorded,1e-6),recorded>0.);
 return min(tint*color.rgb*material_ior_f0(ior),vec3(1.))*specular;
}
// The unscaled, unnormalised signed tangent-space normal decoded from a
// normal map's `texel` ([0, 1] -> [-1, 1]). Kept unnormalised so Toksvig
// variance (pbr_toksvig_variance) can measure mipmap length shortening
// before normal_scale is applied.
fn material_raw_normal(texel:vec4<f32>)->vec3<f32> {
 return texel.xyz*2.-vec3(1.);
}
// The tangent-space normal of material `m`'s normal map texel `texel`: its X
// and Y scaled by normal_scale, as glTF's normalTexture.scale scales them.
fn material_mapped_normal(m:Material,texel:vec4<f32>)->vec3<f32> {
 let mapped=material_raw_normal(texel);
 return vec3(mapped.xy*m.normal_scale,mapped.z);
}
// Material `m`'s clearcoat at a texel whose clearcoat map reads `texel`
// (white without one): its factor times the red channel, as
// KHR_materials_clearcoat defines clearcoatTexture and the Khronos glTF
// Sample Renderer 0686eb2 reads it (source/Renderer/shaders/
// material_info.glsl 379–382).
fn material_coat(m:Material,texel:vec4<f32>)->f32 {
 return m.coat*texel.r;
}
// Material `m`'s clearcoat perceptual roughness at a texel whose clearcoat
// roughness map reads `texel`: its factor times the green channel
// (clearcoatRoughnessTexture; material_info.glsl 384–387, and three.js
// 2431a09's lights_physical_fragment, which reads .y).
fn material_coat_roughness(m:Material,texel:vec4<f32>)->f32 {
 return m.coat_roughness*texel.g;
}
// The tangent-space normal of material `m`'s clearcoat normal map texel
// `texel`: its X and Y scaled by coat_normal_scale, normalised, as the
// Khronos sample renderer builds it (material_info.glsl 200–202) before its
// TBN, the base normal map's tangent frame about the geometry normal.
fn material_coat_normal(m:Material,texel:vec4<f32>)->vec3<f32> {
 let mapped=material_raw_normal(texel);
 return normalize(vec3(mapped.xy*m.coat_normal_scale,mapped.z));
}
// Material `m`'s film strength at a texel whose iridescence map reads
// `texel`: its factor times the red channel (iridescenceTexture;
// material_info.glsl 323–325).
fn material_iridescence(m:Material,texel:vec4<f32>)->f32 {
 return m.iridescence*texel.r;
}
// Material `m`'s film thickness in nanometres at a texel whose iridescence
// thickness map reads `texel`: the green channel mixed from the thinnest to
// the thickest, the thickest without a map, whose white texel reads 1
// (iridescenceThicknessTexture; material_info.glsl 321, 327–330).
fn material_iridescence_thickness(m:Material,texel:vec4<f32>)->f32 {
 return mix(m.iridescence_thickness.x,m.iridescence_thickness.y,texel.g);
}
// Material `m`'s sheen colour at a texel whose sheen colour map reads
// `texel` (white without one): its factor times the map's RGB, as
// KHR_materials_sheen defines sheenColorTexture and the Khronos glTF Sample
// Renderer 0686eb2 reads it (material_info.glsl 248–251).
fn material_sheen(m:Material,texel:vec4<f32>)->vec3<f32> {
 return m.sheen*texel.rgb;
}
// Material `m`'s sheen perceptual roughness at a texel whose sheen roughness
// map reads `texel`: its factor times the alpha channel
// (sheenRoughnessTexture; material_info.glsl 253–256).
fn material_sheen_roughness(m:Material,texel:vec4<f32>)->f32 {
 return m.sheen_roughness*texel.a;
}
// Material `m`'s diffuse transmission at a texel whose diffuse transmission
// map reads `texel`: its factor times the alpha channel, as
// KHR_materials_diffuse_transmission defines diffuseTransmissionTexture and
// the Sample Renderer reads it (material_info.glsl 358–360).
fn material_diffuse_transmission(m:Material,texel:vec4<f32>)->f32 {
 return m.diffuse_transmission*texel.a;
}
// Material `m`'s diffuse transmission colour at a texel whose diffuse
// transmission colour map reads `texel`: its factor times the map's RGB
// (diffuseTransmissionColorTexture; material_info.glsl 362–364).
fn material_diffuse_transmission_color(m:Material,texel:vec4<f32>)->vec3<f32> {
 return m.diffuse_transmission_color*texel.rgb;
}
// Where normal layer `layer` samples its material's normal map at material
// UV `uv` at the frame's animation phase `phase` (Frame.animation_phase):
// the map at the layer's scale, moved back by the whole repeats it travels
// each period times the phase, so its pattern moves along its velocity.
// Wicked Engine 4323a33 offsets its water's two normal map samples by the
// material's texture animation (shaders/objectHF.hlsli, SHADERTYPE_WATER),
// and Bevy 9d12036's water example each octave's UV by its velocity times
// the time (assets/shaders/water_material.wesl); MIT, see LICENSE-wicked.txt
// and LICENSE-bevy.txt.
fn material_normal_layer_uv(layer:NormalLayer,uv:vec2<f32>,phase:f32)->vec2<f32> {
 return uv*layer.scale-fract(layer.cycles*phase);
}
// The tangent-space normal of material `m`'s two normal layers, from their
// map texels `first` and `second`: the height fields they draw added, so
// their slopes add, each scaled by its layer's strength and normal_scale.
// Barré-Brisebois and Hill's partial derivative blend ("Blending in Detail",
// 2012), unnormalised: Wicked Engine's water adds its two samples' X and Y
// over a unit Z, which agrees for shallow slopes.
fn material_layered_normal(m:Material,first:vec4<f32>,second:vec4<f32>)->vec3<f32> {
 let a=material_raw_normal(first);
 let b=material_raw_normal(second);
 let a_slope=a.xy*m.normal_scale*m.normal_layers[0].strength;
 let b_slope=b.xy*m.normal_scale*m.normal_layers[1].strength;
 return vec3(a_slope*b.z+b_slope*a.z,a.z*b.z);
}
// Whether material `m` cuts out a texel of base alpha `alpha`: a masked
// material below its cutoff. Bevy 9d12036's alpha_discard
// (crates/bevy_pbr/src/render/pbr_functions.wesl), MIT OR Apache-2.0
// (src/LICENSE-bevy.txt); its shadow casters and prepass cut out the same
// texels (prepass_alpha_discard in pbr_prepass_functions.wesl).
fn material_cut_out(m:Material,alpha:f32)->bool {
 return (m.flags&MATERIAL_ALPHA_MASK)!=0u && alpha<m.alpha_cutoff;
}
// Whether a mesh whose material's flags are `flags` is drawn blended, its
// alpha its coverage, on an instance whose material override fades it or
// not (`faded`, object_override_blends): a blended material's on every
// instance, and an opaque one's on a faded instance. A masked material
// stays masked there, its cut-out taking the override's alpha. Rays pass
// through what this names. Which pass draws a mesh is
// scene::instances::Instance::draws_blended's, which sends a transmissive
// material's to the blended pass too, whatever its alpha mode.
fn material_blends(flags:u32,faded:bool)->bool {
 return (flags&MATERIAL_ALPHA_BLEND)!=0u || (faded && (flags&MATERIAL_ALPHA_MASK)==0u);
}
