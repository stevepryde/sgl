// Denoises world-space reflection rays: Wicked Engine's (revision
// 2ff1d9e7b36091d6edf9f823af77e6bc9af20e3b, MIT, see LICENSE-wicked.txt)
// shaders/ssr_resolveCS.hlsl (BRDF-weighted spatial ray reuse),
// ssr_temporalCS.hlsl (its colour accumulation in temporal_reprojection.wgsl,
// its variance here) and ssr_upsampleCS.hlsl (bilateral upsample), with D_GGX
// and V_SmithGGXCorrelated from brdf.hlsli, as Wicked's RT reflections run
// them. Modified: translated to WGSL; alpha carries the share of rays that hit
// (premultiplied radiance), weighted like colour, by the resolve's tone map
// too, where Wicked's weighs colour alone (D-119); a pixel that traced nothing
// contributes no weight; loads outside the grid are skipped or clamped where
// HLSL would read zero; the resolve's first tap is the texel's own ray and
// its others are scattered about the texel's centre, over a footprint that
// narrows to nothing as roughness falls to 0, where Wicked scatters all four
// about the texel's corner over at least two texels (D-119, at
// world_resolve); a neighbour off the grid is skipped rather than read as
// the edge pixel; the temporal pass keeps its own reduced-grid depth
// history, and takes a traced surface under a blended receiver, where the
// classification traced no ray and the motion is the receiver's, as
// Wicked's temporal pass takes one that needs no reflection, storing no
// depth there (0, the sky's), against which the surface fails the
// disocclusion test once uncovered (#774); the upsample's blur skips a
// neighbour under a blended receiver as Wicked's skips one that needs no
// reflection, since it holds no rays and would fade the opaque pixels
// beside the receiver toward their fallback (#806); the upsample reads the
// reduced grid, at the pixel and at each blur tap, by the hardware's
// bilinear filter as Wicked's does only where all four texels the read
// takes hold rays, as the temporal pass records them (its variance
// target's second channel); where some do not, it weights the four by the
// filter's weights where they hold rays and 0 where they do not and
// renormalises, as Godot Engine's half-resolution SSR resolve
// (servers/rendering/renderer_rd/shaders/effects/
// screen_space_reflection_resolve.glsl, revision
// ed1daf0bf001b61586d9930840f2f1394092c079, 4.7.2-stable, MIT, see
// LICENSE-godot.txt) weights its four by its bilateral weights, the empty
// colour where none does, so a texel that holds no rays (an opaque surface
// the screen-space method does not trace, or one under a receiver) no
// longer takes up to 75% of a traced pixel's reflection beside it to its
// fallback (#811); the variance read beside it takes the same weights,
// since a texel without rays stores 0 there, which would stop the blur
// beside the edge; Wicked's upsample is unchanged at its current master
// (55fca37716f1079a27df4859147f71b8f215d453) and Godot's resolve at
// 203bf0a23fd7d90a860917e66de08e20d2596244, while Bevy (9d12036) and
// Filament (ef1a133) trace their SSR at full resolution and FidelityFX
// SSSR (c6efa6b) denoises at full resolution, so none has such a read;
// each workgroup reads its texels' records once into a flag and takes
// Wicked's reads unchanged where they all hold rays (and, since #815, none
// is at an edge), and a read whose four do, at weight 1, is the hardware's
// anywhere, so pixels away from a texel without rays are Wicked's to the
// bit; with no such texel in view that costs about
// 0.05 ms of the denoise passes' 2.15 ms at 1920x1080 on an Apple M5,
// where testing the G-buffer at every read doubled them; the resolve reads
// radiance above binary16's range (+infinity) as its largest finite value,
// as FSR's PrepareRgb clamps its input, so its tone map makes no inf / inf,
// and keeps its inverse within that range (#464). At a silhouette or a
// crease the reduced texels on either side are different surfaces, judged
// at their selected pixels, and Wicked's passes mix them: its resolve
// reuses any neighbour of depth above 0, and its upsample reads the four
// texels by the filter alone, so the farther surface's pixels took up to
// 0.72 of the nearer one's reflection (#815). The resolve now weighs a
// reused ray by Godot's depth term too (world_same_depth), with no load
// more, the BRDF weight it already takes standing for the normal at a
// crease; FidelityFX SSSR's denoiser weighs its prefilter's neighbours by
// normal and linear depth (ffx_denoiser_reflections_prefilter.h, sigmas 512
// and 4 at c6efa6b) but compares full-resolution pixels, and the texels'
// weight keeps one owner, Godot's. The upsample reads a window by Godot's
// half-resolution resolve weights (world_same_surface against the reading
// pixel's surface, renormalised) where the temporal pass records an edge
// or a texel without rays in it, and Wicked's hardware read elsewhere.
// Godot weighs every read: done at all of the upsample's (the pixel and
// its blur taps), that took the denoise passes from 1.9-2.0 to 3.5-3.7 ms
// at 1920x1080 on an Apple M5, since on a slope its weight is never 1. The
// gate is SGL3D's own: the temporal pass, which has each texel's judged
// surface, marks a texel at an edge where world_surface_edge finds a
// neighbour below one half, Godot's depth term taken on the texel's
// departure from the line through its neighbours (SVGF's slope
// compensation), so a plane at any slope takes the hardware's reads and a
// silhouette or a crease does not; one half is where a neighbour counts for
// less on this surface than off it (world_texel_edge). That costs about 7%
// of the denoise passes on a frame without silhouettes.
@group(0) @binding(8) var linear_sampler:sampler;

// Walter et al. 2007; Heitz 2014 (Wicked brdf.hlsli, mediump-saturated).
fn world_d_ggx(roughness:f32,nh:f32)->f32 {
 let one=1.-nh*nh;
 let a=nh*roughness;
 let k=roughness/(one+a*a);
 return min(k*k*(1./WORLD_PI),WORLD_HALF_MAX);
}
fn world_v_smith(roughness:f32,nv:f32,nl:f32)->f32 {
 let a2=roughness*roughness;
 let lambda_v=nl*sqrt((nv-a2*nv)*nv+a2);
 let lambda_l=nv*sqrt((nl-a2*nl)*nl+a2);
 return min(.5/(lambda_v+lambda_l),WORLD_HALF_MAX);
}
fn world_in_grid(p:vec2<i32>,size:vec4<f32>)->bool {
 return all(p>=vec2(0)) && all(p<vec2<i32>(size.xy));
}

// Resolve.
// The denoiser's tile list (world_reflections_classify.wgsl,
// world_prepare_tiles), over which each pass dispatches in rows of
// WORLD_GROUP_ROW workgroups, `per` workgroups a tile: the entry workgroup
// `group` takes, which past the list's end is WORLD_TILE_NONE.
@group(0) @binding(60) var<storage,read> denoise_tiles:array<WorldTile>;
fn world_denoise_entry(group:vec2<u32>,per:u32)->u32 {
 return denoise_tiles[(group.y*WORLD_GROUP_ROW+group.x)/per].entry;
}
// Read classification's choice even for neighbours across tile boundaries.
fn world_receiver_pixel(p:vec2<i32>)->vec2<i32> {
 let block=vec2<u32>(p);
 let tile=world_tile_index(block/WORLD_TILE);
 let local=block%WORLD_TILE;
 let lane=local.y*WORLD_TILE+local.x;
 let word=denoise_tiles[tile].offsets[lane/WORLD_BLOCKS_PER_WORD];
 let offset=(word>>world_offset_shift(lane))%WORLD_BLOCK_PIXELS;
 return vec2<i32>(block*WORLD_DOWNSCALE+world_block_offset(offset));
}
@group(0) @binding(10) var ray_indirect:texture_2d<f32>;
@group(0) @binding(11) var ray_direction_pdf:texture_2d<f32>;
@group(0) @binding(12) var ray_length:texture_2d<f32>;
@group(0) @binding(20) var resolve_output:texture_storage_2d<rgba16float,write>;
@group(0) @binding(21) var resolve_variance_output:texture_storage_2d<r32float,write>;
@group(0) @binding(22) var reprojection_output:texture_storage_2d<r32float,write>;
// The side, in tracing texels, of the square the resolve scatters its reused
// rays over, at perceptual roughness 0 and from 0.2. Wicked's is 2 to 8
// (ssr_resolveCS.hlsl 16, "good to have a min size as downsample scale"),
// which reads a mirror's neighbours' rays into it; from 0, as DiligentFX's
// spatial reconstruction takes its radius (lerp(0.0, SpatialReconstructionRadius,
// saturate(5 * Roughness)), SSR_ComputeSpatialReconstruction.fx 137-138 at
// f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b, Apache-2.0), a footprint under
// one texel (roughness under 0.025) holds the texel's own ray alone (D-119).
const RESOLVE_SPATIAL_SIZE_MIN_MAX:vec2<f32>=vec2(0.,8.);
const RESOLVE_SPATIAL_RECONSTRUCTION_COUNT:u32=4u;
// The weight a ray of unit direction `l`, drawn with density `pdf`, takes
// in the resolve of a receiver of view `v`, normal `n`, perceptual
// `roughness` and clamped n.v `nv`: the receiver's BRDF for it times n.l,
// over that density (Wicked's GetWeight). A ray straight back along the
// view has no half vector to take the BRDF at, and no weight.
fn world_ray_weight(l:vec3<f32>,pdf:f32,v:vec3<f32>,n:vec3<f32>,roughness:f32,nv:f32)->f32 {
 let sum=l+v;
 if dot(sum,sum)<=0. {
  return 0.;
 }
 let h=normalize(sum);
 let nh=clamp(dot(n,h),0.,1.);
 let nl=clamp(dot(n,l),0.,1.);
 let alpha=clamp(roughness,WORLD_MIN_ROUGHNESS,1.)*clamp(roughness,WORLD_MIN_ROUGHNESS,1.);
 let brdf=world_v_smith(alpha,nv,nl)*world_d_ggx(alpha,nh)*nl;
 return brdf/max(pdf,.00001);
}
fn world_resolve_weight(neighbor:vec2<i32>,v:vec3<f32>,n:vec3<f32>,roughness:f32,nv:f32)->f32 {
 let direction_pdf=textureLoad(ray_direction_pdf,neighbor,0);
 if direction_pdf.w<=0. {
  return 0.;
 }
 return world_ray_weight(normalize(direction_pdf.xyz),direction_pdf.w,v,n,roughness,nv);
}
// Hammersley with a random shift (Wicked ssr_resolveCS.hlsl).
fn world_hammersley(index:u32,count:u32,random:vec2<u32>)->vec2<f32> {
 var bits=index;
 bits=(bits<<16u)|(bits>>16u);
 bits=((bits&0x55555555u)<<1u)|((bits&0xAAAAAAAAu)>>1u);
 bits=((bits&0x33333333u)<<2u)|((bits&0xCCCCCCCCu)>>2u);
 bits=((bits&0x0F0F0F0Fu)<<4u)|((bits&0xF0F0F0F0u)>>4u);
 bits=((bits&0x00FF00FFu)<<8u)|((bits&0xFF00FF00u)>>8u);
 let radical=f32(bits^random.y)*2.3283064365386963e-10;
 return vec2(fract(f32(index)/f32(count)+f32(random.x&0xffffu)/65536.),radical);
}
// A workgroup a listed tile; a retiring tile's texels cleared.
@compute @workgroup_size(WORLD_TILE,WORLD_TILE) fn world_resolve(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) local:vec3<u32>) {
 let entry=world_denoise_entry(group.xy,1u);
 let id=world_unpack_tile(entry)*WORLD_TILE+local.xy;
 if entry==WORLD_TILE_NONE || !world_in_grid(vec2<i32>(id),world.reduced) {
  return;
 }
 let p=vec2<i32>(id);
 if (entry&WORLD_TILE_RETIRES)!=0u {
  textureStore(resolve_output,p,vec4(0.));
  textureStore(resolve_variance_output,p,vec4(0.));
  textureStore(reprojection_output,p,vec4(0.));
  return;
 }
 let receiver=world_receiver(world_receiver_pixel(p));
 if !receiver.traced {
  textureStore(resolve_output,p,textureLoad(ray_indirect,p,0));
  textureStore(resolve_variance_output,p,vec4(0.));
  textureStore(reprojection_output,p,vec4(0.));
  return;
 }
 // Reconstruct at the reduced texel centre, where temporal_accumulate
 // reprojects the virtual point, independent of the ray's sampling jitter.
 let uv=(vec2<f32>(id)+.5)*world.reduced.zw;
 let position=world_position(uv,receiver.depth);
 let v=normalize(world.eye.xyz-position);
 let n=receiver.normal;
 let nv=clamp(dot(n,v),0.,1.);
 // Roughness 0.2 is the destination.
 let spatial=mix(RESOLVE_SPATIAL_SIZE_MIN_MAX.x,RESOLVE_SPATIAL_SIZE_MIN_MAX.y,clamp(receiver.roughness*5.,0.,1.));
 var result=vec4(0.);
 var weight_sum=0.;
 var mean=0.;
 var s=0.;
 var closest_length=0.;
 let random=world_random_bits(id,world.resolve_sequence);
 for(var i=0u;i<RESOLVE_SPATIAL_RECONSTRUCTION_COUNT;i++) {
  // The first tap is the texel's own ray, the one drawn for this receiver;
  // the others scatter about the texel's centre, so a footprint under one
  // texel reads no other and a wider one reaches as far each way. Wicked
  // scatters all four about the texel's corner (ssr_resolveCS.hlsl
  // 126-128), half a texel up and left of it (D-119).
  var offset=vec2(0.);
  if i>0u {
   offset=(world_hammersley(i,RESOLVE_SPATIAL_RECONSTRUCTION_COUNT,random)-vec2(.5))*spatial;
  }
  let neighbor=vec2<i32>(floor(vec2<f32>(p)+.5+offset));
  if !world_in_grid(neighbor,world.reduced) {
   continue;
  }
  let neighbor_depth=textureLoad(world_depth,world_receiver_pixel(neighbor),0);
  if neighbor_depth<=0. {
   continue;
  }
  let weight=world_resolve_weight(neighbor,v,n,receiver.roughness,nv)*world_same_depth(neighbor_depth,receiver.depth);
  // Tone mapped whole: the share of rays that hit takes the weight its
  // premultiplied radiance takes, where Wicked's takes colour alone
  // (ssr_resolveCS.hlsl 136 and 152), so the round trip is an average of
  // whole samples weighted by 1 / (1 + luminance) and a bright hit counts
  // for as little of the coverage as of the radiance (D-119).
  var color=min(textureLoad(ray_indirect,neighbor,0),vec4(WORLD_HALF_MAX));
  color/=1.+luminance(color.rgb);
  result+=color*weight;
  weight_sum+=weight;
  // Weighted incremental variance.
  if weight_sum>0. {
   let sample_luminance=luminance(color.rgb);
   let old=mean;
   mean+=weight/weight_sum*(sample_luminance-old);
   s+=weight*(sample_luminance-old)*(sample_luminance-mean);
  }
  if weight>.001 {
   closest_length=max(closest_length,textureLoad(ray_length,neighbor,0).x);
  }
 }
 var variance=0.;
 if weight_sum>0. {
  result/=weight_sum;
  result/=1.-luminance(result.rgb);
  variance=s/weight_sum;
 }
 // Post-projection depth of the reflected point, for hit reprojection.
 let reprojection=reflection_virtual_depth(receiver.depth,distance(world.eye.xyz,position),closest_length);
 textureStore(resolve_output,p,clamp(result,vec4(.00001),vec4(WORLD_HALF_MAX)));
 textureStore(resolve_variance_output,p,vec4(variance));
 textureStore(reprojection_output,p,vec4(reprojection));
}

// Temporal.
@group(0) @binding(30) var temporal_current:texture_2d<f32>;
@group(0) @binding(31) var temporal_history:texture_2d<f32>;
@group(0) @binding(32) var temporal_variance_current:texture_2d<f32>;
@group(0) @binding(33) var temporal_variance_history:texture_2d<f32>;
@group(0) @binding(34) var temporal_reprojection:texture_2d<f32>;
@group(0) @binding(35) var world_motion:texture_2d<f32>;
@group(0) @binding(36) var temporal_depth_history:texture_2d<f32>;
@group(0) @binding(40) var temporal_output:texture_storage_2d<rgba16float,write>;
// x variance, y zero without rays, otherwise 1 + roughness (negative at
// an edge), zw octahedral world normal. Keep the previous lobe in the
// existing history pair, with the sign carrying the upsample's edge bit.
@group(0) @binding(41) var temporal_variance_output:texture_storage_2d<rgba16float,write>;
@group(0) @binding(42) var temporal_depth_output:texture_storage_2d<r32float,write>;
const VARIANCE_TEMPORAL_RESPONSE:f32=.9;
// The temporal pass's tile: its workgroup's texels and the texel beyond
// each side of them (not the corners, which no texel's neighbours reach), in
// a square of TEMPORAL_TILE, at their selected pixels: xyz
// the normal, w the roughness; and their depths.
const TEMPORAL_TILE:u32=10u;
var<workgroup> temporal_normals:array<vec4<f32>,100>;
var<workgroup> temporal_depths:array<f32,100>;
var<workgroup> temporal_pixels:array<vec2<i32>,100>;
fn world_tile_store(at:vec2<u32>,pixel:vec2<i32>,receiver:WorldReceiver) {
 let index=at.y*TEMPORAL_TILE+at.x;
 temporal_normals[index]=vec4(receiver.normal,receiver.roughness);
 temporal_depths[index]=receiver.depth;
 temporal_pixels[index]=pixel;
}
fn world_tile(at:vec2<u32>)->WorldSurface {
 let index=at.y*TEMPORAL_TILE+at.x;
 let normal=temporal_normals[index];
 return WorldSurface(temporal_depths[index],normal.xyz,normal.w);
}
// The place in the tile of the texel beyond the workgroup that thread
// `index` loads, for the first 32 threads: 8 above, 8 below, 8 left and 8
// right.
fn world_tile_border(index:u32)->vec2<u32> {
 let along=index%8u+1u;
 switch index/8u {
  case 0u: {
   return vec2(along,0u);
  }
  case 1u: {
   return vec2(along,TEMPORAL_TILE-1u);
  }
  case 2u: {
   return vec2(0u,along);
  }
  default: {
   return vec2(TEMPORAL_TILE-1u,along);
  }
 }
}
// Move one pixel along a row or column only on continuous depth. Check a
// third collinear pixel beyond the pair to avoid stepping onto an occluder.
// At a viewport boundary use the other extension, or keep the selected
// depth when neither exists. Device depth is affine over a perspective plane.
fn world_aligned_depth(pixel:vec2<i32>,depth:f32,anchor:vec2<i32>)->f32 {
 if all(pixel==anchor) {
  return depth;
 }
 let delta=pixel-anchor;
 let ahead=world_in_grid(pixel+delta,world.full);
 let extension=select(anchor-delta,pixel+delta,ahead);
 if !world_in_grid(extension,world.full) {
  return depth;
 }
 let reference=textureLoad(world_depth,anchor,0);
 let extra=textureLoad(world_depth,extension,0);
 let departure=extra+select(depth,reference,ahead)-2.*select(reference,depth,ahead);
 return select(depth,reference,reference>0. && extra>0. && world_depth_exponent(departure)<=WORLD_LN_2);
}
// Where the neighbour's selected pixel lies on a different row (column),
// align its depth to the centre's row (column) before interpolating along
// the axis. Otherwise even the exact axial distances miss a transverse tilt.
fn world_axis_edge(p:vec2<i32>,at:vec2<u32>,texel:WorldSurface,axis:vec2<i32>)->bool {
 let before=world_in_grid(p-axis,world.reduced);
 let after=world_in_grid(p+axis,world.reduced);
 let left=vec2<u32>(vec2<i32>(at)-axis);
 let right=vec2<u32>(vec2<i32>(at)+axis);
 let a=world_tile(left);
 let b=world_tile(right);
 var departure=0.;
 if before && after {
  let center=temporal_pixels[at.y*TEMPORAL_TILE+at.x];
  let prev=temporal_pixels[left.y*TEMPORAL_TILE+left.x];
  let next=temporal_pixels[right.y*TEMPORAL_TILE+right.x];
  let l=dot(center-prev,axis);
  let r=dot(next-center,axis);
  let za=world_aligned_depth(prev,a.depth,center-l*axis);
  let zb=world_aligned_depth(next,b.depth,center+r*axis);
  // Twice the residual preserves the original equal-spacing edge scale.
  departure=2.*(mix(za,zb,f32(l)/f32(l+r))-texel.depth);
 }
 return (before && world_surface_edge(departure,texel,a)) || (after && world_surface_edge(departure,texel,b));
}
// Whether texel `p`, at `at` in the tile, is at an edge with any of its
// four neighbours. The edge is where world_same_surface, its depth term on
// the departure from the line, falls below one half: where a neighbour
// counts for less on this surface than off it. Above one half Godot's read
// would still take that neighbour at more than half its weight, so a
// window the upsample leaves to the hardware's read differs from Godot's by
// no more than that allows. A surface curved enough to depart by more
// counts as an edge too, which is only slower.
fn world_texel_edge(p:vec2<i32>,at:vec2<u32>)->bool {
 let texel=world_tile(at);
 return world_axis_edge(p,at,texel,vec2(1,0)) || world_axis_edge(p,at,texel,vec2(0,1));
}
// FidelityFX reflections (c6efa6b, ffx_denoiser_reflections_reproject.h,
// PickReprojection) compares previous normals and roughness. Apply our
// spatial lobe criterion to every contributing colour tap after the depth
// search, so neither a fallback nor a filtered read can cross a crease.
fn world_history_matches(uv:vec2<f32>,surface:WorldSurface)->bool {
 let pos=uv*world.reduced.xy-.5;
 let base=vec2<i32>(floor(pos));
 let f=fract(pos);
 for(var i=0u;i<WORLD_BLOCK_PIXELS;i++) {
  let offset=world_block_offset(i);
  if any((offset!=vec2(0u)) & (f==vec2(0.))) {
   continue;
  }
  let q=world_texel_clamped(base+vec2<i32>(offset));
  let tap=textureLoad(temporal_variance_history,q,0);
  let previous=WorldSurface(0.,octahedral_decode(tap.zw),abs(tap.y)-1.);
  if tap.y==0. || world_surface_edge(0.,surface,previous) {
   return false;
  }
 }
 return true;
}
// A workgroup a listed tile; a retiring tile's texels cleared, its depth
// the sky's, which disocclusion rejects.
@compute @workgroup_size(WORLD_TILE,WORLD_TILE)
fn world_temporal(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) local:vec3<u32>) {
 let entry=world_denoise_entry(group.xy,1u);
 if entry==WORLD_TILE_NONE {
  return;
 }
 let origin=world_unpack_tile(entry)*WORLD_TILE;
 let p=vec2<i32>(origin+local.xy);
 if (entry&WORLD_TILE_RETIRES)!=0u {
  if world_in_grid(p,world.reduced) {
   textureStore(temporal_output,p,vec4(0.));
   textureStore(temporal_variance_output,p,vec4(0.));
   textureStore(temporal_depth_output,p,vec4(0.));
  }
  return;
 }
 let last=vec2<i32>(world.reduced.xy)-vec2(1);
 let pixel=world_receiver_pixel(min(p,last));
 let receiver=world_receiver(pixel);
 world_tile_store(local.xy+vec2(1u),pixel,receiver);
 let thread=local.y*8u+local.x;
 if thread<32u {
  let at=world_tile_border(thread);
  let t=vec2<i32>(origin+at)-vec2(1);
  let border=world_receiver_pixel(clamp(t,vec2(0),last));
  world_tile_store(at,border,world_receiver(border));
 }
 workgroupBarrier();
 if !world_in_grid(p,world.reduced) {
  return;
 }
 let covered=receiver.traced && world_under_receiver(pixel,receiver.depth);
 // R-21 samples a regular depth grid. Keep the ray and its motion at
 // the chosen pixel but evaluate the plane at the same point every frame.
 // Align the two axes separately: even a corner block has an extension
 // on each axis where the diagonal can run off both sides of the screen.
 let first=p*i32(WORLD_DOWNSCALE);
 let zx=world_aligned_depth(pixel,receiver.depth,vec2(first.x,pixel.y));
 let zy=world_aligned_depth(pixel,receiver.depth,vec2(pixel.x,first.y));
 let aligned=zx+(zy-receiver.depth);
 let depth=select(receiver.depth,aligned,aligned>0.);
 textureStore(temporal_depth_output,p,vec4(select(depth,0.,covered)));
 let current=textureLoad(temporal_current,p,0);
 let holds_rays=receiver.traced && !covered;
 var record=vec3(0.);
 if holds_rays {
  let sign=select(1.,-1.,world_texel_edge(p,local.xy+vec2(1u)));
  record=vec3(sign*(1.+receiver.roughness),octahedral_encode(receiver.normal));
 }
 if world.frame==0u {
  textureStore(temporal_output,p,current);
  textureStore(temporal_variance_output,p,vec4(textureLoad(temporal_variance_current,p,0).x,record));
  return;
 }
 if !holds_rays {
  textureStore(temporal_output,p,current);
  textureStore(temporal_variance_output,p,vec4(0.,record));
  return;
 }
 let view=TemporalView(world.reprojection,world.reduced,world.previous_near,world.eye.w,world.jitter_delta);
 let motion=textureLoad(world_motion,pixel,0);
 let accumulated=temporal_accumulate(view,p,current,motion,textureLoad(temporal_reprojection,p,0).x,depth);
 if accumulated.disocclusion<=DISOCCLUSION_THRESHOLD || !temporal_saturated(accumulated.uv) ||
    !world_history_matches(accumulated.uv,world_surface(receiver)) {
  // White variance on disocclusion hides temporal artifacts.
  textureStore(temporal_output,p,current);
  textureStore(temporal_variance_output,p,vec4(1.,record));
  return;
 }
 let current_variance=textureLoad(temporal_variance_current,p,0).x;
 let previous_variance=textureSampleLevel(temporal_variance_history,linear_sampler,accumulated.uv,0.).x;
 let variance=mix(current_variance,previous_variance,VARIANCE_TEMPORAL_RESPONSE);
 textureStore(temporal_output,p,max(vec4(0.),accumulated.color));
 textureStore(temporal_variance_output,p,vec4(max(0.,variance),record));
}

// Upsample.
@group(0) @binding(50) var upsample_temporal:texture_2d<f32>;
// The temporal pass's variance target: x the variance, y the texel's
// record (0 without rays, positive with, negative with rays at an edge).
@group(0) @binding(51) var upsample_variance:texture_2d<f32>;
@group(0) @binding(52) var upsample_output:texture_storage_2d<rgba16float,write>;
const UPSAMPLE_DEPTH_THRESHOLD:f32=10000.;
const UPSAMPLE_NORMAL_THRESHOLD:f32=1.;
// Larger variance values use stronger blur; variance must exceed the exit
// threshold to accept blur.
const UPSAMPLE_VARIANCE_ESTIMATE_THRESHOLD:f32=.015;
const UPSAMPLE_VARIANCE_EXIT_THRESHOLD:f32=.005;
const UPSAMPLE_RADIUS_MAX:f32=2.;
const UPSAMPLE_BILATERAL_SIGMA:f32=.9;
// The upsample's workgroups: squares of UPSAMPLE_GROUP full-resolution
// pixels, which read the record of each reduced texel their reads take
// once, a texel a thread. Their pixels and blur taps span the group and
// UPSAMPLE_RADIUS_MAX pixels each side, 12 in all, whose bilinear reads take
// 8 texels on each axis where the reduced grid has at most half the pixels,
// so the window is the group's size. Four to a denoiser tile, whose side
// is twice the group's.
const UPSAMPLE_GROUP:u32=8u;
// Not 0 where a texel of the window holds no rays or is at an edge.
var<workgroup> upsample_edge:atomic<u32>;
// The reduced grid's texel coordinates at full-resolution `uv`, as the
// bilinear filter places its texel centres.
fn world_reduced_coord(uv:vec2<f32>)->vec2<f32> {
 return uv*world.reduced.xy-.5;
}
// The first texel of the window of the workgroup over the square `group`
// of the full grid's UPSAMPLE_GROUP-pixel squares: the first that the read
// at its first blur tap takes.
fn world_window_first(group:vec2<u32>)->vec2<i32> {
 let first=vec2<i32>(group*UPSAMPLE_GROUP)-vec2(i32(UPSAMPLE_RADIUS_MAX));
 return vec2<i32>(floor(world_reduced_coord((vec2<f32>(first)+.5)*world.full.zw)));
}
// Reduced texel `t`, clamped to the grid as the sampler clamps it.
fn world_texel_clamped(t:vec2<i32>)->vec2<i32> {
 return clamp(t,vec2(0),vec2<i32>(world.reduced.xy)-vec2(1));
}
// A reduced texel: whether it holds rays, and its surface.
struct WorldTexel {
 holds_rays:bool,
 surface:WorldSurface,
}
// Reduced texel `t`: whether it holds rays, as the temporal pass records
// it, and the selected pixel's surface, which reads in
// a flagged window load where they take the texel. Loading the window's
// texels once a workgroup instead costs every workgroup, flagged or not,
// about a tenth of the denoise passes at 1920x1080 on an Apple M5, though
// it runs in flagged windows alone.
fn world_texel(t:vec2<i32>)->WorldTexel {
 let clamped=world_texel_clamped(t);
 let holds_rays=textureLoad(upsample_variance,clamped,0).y!=0.;
 return WorldTexel(holds_rays,world_surface(world_receiver(world_receiver_pixel(clamped))));
}
// The weight reduced texel `t` takes in a read for `surface`: 0 where it
// holds no rays, else how far it is that surface (world_same_surface).
fn world_texel_weight(t:vec2<i32>,surface:WorldSurface)->f32 {
 let texel=world_texel(t);
 return select(0.,world_same_surface(texel.surface,surface),texel.holds_rays);
}
// The four reduced texels a bilinear read at full-resolution `uv` for
// `surface` takes (the first; the rest follow at +x, +y and +xy, clamped to
// the grid as the sampler clamps them), the filter's weight of each in
// that order times its own (world_texel_weight), and whether every own
// weight is 1.
struct WorldFootprint {
 texel:vec2<i32>,
 weights:vec4<f32>,
 whole:bool,
}
fn world_footprint(uv:vec2<f32>,surface:WorldSurface)->WorldFootprint {
 let coord=world_reduced_coord(uv);
 let first=floor(coord);
 let f=coord-first;
 let texel=vec2<i32>(first);
 let own=vec4(
  world_texel_weight(texel,surface),
  world_texel_weight(texel+vec2(1,0),surface),
  world_texel_weight(texel+vec2(0,1),surface),
  world_texel_weight(texel+vec2(1,1),surface),
 );
 let bilinear=vec4((1.-f.x)*(1.-f.y),f.x*(1.-f.y),(1.-f.x)*f.y,f.x*f.y);
 return WorldFootprint(texel,bilinear*own,all(own==vec4(1.)));
}
// The reduced grid `reduced` at `uv` from the texels of `footprint`: the
// hardware's bilinear read where every own weight is 1, else their
// weighted sum renormalised, as Godot's half-resolution resolve weights its
// four texels, and the empty colour where nothing is left.
fn world_upsample_read(reduced:texture_2d<f32>,uv:vec2<f32>,footprint:WorldFootprint)->vec4<f32> {
 if footprint.whole {
  return textureSampleLevel(reduced,linear_sampler,uv,0.);
 }
 let total=dot(footprint.weights,vec4(1.));
 if total<=0. {
  return vec4(0.);
 }
 let last=vec2<i32>(world.reduced.xy)-vec2(1);
 let t=footprint.texel;
 let w=footprint.weights;
 return (textureLoad(reduced,clamp(t,vec2(0),last),0)*w.x
  +textureLoad(reduced,clamp(t+vec2(1,0),vec2(0),last),0)*w.y
  +textureLoad(reduced,clamp(t+vec2(0,1),vec2(0),last),0)*w.z
  +textureLoad(reduced,clamp(t+vec2(1,1),vec2(0),last),0)*w.w)/total;
}
// Four workgroups a listed tile, a quarter each; a retiring tile's pixels
// cleared.
@compute @workgroup_size(UPSAMPLE_GROUP,UPSAMPLE_GROUP)
fn world_upsample(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) local:vec3<u32>) {
 let entry=world_denoise_entry(group.xy,4u);
 if entry==WORLD_TILE_NONE {
  return;
 }
 let quarter=(group.y*WORLD_GROUP_ROW+group.x)%4u;
 let square=world_unpack_tile(entry)*2u+vec2(quarter%2u,quarter/2u);
 let id=square*UPSAMPLE_GROUP+local.xy;
 if (entry&WORLD_TILE_RETIRES)!=0u {
  if world_in_grid(vec2<i32>(id),world.full) {
   textureStore(upsample_output,vec2<i32>(id),vec4(0.));
  }
  return;
 }
 let texel=world_texel_clamped(world_window_first(square)+vec2<i32>(local.xy));
 if textureLoad(upsample_variance,texel,0).y<=0. {
  atomicOr(&upsample_edge,1u);
 }
 workgroupBarrier();
 // Every texel of the window holds rays and none is at an edge: every read
 // is the hardware's, as Wicked's.
 let whole=atomicLoad(&upsample_edge)==0u;
 if !world_in_grid(vec2<i32>(id),world.full) {
  return;
 }
 let p=vec2<i32>(id);
 let receiver=world_receiver(p);
 if !receiver.traced {
  textureStore(upsample_output,p,vec4(0.));
  return;
 }
 let linear_depth=world_linear_depth(receiver.depth);
 let n=receiver.normal;
 let uv=(vec2<f32>(id)+.5)*world.full.zw;
 var output=vec4(0.);
 var variance=0.;
 if whole {
  output=textureSampleLevel(upsample_temporal,linear_sampler,uv,0.);
  variance=textureSampleLevel(upsample_variance,linear_sampler,uv,0.).x;
 } else {
  let footprint=world_footprint(uv,world_surface(receiver));
  output=world_upsample_read(upsample_temporal,uv,footprint);
  variance=world_upsample_read(upsample_variance,uv,footprint).x;
 }
 // Roughness 0.125 is the destination.
 let radius=mix(0.,select(0.,UPSAMPLE_RADIUS_MAX,variance>UPSAMPLE_VARIANCE_ESTIMATE_THRESHOLD),clamp(receiver.roughness*8.,0.,1.));
 let sigma=radius*UPSAMPLE_BILATERAL_SIGMA;
 // At most the largest radius, so the loop ends whatever the inputs hold.
 let effective=clamp(i32(min(sigma*2.,radius)),0,i32(UPSAMPLE_RADIUS_MAX));
 if variance>UPSAMPLE_VARIANCE_EXIT_THRESHOLD && effective>0 {
  let position=world_position(uv,receiver.depth);
  var result=vec4(0.);
  var weight_sum=0.;
  for(var d=0;d<2;d++) {
   let direction=select(vec2(0,1),vec2(1,0),d<1);
   for(var r=-effective;r<=effective;r++) {
    // The centre, read above, counts at weight 1 on each axis.
    if r==0 {
     result+=output;
     weight_sum+=1.;
     continue;
    }
    let q=p+direction*r;
    if !world_in_grid(q,world.full) {
     continue;
    }
    let sample=world_receiver(q);
    // Don't let invalid roughness samples interfere, nor a neighbour under
    // a receiver, which holds no rays.
    if !sample.traced || world_under_receiver(q,sample.depth) {
     continue;
    }
    let sample_uv=(vec2<f32>(q)+.5)*world.full.zw;
    var color=vec4(0.);
    if whole {
     color=textureSampleLevel(upsample_temporal,linear_sampler,sample_uv,0.);
    } else {
     color=world_upsample_read(upsample_temporal,sample_uv,world_footprint(sample_uv,world_surface(sample)));
    }
    let dq=position-world_position(sample_uv,sample.depth);
    let plane=max(abs(dot(dq,sample.normal)),abs(dot(dq,n)));
    let depth_weight=exp(-(plane/linear_depth)*(plane/linear_depth)*UPSAMPLE_DEPTH_THRESHOLD);
    let normal_error=pow(clamp(dot(sample.normal,n),0.,1.),4.);
    let normal_weight=clamp(1.-(1.-normal_error)*UPSAMPLE_NORMAL_THRESHOLD,0.,1.);
    let gaussian=exp(-(f32(r)/sigma)*(f32(r)/sigma));
    let weight=gaussian*depth_weight*normal_weight;
    result+=color*weight;
    weight_sum+=weight;
   }
  }
  output=result/weight_sum;
 }
 // Direct rays replace the screen method. Fade their premultiplied
 // radiance and coverage together so probes take the remaining share.
 if world.direct!=0u {
  output*=specular_trace_fade(receiver.roughness,sqrt(world.traced),world.fade);
 }
 textureStore(upsample_output,p,output);
}
