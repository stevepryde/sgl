// The ray-traced shadow trace (the architecture's Ray-traced shadows): per
// pixel of half the render size, one visibility ray toward each slot's
// light that reaches the surface, through the scene ray function set of
// the hardware path (scene_segment_visible under SCENE_SIDES_SHADOW for local
// lights, and under SCENE_SIDES_DIRECTIONAL_BOTH toward the directional light),
// into the slot's bit of its 8×4 tile's mask, which AMD's denoiser reads.
// Group 0 is the camera's lit group (its frame's directional lights and
// the scene's lights), group 1 the scene's, group 3 the stage's own with
// the TLAS.
//
// Ports Wicked Engine 2ff1d9e's rtshadowCS.hlsl, which is
// screenspaceshadowCS.hlsl under RTSHADOW and RTAPI (9–14, 45–46, 76–84,
// 97–210, 215–257, 298–301, 309–319; MIT, src/LICENSE-wicked.txt): half
// resolution (DOWNSAMPLE 2), a ray from the surface with TMin 0.01 toward a
// point drawn on a point, spot or rectangle light or a direction within a
// directional light's disc, to infinity for the latter (light_surface.wgsl),
// cast where the light reaches the surface, culling front faces, its first
// hit ending it, 8 bits a light, and the denoised lights' bits gathered by
// 8×4 tile. Changed at the port boundary: every slot's bits are gathered,
// a word of the tile mask a slot and a layer a word, where Wicked gathers
// its first four lights' alone, as every slot is denoised
// (traced/denoise.rs, D-101), and the visibility words are not kept, which
// Wicked's temporal blend of its other lights reads; a light's size, a
// point or spot light's radius and a directional light's disc, is scaled
// by FrameInput::shadow_softness, as the maps' penumbrae are; a pixel's
// lights are the slot table's (shadow_mask_slots.wgsl), not the first sixteen of a
// sorted entity array; a light reaches the surface as the lit library's
// light_reach says (range, cone, and where the base or the G-buffer's coat
// normal, a coatless surface's geometry normal (traced_visible), faces any
// of its sphere; a rectangle the
// half-space before its face), a directional light where either faces any
// of its disc (light_faces); a baked light casts no ray at a
// receiver that takes no baked lights, which the lighting never gives
// them (the slot table's baked bits, the G-buffer's F0 flag), its slot
// holding 1 there wherever the light reaches (traced_visible), where
// Wicked traces no static light live at all; the depth and normals the
// passes after take are the G-buffer's at the full-resolution pixel tracing
// pixel q stands for (traced_block_choice), where Wicked samples depth
// linearly between four and its normals at pixel 2q, and the rays leave
// each pixel of that surface in its block in turn, a pixel a frame, from
// that pixel's own depth and normals (traced_block_turn), where Wicked's
// leave one point every frame; the side policy and
// cut-out texels are the shared predicate's, where Wicked's query culls
// front faces and alpha-tests candidates; a material that casts no
// directional shadow (asset::Material::casts_directional_shadow) is passed
// by the directional light's rays under that predicate
// (SCENE_SIDES_DIRECTIONAL_BOTH, both sides as the cascades and DDGI rays
// occlude), as the cascades draw none of it, where
// Wicked's caster flag is an object's, for every light, in its instance
// mask (4323a33c wiScene.cpp 4766–4773, IsCastingShadow); a pixel the
// G-buffer drew
// nothing lit at (an unlit material) casts nothing and is the sky to the
// passes after, which Wicked, without unlit pixels, traces; the draw on
// the light is a hash of the pixel and the frame (hash.wgsl), where Wicked
// reads blue noise, a departure the owner judges (RD-5); a ray toward a
// local light ends TMin short of the point it draws, where Wicked's ends
// at it, so the light's own fixture, which that point may lie on, never
// occludes it (light_visibility_ray, #228); the tile's bits
// gather through workgroup atomics into a storage texture, where Wicked
// ORs them into a buffer; and the half-resolution normals copy (310) holds
// the shading normal as it is, which the denoiser reads directly, where
// Wicked's encodes it to [0, 1] and its denoiser normalises it back,
// and its fourth component records the pixel of the block the texel
// stands for (traced_texel_pixel).
//
// Which pixel of a block a texel stands for departs from both engines.
// Wicked's trace takes one depth for the block, sampled linearly at its
// centre, and the normals at pixel 2q, and its upsample weighs each texel
// by the block's farthest depth (the depth pyramid's mip 1, the least of
// four reversed depths, visibility_resolveCS.hlsl 130–139;
// rtshadow_upsampleCS.hlsl 35–55); AMD's hybrid shadows sample traces
// every pixel (FidelityFX SDK 1.1, its classifier and denoiser at the
// render size), so has no block to choose from. At half size neither
// samples a feature one pixel wide at an odd column or row: a shadowed one
// against the sky read lit, and one in front of a far receiver took that
// receiver's visibility (#794). Here a texel stands for pixel 2q but
// where 2q holds no receiver, or where another pixel of the block holds a
// receiver in front of every even pixel beside it, which none of them
// samples (traced_block_choice), and the upsample searches the blocks
// about a pixel that leaves unsampled (traced_upsample.wgsl). Taking the
// block's nearest receiver instead, the depth-aware choice of
// mixed-resolution effects, gave every occluder edge's blocks to the
// occluder, so the receiver behind an edge lost its own rays in all of
// them. A slit one pixel wide showing a far surface is not taken: it is
// the same surface as the pixels about it, so when that surface is
// reprojected onto its texel the denoiser's depth test cannot tell it
// from a texel standing a pixel off, and takes history across a shadow
// edge; the upsample's search gives it the surface's shadow from the
// blocks about it instead. A feature in front is separated from the
// surface behind by that depth test only where it lies more than its
// disocclusion tolerance (1% of its depth, to 10% edge on,
// ffx_denoiser_shadows_tileclassification.wgsl) in front.
//
// A texel's rays turn over its block's pixels of its surface, a pixel a
// frame, while its depth, normals and motion stay those of the pixel it
// stands for (traced_block_turn, #939): rays from one pixel of each block
// sample a hard shadow at half resolution, so a diagonal edge stair-stepped
// in 2-pixel blocks and a shadow thinner than a block broke into dashes,
// whatever the upsample did, while the turn lets each texel's history hold
// its block's mean, which the upsample places at the block's centre.
// Kajiya turns the pixel its half-resolution passes take over a block's
// four by the frame's index (EmbarkStudios/kajiya 9fdec0f
// assets/shaders/inc/frame_constants.hlsl hi_px_subpixels; MIT/Apache-2.0,
// read for the practice, none of its code is here), whatever surface each
// pixel holds; here a pixel of another surface is left to its own, as the
// choice leaves it, so what the denoiser compares and reprojects for a
// texel is the same in every frame.
//
// A workgroup, one 8×4 tile, casts toward a slot's light only where the
// light's range, and a rectangle's half-space, reach the box about its
// receivers' positions (traced_group_reached, #1079), where Wicked's every
// pixel walks its first sixteen lights: the tile's threads gather the box
// through workgroup atomics and its first sixteen test a slot each, so a
// pixel's loop holds the slots that reach its tile alone. A slot left out
// reaches no receiver of the tile (light_reach's attenuation is 0 past the
// range and behind a rectangle's face), so its bits are those the loop
// over every slot gave.
override trace_directional_only:bool=false;
@group(3) @binding(0) var traced_depth:texture_depth_2d;
@group(3) @binding(1) var traced_normal:texture_2d<f32>;
@group(3) @binding(2) var traced_f0:texture_2d<f32>;
@group(3) @binding(3) var<uniform> traced:TracedParams;
@group(3) @binding(4) var<uniform> shadow_mask_slots:ShadowMaskSlots;
// The depth pair, a layer a frame: this frame's is TracedParams.current.
@group(3) @binding(5) var traced_half_depth:texture_storage_2d_array<r32float,write>;
// Each 8×4 tile's mask of the pixels that see each slot's light, slot s's
// in channel s % 4 of layer s / 4 (tileclassification's
// ReadRaytracedShadowMask, each of the denoiser's chains reading its
// word's layer).
@group(3) @binding(6) var traced_tiles:texture_storage_2d_array<rgba32uint,write>;
// Each tracing pixel's packed 15+15-bit octahedral shading normal and
// 2-bit block pixel index for the denoiser (traced_pack_normal_record).
@group(3) @binding(7) var traced_half_normal:texture_storage_2d<rgba16float,write>;
// Wicked's ray.TMin: where a shadow ray starts along its direction, in
// metres, past its origin (traced_ray_origin).
const TRACED_T_MIN:f32=.01;
// Wicked's FLT_MAX: a directional light's ray reaches as far as the scene,
// whatever the cascades' distance, which bounds the maps alone.
const TRACED_FAR:f32=3.402823466e+38;

// Where a ray leaving the surface at `position` along `direction` starts:
// `position` lifted off the surface on the side the ray leaves, by an
// offset that grows with the position's magnitude. A position
// reconstructed from depth carries rounding proportional to its size,
// centimetres a kilometre out, which a fixed TMin does not clear, so the
// ray met its own receiver from behind (scene_rays_predicate.wgsl's shadow
// policy accepts back faces) and distant surfaces flickered. Ports Falcor
// 759aad0's computeRayOrigin (Source/Falcor/Utils/Geometry/
// GeometryHelpers.slang; BSD-3-Clause, src/LICENSE-falcor.txt), Wächter and
// Binder's "A Fast and Robust Method for Avoiding Self-Intersection" (Ray
// Tracing Gems, chapter 6). Changed: Falcor lifts along the face normal,
// flipped to the ray's side; the G-buffer records no face normal, so the
// lift is along whichever of the receiver's two recorded normals faces the
// ray, base (`normal`, mapped) first and then `coat_normal` (the coat's,
// else the geometry normal), each on the geometry's side of the surface,
// and only where neither does, the base flipped to the ray's side, which
// on a surface with a clearcoat normal map may still point into it. The
// base alone, flipped, pointed into the surface where its map tilts it
// away from the ray while the geometry faces it, by more than the ray
// rises within TMin under a low light, so the ray met its own surface
// (#771). Reconstructing the face normal from the depth instead, as
// Falcor's would have it, costs four more depth loads a pixel and is wrong
// at silhouettes, where a neighbour lies on another surface.
fn traced_ray_origin(position:vec3<f32>,normal:vec3<f32>,coat_normal:vec3<f32>,direction:vec3<f32>)->vec3<f32> {
 var n=normal;
 if dot(normal,direction)<0. {
  n=select(-normal,coat_normal,dot(coat_normal,direction)>=0.);
 }
 let origin=1./16.;
 let f_scale=3./65536.;
 let i_scale=3.*256.;
 // Per-component integer offset to the bit representation of the position.
 let i_off=vec3<i32>(n*i_scale);
 let i_pos=bitcast<vec3<f32>>(bitcast<vec3<i32>>(position)+select(i_off,-i_off,position<vec3(0.)));
 // A small fixed offset near the origin, the scaled one elsewhere.
 let f_off=n*f_scale;
 return select(i_pos,position+f_off,abs(position)<vec3(origin));
}

// Low-discrepancy spatio-temporal sampler for soft-shadow light-disc draws:
// a 64x64 Hilbert-curve spatial R2 shift (Roberts 2018 plastic constant in
// 32-bit fixed point) combined modulo 2^32 with the CPU-precomputed 2D
// Sobol (0, 2)-sequence temporal shift (`traced.sobol`). Zero textures,
// zero bindings.
const TRACED_HILBERT_BITS:u32=6u;
const TRACED_R2_STEP:vec2<u32>=vec2(0xC13FA9A9u,0x91E10DA6u);
fn traced_hilbert_index(p:vec2<u32>)->u32 {
 var x=p.x&63u;
 var y=p.y&63u;
 var d=0u;
 for (var i=0u;i<TRACED_HILBERT_BITS;i++) {
  let s=32u>>i;
  let rx=u32((x&s)!=0u);
  let ry=u32((y&s)!=0u);
  d+=s*s*((3u*rx)^ry);
  if ry==0u {
   if rx==1u {
    x=63u-x;
    y=63u-y;
   }
   let tmp=x;
   x=y;
   y=tmp;
  }
 }
 return d;
}
fn traced_low_discrepancy(q:vec2<u32>)->vec2<f32> {
 let spatial=traced_hilbert_index(q)*TRACED_R2_STEP;
 let bits=spatial+traced.sobol;
 return vec2<f32>(bits>>vec2(8u))*(1./16777216.);
}

// Whether slot `key`'s light is unoccluded from the surface at `position`
// with base normal `normal` and coat normal `coat_normal` (G-buffer
// normal.BA: the coat's mapped normal, else the geometry normal), along a
// ray toward the point of the light `random` draws (light_surface.wgsl);
// false where the light does not reach the surface.
fn traced_visible(key:u32,untraced:bool,position:vec3<f32>,normal:vec3<f32>,coat_normal:vec3<f32>,random:vec2<f32>)->bool {
 var direction:vec3<f32>;
 var t_max:f32;
 var sides:u32;
 if key==SHADOW_MASK_DIRECTIONAL {
  let index=traced.directional_light;
  if index>=FRAME_DIRECTIONAL_LIGHTS {
   return false;
  }
  let light=frame.directional_lights[index];
  let to_light=normalize(light.direction_to_light);
  if !light_faces(normal,coat_normal,to_light,light.disc_radius) {
   return false;
  }
  direction=directional_ray_direction(to_light,light.disc_radius*frame.shadow_softness,random);
  t_max=TRACED_FAR;
  sides=SCENE_SIDES_DIRECTIONAL_BOTH;
 } else {
  if key>=arrayLength(&lights) {
   return false;
  }
  var light=lights[key];
  if light_reach(light,position,normal,coat_normal,false,0.).attenuation<=0. {
   return false;
  }
  if untraced {
   return true;
  }
  // The sphere's radius scaled as the directional light's disc is and as
  // the maps' penumbrae are (local_shadow.wgsl).
  light.radius*=frame.shadow_softness;
  let ray=light_visibility_ray(light,position,random,TRACED_T_MIN);
  direction=ray.xyz;
  t_max=ray.w;
  sides=SCENE_SIDES_SHADOW;
 }
 let origin=traced_ray_origin(position,normal,coat_normal,direction);
 return scene_segment_visible(origin,direction,TRACED_T_MIN,t_max,sides);
}

// Full-resolution `pixel`'s linear depth, the sky's where the G-buffer
// drew nothing there.
fn traced_drawn_depth(pixel:vec2<u32>)->f32 {
 let z=textureLoad(traced_depth,pixel,0);
 if z<=0. {
  return TRACED_SKY_DEPTH;
 }
 return traced_depth_to_linear(pixel,z);
}
// Whether full-resolution `pixel` holds a receiver: something lit drawn.
fn traced_receives(pixel:vec2<u32>,depth:f32)->bool {
 return traced_holds_receiver(depth) && gbuffer_lit(textureLoad(traced_f0,pixel,0));
}
// Whether linear depth `depth` is nearer than `than` by more than the
// same-surface distance (traced_closeness): another surface in front.
fn traced_nearer(depth:f32,than:f32)->bool {
 return depth<than && traced_closeness(depth,than)<=TRACED_LEAST_WEIGHT;
}
// Whether the receiver at linear depth `depth`, at pixel 2q + `offset` of
// tracing texel q's block, is a feature in front that the even grid
// misses: it is nearer (traced_nearer) than every even pixel adjacent to
// it, 2q (at linear depth `even`) and, beside it in x, 2q + (2, 0), in y,
// 2q + (0, 2), and for the diagonal pixel those and 2q + (2, 2), each at
// its receiver's depth or the sky's where it holds none. An even pixel
// beyond the render size is no neighbour, so the frame's edge never makes
// a pixel missed that 2q samples.
fn traced_missed(q:vec2<u32>,offset:vec2<u32>,depth:f32,even:f32)->bool {
 if !traced_nearer(depth,even) {
  return false;
 }
 for (var adjacent=1u;adjacent<TRACED_BLOCK_PIXELS;adjacent++) {
  let step=vec2(adjacent&1u,adjacent>>1u);
  let pixel=q*2u+step*2u;
  if any(step>offset) || any(pixel>=vec2<u32>(traced.full.xy)) {
   continue;
  }
  let drawn=traced_drawn_depth(pixel);
  let neighbour=select(TRACED_SKY_DEPTH,drawn,traced_receives(pixel,drawn));
  if !traced_nearer(depth,neighbour) {
   return false;
  }
 }
 return true;
}

// The turn of a block's pixels a texel's rays leave from, a pixel a frame
// by the stage's frame count, as XORs of the index (x, then y) of the
// pixel the texel stands for: that pixel, the one diagonal to it, the one
// beside it in x, then in y.
const TRACED_BLOCK_TURN=array<u32,TRACED_BLOCK_PIXELS>(0u,3u,1u,2u);

// What tracing pixel `q`'s rays leave from, where it holds a receiver
// (`lit`): the world position and the base and coat normals of the pixel
// of its block whose turn it is, and the slots whose light, baked, casts
// no ray at it (`untraced`). Under trace_directional_only no slot's loop
// follows, and `bits` is the pixel's visibility bitmask already.
struct TracedReceiver {
 lit:bool,
 bits:u32,
 position:vec3<f32>,
 normal:vec3<f32>,
 coat_normal:vec3<f32>,
 untraced:u32,
}
// A pixel that casts nothing, with visibility bitmask `bits`.
fn traced_unlit(bits:u32)->TracedReceiver {
 return TracedReceiver(false,bits,vec3(0.),vec3(0.),vec3(0.),0u);
}
// Tracing pixel `q`'s receiver (TracedReceiver), and its record, which it
// stores: the linear depth and the packed shading normal of the pixel of
// its block it stands for (traced_block_choice), which every pass after
// takes for its surface's, and that pixel's index in its block
// (traced_texel_pixel). Each of the block's four depths is read once and
// kept in registers; F0 is loaded lazily only for pixels that can change
// the choice or become the turn's ray origin.
fn traced_pixel(q:vec2<u32>)->TracedReceiver {
 if any(q>=vec2<u32>(traced.reduced.xy)) {
  return traced_unlit(0u);
 }
 let full=vec2<u32>(traced.full.xy);
 let last_full=full-1u;
 let even_pixel=q*2u;
 let p1=even_pixel+vec2(1u,0u);
 let p2=even_pixel+vec2(0u,1u);
 let p3=even_pixel+vec2(1u,1u);
 let in_x=p1.x<full.x;
 let in_y=p2.y<full.y;
 // Issue all four depth loads in parallel across the 2×2 quad cache line,
 // keeping live register state minimal across the ray query for occupancy.
 let z0=textureLoad(traced_depth,even_pixel,0);
 let z1=select(0.,textureLoad(traced_depth,min(p1,last_full),0),in_x);
 let z2=select(0.,textureLoad(traced_depth,min(p2,last_full),0),in_y);
 let z3=select(0.,textureLoad(traced_depth,min(p3,last_full),0),in_x && in_y);
 if z0<=0. && z1<=0. && z2<=0. && z3<=0. {
  textureStore(traced_half_depth,q,traced.current,vec4(TRACED_SKY_DEPTH));
  textureStore(traced_half_normal,q,vec4(0.));
  return traced_unlit(0u);
 }
 let zs=vec4(z0,z1,z2,z3);
 var ds=vec4(TRACED_SKY_DEPTH);
 var f0_mask=0u;
 var lit_mask=0u;
 var baked_mask=0u;
 if z0>0. {
  ds.x=traced_depth_to_linear(even_pixel,z0);
  let f0=textureLoad(traced_f0,even_pixel,0);
  f0_mask=1u;
  if gbuffer_lit(f0) {
   lit_mask=1u;
  }
  if !trace_directional_only && gbuffer_takes_baked_lights(f0) {
   baked_mask=1u;
  }
 }
 let lit0=lit_mask!=0u;
 let even=select(TRACED_SKY_DEPTH,ds.x,lit0);
 let turn_xor=TRACED_BLOCK_TURN[traced.frame%TRACED_BLOCK_PIXELS];
 let du=traced.depth_unpack;
 let rev_z_persp=du.x==0. && du.y>0. && du.z>0. && du.w==0.;
 var chosen=0u;
 var nearest=TRACED_SKY_DEPTH;
 for (var index=1u;index<TRACED_BLOCK_PIXELS;index++) {
  let z=zs[index];
  if z<=0. {
   continue;
  }
  // On frame % 4 == 0 (turn_xor == 0) under reverse-Z perspective, a pixel
  // with z <= z0 cannot be nearer than pixel 0 and is never visited by turn.
  if lit0 && turn_xor==0u && rev_z_persp && z<=z0 {
   continue;
  }
  let offset=vec2(index&1u,index>>1u);
  let pixel=even_pixel+offset;
  let d=traced_depth_to_linear(pixel,z);
  ds[index]=d;
  if d>=nearest || (lit0 && !traced_nearer(d,even)) {
   continue;
  }
  let f0=textureLoad(traced_f0,pixel,0);
  let bit=1u<<index;
  f0_mask|=bit;
  let is_lit=gbuffer_lit(f0);
  if is_lit {
   lit_mask|=bit;
  }
  if !trace_directional_only && gbuffer_takes_baked_lights(f0) {
   baked_mask|=bit;
  }
  if !is_lit || (lit0 && !traced_missed(q,offset,d,even)) {
   continue;
  }
  chosen=index;
  nearest=d;
 }
 if chosen==0u && !lit0 {
  textureStore(traced_half_depth,q,traced.current,vec4(TRACED_SKY_DEPTH));
  textureStore(traced_half_normal,q,vec4(0.));
  return traced_unlit(0u);
 }
 let depth=ds[chosen];
 let pixel=even_pixel+vec2(chosen&1u,chosen>>1u);
 let chosen_normals=textureLoad(traced_normal,pixel,0);
 let chosen_base=gbuffer_base_normal(chosen_normals);
 textureStore(traced_half_depth,q,traced.current,vec4(depth));
 textureStore(traced_half_normal,q,vec4(chosen_base,f32(chosen)));
 var turn_index=chosen;
 if turn_xor!=0u {
  let turn=chosen^turn_xor;
  for (var step=0u;step<TRACED_BLOCK_PIXELS;step++) {
   let idx=turn^step;
   if idx==chosen {
    turn_index=chosen;
    break;
   }
   let td=ds[idx];
   if !traced_holds_receiver(td) || traced_closeness(td,depth)<=TRACED_LEAST_WEIGHT {
    continue;
   }
   let bit=1u<<idx;
   if (f0_mask&bit)==0u {
    let f0=textureLoad(traced_f0,even_pixel+vec2(idx&1u,idx>>1u),0);
    f0_mask|=bit;
    if gbuffer_lit(f0) {
     lit_mask|=bit;
    }
    if !trace_directional_only && gbuffer_takes_baked_lights(f0) {
     baked_mask|=bit;
    }
   }
   if (lit_mask&bit)!=0u {
    turn_index=idx;
    break;
   }
  }
 }
 let turn_pixel=even_pixel+vec2(turn_index&1u,turn_index>>1u);
 var normal=chosen_base;
 var coat_normal:vec3<f32>;
 if turn_index==chosen {
  coat_normal=gbuffer_coat_normal(chosen_normals);
 } else {
  let turn_normals=textureLoad(traced_normal,turn_pixel,0);
  normal=gbuffer_base_normal(turn_normals);
  coat_normal=gbuffer_coat_normal(turn_normals);
 }
 if trace_directional_only {
  let index=traced.directional_light;
  if index>=FRAME_DIRECTIONAL_LIGHTS {
   return traced_unlit(0u);
  }
  let light=frame.directional_lights[index];
  let to_light=normalize(light.direction_to_light);
  if !light_faces(normal,coat_normal,to_light,light.disc_radius) {
   return traced_unlit(0u);
  }
  let position=traced_position((vec2<f32>(turn_pixel)+.5)*traced.full.zw,zs[turn_index]);
  let soft_radius=light.disc_radius*frame.shadow_softness;
  var direction=to_light;
  if soft_radius>0. {
   direction=directional_ray_direction(to_light,soft_radius,traced_low_discrepancy(q));
  }
  let origin=traced_ray_origin(position,normal,coat_normal,direction);
  return traced_unlit(u32(scene_segment_visible(origin,direction,TRACED_T_MIN,TRACED_FAR,SCENE_SIDES_DIRECTIONAL_BOTH)));
 }
 let position=traced_position((vec2<f32>(turn_pixel)+.5)*traced.full.zw,zs[turn_index]);
 let untraced=select(shadow_mask_slots.baked,0u,(baked_mask&(1u<<turn_index))!=0u);
 return TracedReceiver(true,0u,position,normal,coat_normal,untraced);
}
// The visibility bitmask of tracing pixel `q`'s receiver over the slots of
// `slots` (bit s set where slot s's ray is clear): its tile's
// (traced_group_reached), which no other slot's light reaches it from.
fn traced_slot_bits(q:vec2<u32>,receiver:TracedReceiver,slots:u32)->u32 {
 let random=traced_low_discrepancy(q);
 var bits=0u;
 var slot_mask=slots;
 for (var i=0u;i<RT_SHADOW_LIGHTS;i++) {
  if slot_mask==0u {
   break;
  }
  let slot=countTrailingZeros(slot_mask);
  slot_mask&=slot_mask-1u;
  let key=shadow_mask_slot_key(slot);
  if traced_visible(key,((receiver.untraced>>slot)&1u)!=0u,receiver.position,receiver.normal,receiver.coat_normal,random) {
   bits|=1u<<slot;
  }
 }
 return bits;
}

// The box about a tile's receivers' positions, which its threads gather:
// each axis's least and greatest as integers that order as the floats do
// (traced_ordered), and whether it holds a receiver
// (TRACED_GROUP_RECEIVER), and one whose position is not finite
// (TRACED_GROUP_UNBOUNDED), which no box holds; then the slots whose light
// reaches the box (traced_group_reached), a bit each.
var<workgroup> traced_group_low:array<atomic<u32>,3>;
var<workgroup> traced_group_high:array<atomic<u32>,3>;
var<workgroup> traced_group_flags:atomic<u32>;
var<workgroup> traced_group_slots:atomic<u32>;
const TRACED_GROUP_RECEIVER:u32=1u;
const TRACED_GROUP_UNBOUNDED:u32=2u;
// A float's bits as an integer that orders as the float does, -0 below +0,
// and back: a positive float's with its sign bit set, a negative's
// inverted. Integers alone, so the order holds whatever the float
// comparisons of the backend's compiler assume.
fn traced_ordered(bits:vec3<u32>)->vec3<u32> {
 return select(~bits,bits^vec3(0x80000000u),(bits&vec3(0x80000000u))==vec3(0u));
}
fn traced_unordered(ordered:vec3<u32>)->vec3<f32> {
 return bitcast<vec3<f32>>(select(~ordered,ordered^vec3(0x80000000u),(ordered&vec3(0x80000000u))!=vec3(0u)));
}
// How far past a light's range (the squared distance over the squared
// range, 1 at the range) the nearest point of a tile's box lies before the
// tile leaves the light out, and how far behind a rectangle's face its
// every corner, as a share of the box's reach from the light: each past
// what the rounding of a receiver's own distance and side (light_reach)
// may differ from the box's by, so a tile never leaves out a light that
// light_reach gives one of its receivers.
const TRACED_GROUP_RANGE_MARGIN:f32=1.001;
const TRACED_GROUP_FACE_MARGIN:f32=1e-4;
// Whether slot `slot`'s light may reach a receiver within the box from
// `low` to `high`, both finite: the directional light always; a scene
// light where the box's nearest point is within its range, and for a
// rectangle where a corner of the box is in front of its face, the two
// tests of light_reach that need no normal. A cone and the receiver's
// facing are left to the receiver's own test.
fn traced_group_reached(slot:u32,low:vec3<f32>,high:vec3<f32>)->bool {
 let key=shadow_mask_slot_key(slot);
 if key==SHADOW_MASK_DIRECTIONAL {
  return true;
 }
 if key>=arrayLength(&lights) {
  return false;
 }
 let position=lights[key].position;
 let nearest=position-clamp(position,low,high);
 if dot(nearest,nearest)*lights[key].inverse_square_range>TRACED_GROUP_RANGE_MARGIN {
  return false;
 }
 if rect_lights_enabled && lights[key].shape==LIGHT_RECT {
  // The corner farthest along the face's normal, from the light.
  let normal=lights[key].direction;
  let from_low=low-position;
  let from_high=high-position;
  let front=max(from_low*normal,from_high*normal);
  let reach=max(abs(from_low),abs(from_high));
  if front.x+front.y+front.z<-TRACED_GROUP_FACE_MARGIN*(reach.x+reach.y+reach.z) {
   return false;
  }
 }
 return true;
}

// The tile's bits of the pixels that see each slot's light.
var<workgroup> traced_tile:array<atomic<u32>,RT_SHADOW_LIGHTS>;

// A workgroup is one 8×4 tile (32 threads = 1 SIMDgroup on Apple Silicon),
// matching Wicked's 8×4 tile masks without cross-tile barrier stalls.
@compute @workgroup_size(8,4) fn traced_shadow_rays(@builtin(global_invocation_id) id:vec3<u32>,@builtin(workgroup_id) tile:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
 if trace_directional_only {
  if lane==0u {
   atomicStore(&traced_tile[0],0u);
  }
 } else {
  if lane<RT_SHADOW_LIGHTS {
   atomicStore(&traced_tile[lane],0u);
  }
  if lane<3u {
   atomicStore(&traced_group_low[lane],0xffffffffu);
   atomicStore(&traced_group_high[lane],0u);
  }
  if lane==0u {
   atomicStore(&traced_group_flags,0u);
   atomicStore(&traced_group_slots,0u);
  }
 }
 workgroupBarrier();
 let receiver=traced_pixel(id.xy);
 if trace_directional_only {
  if receiver.bits!=0u {
   atomicOr(&traced_tile[0],1u<<lane);
  }
  workgroupBarrier();
  if lane==0u {
   textureStore(traced_tiles,tile.xy,0u,vec4(atomicLoad(&traced_tile[0]),0u,0u,0u));
  }
 } else {
  // The box about the tile's receivers.
  if receiver.lit {
   let position=bitcast<vec3<u32>>(receiver.position);
   let finite=all((position&vec3(0x7f800000u))!=vec3(0x7f800000u));
   let ordered=traced_ordered(position);
   atomicMin(&traced_group_low[0],ordered.x);
   atomicMin(&traced_group_low[1],ordered.y);
   atomicMin(&traced_group_low[2],ordered.z);
   atomicMax(&traced_group_high[0],ordered.x);
   atomicMax(&traced_group_high[1],ordered.y);
   atomicMax(&traced_group_high[2],ordered.z);
   atomicOr(&traced_group_flags,select(TRACED_GROUP_RECEIVER|TRACED_GROUP_UNBOUNDED,TRACED_GROUP_RECEIVER,finite));
  }
  workgroupBarrier();
  // The slots whose light reaches it, a slot a thread.
  if lane<RT_SHADOW_LIGHTS && (traced.active_slots&(1u<<lane))!=0u {
   let flags=atomicLoad(&traced_group_flags);
   var reached=(flags&TRACED_GROUP_UNBOUNDED)!=0u;
   if flags==TRACED_GROUP_RECEIVER {
    let low=traced_unordered(vec3(atomicLoad(&traced_group_low[0]),atomicLoad(&traced_group_low[1]),atomicLoad(&traced_group_low[2])));
    let high=traced_unordered(vec3(atomicLoad(&traced_group_high[0]),atomicLoad(&traced_group_high[1]),atomicLoad(&traced_group_high[2])));
    reached=traced_group_reached(lane,low,high);
   }
   if reached {
    atomicOr(&traced_group_slots,1u<<lane);
   }
  }
  workgroupBarrier();
  var remaining=0u;
  if receiver.lit {
   remaining=traced_slot_bits(id.xy,receiver,atomicLoad(&traced_group_slots));
  }
  for (var i=0u;i<RT_SHADOW_LIGHTS;i++) {
   if remaining==0u {
    break;
   }
   let slot=countTrailingZeros(remaining);
   remaining&=remaining-1u;
   atomicOr(&traced_tile[slot],1u<<lane);
  }
  workgroupBarrier();
  if lane<SHADOW_MASK_LAYERS && (traced.active_words&(1u<<lane))!=0u {
   let slots=shadow_mask_layer_slots(lane);
   textureStore(traced_tiles,tile.xy,lane,vec4(
    atomicLoad(&traced_tile[slots.x]),
    atomicLoad(&traced_tile[slots.y]),
    atomicLoad(&traced_tile[slots.z]),
    atomicLoad(&traced_tile[slots.w]),
   ));
  }
 }
}
