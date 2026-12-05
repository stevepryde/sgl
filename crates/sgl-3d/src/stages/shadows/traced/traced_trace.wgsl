// The ray-traced shadow trace (the architecture's Ray-traced shadows): per
// pixel of half the render size, one visibility ray toward each slot's
// light that reaches the surface, through the scene ray function set of
// the hardware path (scene_segment_visible under SCENE_SIDES_SHADOW, and
// under SCENE_SIDES_DIRECTIONAL_SHADOW toward the directional light), into
// the slot's bit of its 8×4 tile's mask, which AMD's denoiser reads.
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
// (SCENE_SIDES_DIRECTIONAL_SHADOW), as the cascades draw none of it, where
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
// Each tracing pixel's shading normal for the denoiser, Wicked's
// half-resolution normals copy.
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

// The index of the directional light with the frame's cascades, which
// slot 0 holds; FRAME_DIRECTIONAL_LIGHTS for none.
fn traced_directional_light()->u32 {
 for (var index=0u;index<FRAME_DIRECTIONAL_LIGHTS;index++) {
  if (frame.directional_lights[index].flags&DIRECTIONAL_LIGHT_SHADOW)!=0u {
   return index;
  }
 }
 return FRAME_DIRECTIONAL_LIGHTS;
}

// Whether slot `key`'s light is unoccluded from the surface at `position`
// with base normal `normal` and coat normal `coat_normal` (G-buffer
// normal.BA: the coat's mapped normal, else the geometry normal), along a
// ray toward the point of the light `random` draws (light_surface.wgsl);
// false where the light does not reach the surface. The reach test covers
// both normals and the light's sphere or disc (light_faces): where both
// face away from all of it, no lobe takes the light. It is never narrower
// than the lighting's, which takes a coatless surface's base normal alone
// (Surface): a coatless pixel keeps its geometry normal here, since its
// texel carries onto the neighbours the upsample and denoiser share, whose
// own mapped normals may face a light its own does not. Where `untraced`, a
// baked light at a receiver that takes no baked lights, which the lighting
// never gives it, no ray is cast and the light is unoccluded where it
// reaches: a value no lighting at the pixel reads, chosen for the passes
// after, whose upsample and denoiser carry a texel's value onto receivers
// beside it that do take the light (a moving instance over a lightmapped
// floor), where 1 leaves what their own rays see, as most of that floor's
// rays found it, and 0 would darken their edges and take a light from a
// receiver a few pixels across. The light's reach is kept, so a 1 never
// stands where a light does not reach, whose lighting term is zero beside
// it.
fn traced_visible(key:u32,untraced:bool,position:vec3<f32>,normal:vec3<f32>,coat_normal:vec3<f32>,random:vec2<f32>)->bool {
 if key==SHADOW_MASK_DIRECTIONAL {
  let index=traced_directional_light();
  if index>=2u {
   return false;
  }
  let light=frame.directional_lights[index];
  let to_light=normalize(light.direction_to_light);
  if !light_faces(normal,coat_normal,to_light,light.disc_radius) {
   return false;
  }
  let direction=directional_ray_direction(to_light,light.disc_radius*frame.shadow_softness,random);
  let origin=traced_ray_origin(position,normal,coat_normal,direction);
  return scene_segment_visible(origin,direction,TRACED_T_MIN,TRACED_FAR,SCENE_SIDES_DIRECTIONAL_SHADOW);
 }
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
 let origin=traced_ray_origin(position,normal,coat_normal,ray.xyz);
 return scene_segment_visible(origin,ray.xyz,TRACED_T_MIN,ray.w,SCENE_SIDES_SHADOW);
}

// Full-resolution `pixel`'s linear depth, the sky's where the G-buffer
// drew nothing there.
fn traced_drawn_depth(pixel:vec2<u32>)->f32 {
 let z=textureLoad(traced_depth,pixel,0);
 if z<=0. {
  return TRACED_SKY_DEPTH;
 }
 return traced_linear_depth(traced_position((vec2<f32>(pixel)+.5)*traced.full.zw,z));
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
// The index (x, then y) of the pixel of tracing texel `q`'s block the
// texel stands for: 2q, but where 2q holds no receiver, the block's pixel
// that does, and where another pixel of the block holds a receiver in
// front that the even grid misses (traced_missed), that pixel; the
// nearest of several, the lower index of equals. The trace makes the choice once; the other
// passes read it (traced_texel_pixel).
fn traced_block_choice(q:vec2<u32>)->u32 {
 let even_pixel=q*2u;
 let drawn=traced_drawn_depth(even_pixel);
 let receives=traced_receives(even_pixel,drawn);
 let even=select(TRACED_SKY_DEPTH,drawn,receives);
 var chosen=0u;
 var nearest=TRACED_SKY_DEPTH;
 for (var index=1u;index<TRACED_BLOCK_PIXELS;index++) {
  let offset=vec2(index&1u,index>>1u);
  let pixel=even_pixel+offset;
  if any(pixel>=vec2<u32>(traced.full.xy)) {
   continue;
  }
  let depth=traced_drawn_depth(pixel);
  // Nothing in front of a receiving 2q is missed.
  if depth>=nearest || (receives && !traced_nearer(depth,even)) {
   continue;
  }
  if !traced_receives(pixel,depth) || (receives && !traced_missed(q,offset,depth,even)) {
   continue;
  }
  chosen=index;
  nearest=depth;
 }
 return chosen;
}

// The turn of a block's pixels a texel's rays leave from, a pixel a frame
// by the stage's frame count, as XORs of the index (x, then y) of the
// pixel the texel stands for: that pixel, the one diagonal to it, the one
// beside it in x, then in y. Over four frames the texel's history holds
// every pixel of its surface in its block once, where one fixed pixel
// sampled a thin or diagonal shadow at half resolution (#939). Any two
// frames in turn are diagonal to each other or, with the next two, cover
// the block, so the mean of the frames a history weighs most is the
// block's centre. A restart (frame count 0) casts from the pixel the
// texel stands for.
const TRACED_BLOCK_TURN=array<u32,TRACED_BLOCK_PIXELS>(0u,3u,1u,2u);
// Whether full-resolution `pixel` holds a receiver of the surface at
// linear depth `depth` (traced_closeness).
fn traced_same_surface(pixel:vec2<u32>,depth:f32)->bool {
 let drawn=traced_drawn_depth(pixel);
 return traced_receives(pixel,drawn) && traced_closeness(drawn,depth)>TRACED_LEAST_WEIGHT;
}
// The index (x, then y) of the pixel of tracing texel `q`'s block whose
// rays the texel casts this frame: the frame's turn from the pixel the
// texel stands for, `chosen` (traced_block_choice), of linear depth
// `depth` (TRACED_BLOCK_TURN); where that pixel is not of the same
// surface, the first that is of the pixels beside it in x, beside it in y
// and diagonal to it, so a block whose surface holds two of its pixels
// takes each in two frames of four, and one that holds three takes one of
// them twice. A pixel of another surface is no pixel of the texel's: its
// receiver is another texel's to the denoiser's depth test, and the
// upsample's search gives it the shadow of the blocks about it.
fn traced_block_turn(q:vec2<u32>,chosen:u32,depth:f32)->u32 {
 let turn=chosen^TRACED_BLOCK_TURN[traced.frame%TRACED_BLOCK_PIXELS];
 for (var step=0u;step<TRACED_BLOCK_PIXELS;step++) {
  let index=turn^step;
  if index==chosen {
   return index;
  }
  let pixel=q*2u+vec2(index&1u,index>>1u);
  if all(pixel<vec2<u32>(traced.full.xy)) && traced_same_surface(pixel,depth) {
   return index;
  }
 }
 return chosen;
}

// The visibility words of tracing pixel `q`, each slot's 1 where its ray
// is clear, and its record, which it stores: the linear depth and the
// shading normal of the pixel of its block it stands for
// (traced_block_choice), which every pass after takes for its surface's,
// and that pixel's index in its block (traced_texel_pixel). The rays leave
// this frame's pixel of the block in turn (traced_block_turn), which is of
// the same surface, so what the denoiser compares and reprojects is the
// same in every frame of a turn. None for a pixel beyond the tracing size.
fn traced_pixel(q:vec2<u32>)->vec4<u32> {
 if any(q>=vec2<u32>(traced.reduced.xy)) {
  return vec4(0u);
 }
 let index=traced_block_choice(q);
 let pixel=traced_block_pixel(q,index);
 let z=textureLoad(traced_depth,pixel,0);
 // A pixel the G-buffer drew nothing lit at is no receiver: the lighting
 // reads none of its slots, and it records the sky's depth, so the
 // upsample and the denoiser weigh it as a sky texel. The choice takes a
 // receiver wherever the block holds one.
 if z<=0. || !gbuffer_lit(textureLoad(traced_f0,pixel,0)) {
  textureStore(traced_half_depth,q,traced.current,vec4(TRACED_SKY_DEPTH));
  textureStore(traced_half_normal,q,vec4(0.));
  return vec4(0u);
 }
 let depth=traced_linear_depth(traced_position((vec2<f32>(pixel)+.5)*traced.full.zw,z));
 textureStore(traced_half_depth,q,traced.current,vec4(depth));
 textureStore(traced_half_normal,q,vec4(gbuffer_base_normal(textureLoad(traced_normal,pixel,0)),f32(index)));
 return traced_cast(q,traced_block_pixel(q,traced_block_turn(q,index,depth)));
}
// Low-discrepancy spatio-temporal sampler for soft-shadow light-disc draws:
// a 64x64 Hilbert-curve spatial R2 shift (Roberts 2018 plastic constant in
// 32-bit fixed point) combined modulo 2^32 with a 2D Sobol (0, 2)-sequence
// in time whose low two bits rotate every four frames so both stride-1
// frames and each subpixel of `traced_block_turn` (period 4) stratify the
// unit square without locking to one quadrant. Zero textures, zero bindings.
const TRACED_HILBERT_BITS:u32=6u;
const TRACED_SOBOL_BITS:u32=32u;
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
fn traced_sobol2(seed:u32)->vec2<u32> {
 let pt=(seed&~3u)|((seed+(seed>>2u))&3u);
 let x=reverseBits(pt);
 var y=0u;
 var v=0x80000000u;
 var m=pt;
 for (var bit=0u;bit<TRACED_SOBOL_BITS;bit++) {
  if m==0u {
   break;
  }
  if (m&1u)!=0u {
   y^=v;
  }
  m>>=1u;
  v^=(v>>1u);
 }
 return vec2(x,y);
}
fn traced_low_discrepancy(q:vec2<u32>,seed:u32)->vec2<f32> {
 let spatial=traced_hilbert_index(q)*TRACED_R2_STEP;
 let bits=spatial+traced_sobol2(seed);
 return vec2<f32>(bits>>vec2(8u))*(1./16777216.);
}
// The visibility words of tracing pixel `q`, its rays leaving
// full-resolution `pixel`, a receiver, from its own depth and normals.
fn traced_cast(q:vec2<u32>,pixel:vec2<u32>)->vec4<u32> {
 var words=vec4(0u);
 let f0=textureLoad(traced_f0,pixel,0);
 let position=traced_position((vec2<f32>(pixel)+.5)*traced.full.zw,textureLoad(traced_depth,pixel,0));
 let normals=textureLoad(traced_normal,pixel,0);
 let normal=gbuffer_base_normal(normals);
 let coat_normal=gbuffer_coat_normal(normals);
 // Low-discrepancy spatio-temporal draw on every light a pixel and frame.
 let random=traced_low_discrepancy(q,traced.seed);
 // The slots whose baked light the receiver never takes, as the lighting
 // pass decides it (gbuffer_takes_baked_lights): no ray for them.
 let untraced=select(shadow_mask_slots.baked,0u,gbuffer_takes_baked_lights(f0));
 for (var slot=0u;slot<RT_SHADOW_LIGHTS;slot++) {
  let key=shadow_mask_slot_key(slot);
  if key!=SHADOW_MASK_EMPTY && traced_visible(key,((untraced>>slot)&1u)!=0u,position,normal,coat_normal,random) {
   words=traced_store(words,slot,1.);
  }
 }
 return words;
}

// The tile's bits of the pixels that see each slot's light.
var<workgroup> traced_tile:array<atomic<u32>,RT_SHADOW_LIGHTS>;

// A workgroup is one 8×4 tile of the denoiser: its pixels' bits are
// gathered as Wicked's trace gathers them into its tile buffer (309–319),
// lane (y % 4) · 8 + x % 8 (ffx_denoiser_shadows_util.h
// FFX_DNSR_Shadows_GetBitMaskFromPixelPosition), and its first
// SHADOW_MASK_LAYERS invocations store a layer each.
@compute @workgroup_size(8,4) fn traced_shadow_rays(@builtin(global_invocation_id) id:vec3<u32>,@builtin(workgroup_id) tile:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
 let words=traced_pixel(id.xy);
 for (var slot=0u;slot<RT_SHADOW_LIGHTS;slot++) {
  if ((words[shadow_mask_layer(slot)]>>(8u*shadow_mask_channel(slot)))&0xffu)!=0u {
   atomicOr(&traced_tile[slot],1u<<lane);
  }
 }
 workgroupBarrier();
 if lane<SHADOW_MASK_LAYERS {
  let slots=shadow_mask_layer_slots(lane);
  textureStore(traced_tiles,tile.xy,lane,vec4(
   atomicLoad(&traced_tile[slots.x]),
   atomicLoad(&traced_tile[slots.y]),
   atomicLoad(&traced_tile[slots.z]),
   atomicLoad(&traced_tile[slots.w]),
  ));
 }
}
