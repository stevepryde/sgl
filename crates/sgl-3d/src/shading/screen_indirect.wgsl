// Screen-space indirect light's kept result (the architecture's
// Screen-space indirect light): its layout, the similarity test that
// chooses the texels a point takes from it, and the read. The opaque
// stage's pass writes it and reads it back as it accumulates
// (stages/opaque/screen_indirect.wgsl); this frame's two-pass camera lighting
// reads it same-frame through camera_screen_indirect.wgsl. It binds nothing:
// its callers pass the kept result and the view it was written in.
//
// The kept result is one Rgba32Uint texture at half the render size,
// rounded up, so a tap is one load. Each texel stands for its receiver, the
// full-size pixel at its upper left, and holds, as pairs of half floats, the
// light as irradiance / PI in rgb and the coverage, and the receiver's
// positive view depth and the frames accumulated (0: nothing kept); and the
// receiver's normal in the view space of the frame that kept it, octahedral
// as the G-buffer's (gbuffer_octahedral_encode) in two signed 16-bit
// coordinates (screen_indirect_pack).
// Bevy 9d12036 crates/bevy_solari/src/realtime/gbuffer_utils.wesl
// pixel_dissimilar (38–44; MIT, src/LICENSE-bevy.txt): two points are
// dissimilar where the distance of one from the other's tangent plane, over
// its view depth, exceeds 0.003, or their normals oppose.
const SCREEN_INDIRECT_PLANE_DISTANCE:f32=.003;
// The least sum of the passing taps' bilinear weights that keeps anything:
// DiligentFX's TotalWeight > 0.01, as ambient occlusion's history (AO-6).
const SCREEN_INDIRECT_LEAST_WEIGHT:f32=.01;
// A read's bilinear footprint, the taps its loop walks (AR-12).
const SCREEN_INDIRECT_TAPS:u32=4u;
// The light and coverage a point takes, and whether the frame's
// screen-space indirect light lights its pass at all (`measured`), with or
// without a kept texel for this point: where it does, it is the measure of
// the bounce between near surfaces, and occlusion's multi-bounce, the
// estimate of that light, stands down (occlusion_diffuse, D-110).
struct ScreenIndirect {
 light:vec3<f32>,
 coverage:f32,
 measured:bool,
}
fn screen_indirect_none()->ScreenIndirect {
 return ScreenIndirect(vec3(0.),0.,false);
}
// A kept texel's contents.
struct ScreenIndirectKept {
 // Light in rgb, coverage in a.
 value:vec4<f32>,
 depth:f32,
 count:f32,
 // In the view space of the frame that kept it.
 normal:vec3<f32>,
}
fn screen_indirect_pack(kept:ScreenIndirectKept)->vec4<u32> {
 return vec4(pack2x16float(kept.value.rg),pack2x16float(kept.value.ba),pack2x16float(vec2(kept.depth,kept.count)),pack2x16snorm(gbuffer_octahedral_encode(kept.normal)));
}
fn screen_indirect_unpack(texel:vec4<u32>)->ScreenIndirectKept {
 let geometry=unpack2x16float(texel.z);
 return ScreenIndirectKept(vec4(unpack2x16float(texel.x),unpack2x16float(texel.y)),geometry.x,geometry.y,gbuffer_octahedral_decode(unpack2x16snorm(texel.w)));
}
// The camera of the frame the kept result was written in (this frame's for
// same-frame lighting, or the last finished frame's for temporal
// reprojection), in this frame's render frame: the rotation from world space
// to its view space (x right, y up, -z forward), its projection's x and y
// scales, and the render size the kept result was written at. Rust layout:
// stages::opaque::screen_indirect::KeptView.
struct ScreenIndirectView {
 rotation:mat3x3<f32>,
 projection_scale:vec2<f32>,
 render_size:vec2<f32>,
 jitter:vec2<f32>,
 padding:vec2<f32>,
}
// The point at `uv` (y down) and positive view depth `depth` of `view`, in
// its view space, with its raster jitter removed. A centred projection: the
// feature runs under no other.
fn screen_indirect_position(view:ScreenIndirectView,uv:vec2<f32>,depth:f32)->vec3<f32> {
 let ndc=vec2(uv.x*2.-1.,1.-uv.y*2.)-view.jitter;
 return vec3(ndc/view.projection_scale*depth,-depth);
}
// Whether `other`, with `other_normal`, may stand for `position`, with
// `normal`, all in one view space: pixel_dissimilar's negation, the plane
// `normal`'s and the depth `position`'s.
fn screen_indirect_similar(position:vec3<f32>,normal:vec3<f32>,other:vec3<f32>,other_normal:vec3<f32>)->bool {
 let plane=abs(dot(normal,other-position));
 return plane<=SCREEN_INDIRECT_PLANE_DISTANCE*(-position.z) && dot(normal,other_normal)>=0.;
}
// What the kept result holds for a point at `uv` of `view` that lies at
// `position` with `normal` in its view space: the light and coverage
// (`value`) and the frames accumulated (`count`) of the texels about it
// whose count is above 0 and that pass the similarity test, their bilinear
// weights renormalised, and the sum of those weights (`weight`); all 0 where
// that sum is SCREEN_INDIRECT_LEAST_WEIGHT or less. `base` is the first of
// the four texels and `weights` each one's renormalised weight (x, then y;
// 0 for a texel that did not pass), so that what is kept beside the result,
// texel for texel, is read as the result is (screen_indirect_tap).
struct ScreenIndirectTaps {
 value:vec4<f32>,
 count:f32,
 weight:f32,
 base:vec2<i32>,
 weights:vec4<f32>,
}
fn screen_indirect_no_taps()->ScreenIndirectTaps {
 return ScreenIndirectTaps(vec4(0.),0.,0.,vec2(0),vec4(0.));
}
// Tap `index`'s texel of the four from `base`: x, then y.
fn screen_indirect_tap(base:vec2<i32>,index:u32)->vec2<i32> {
 return base+vec2(i32(index&1u),i32(index>>1u));
}
fn screen_indirect_taps(kept:texture_2d<u32>,view:ScreenIndirectView,uv:vec2<f32>,position:vec3<f32>,normal:vec3<f32>)->ScreenIndirectTaps {
 let size=vec2<i32>(textureDimensions(kept));
 // Texel k's receiver is the full-size pixel 2k.
 let at=(uv*view.render_size-.5)*.5;
 let base=vec2<i32>(floor(at));
 let f=at-floor(at);
 let weights=vec4((1.-f.x)*(1.-f.y),f.x*(1.-f.y),(1.-f.x)*f.y,f.x*f.y);
 var taps=screen_indirect_no_taps();
 taps.base=base;
 for (var i=0u;i<SCREEN_INDIRECT_TAPS;i++) {
  let texel=screen_indirect_tap(base,i);
  if any(texel<vec2(0)) || any(texel>=size) || weights[i]<=0. {
   continue;
  }
  let tap=screen_indirect_unpack(textureLoad(kept,texel,0));
  if tap.count<=0. {
   continue;
  }
  let receiver=(vec2<f32>(texel*2)+.5)/view.render_size;
  let other=screen_indirect_position(view,receiver,tap.depth);
  if !screen_indirect_similar(position,normal,other,tap.normal) {
   continue;
  }
  taps.value+=tap.value*weights[i];
  taps.count+=tap.count*weights[i];
  taps.weight+=weights[i];
  taps.weights[i]=weights[i];
 }
 if taps.weight<=SCREEN_INDIRECT_LEAST_WEIGHT {
  return screen_indirect_no_taps();
 }
 return ScreenIndirectTaps(taps.value/taps.weight,taps.count/taps.weight,taps.weight,base,taps.weights/taps.weight);
}
// The light a camera fragment at pixel centre `pixel_xy` (y down, as
// `@builtin(position).xy`), positive view depth `view_depth` and world normal
// `normal` takes from this frame's `kept`, kept in `view`: bilaterally
// upsampled from the half-resolution texels about it that pass
// `screen_indirect_taps`, with no light or coverage where `view_depth <= 0`
// or no texel passes. Measured throughout: the pass reads this frame's kept
// result.
// Same-object depth tolerance used only as a fallback in `screen_indirect_read`
// when all four strict-plane half-res taps fail on a 1-2 px bevel or thin strut:
// tight (1% of view depth) so it never crosses a foreground/background gap or
// opposing normal.
const SCREEN_INDIRECT_BEVEL_DEPTH_TOLERANCE:f32=.01;
fn screen_indirect_read(kept:texture_2d<u32>,view:ScreenIndirectView,pixel_xy:vec2<f32>,view_depth:f32,normal:vec3<f32>)->ScreenIndirect {
 let nothing=ScreenIndirect(vec3(0.),0.,true);
 if view_depth<=0. {
  return nothing;
 }
 let uv=pixel_xy/view.render_size;
 if any(uv<vec2(0.)) || any(uv>vec2(1.)) {
  return nothing;
 }
 let position=screen_indirect_position(view,uv,view_depth);
 let view_normal=view.rotation*normal;
 let taps=screen_indirect_taps(kept,view,uv,position,view_normal);
 if taps.weight>0. {
  // A coverage is a share of the hemisphere, whatever the texels hold.
  return ScreenIndirect(taps.value.rgb,clamp(taps.value.a,0.,1.),true);
 }
 // Fallback for 1-2 px bevels and trims whose strict tangent plane misses all
 // four surrounding even-pixel receivers: accept same-depth, same-hemisphere
 // taps weighted by bilinear weight and normal alignment so thin bevels do not
 // flash to unoccluded ambient on alternating TAA jitter phases.
 let size=vec2<i32>(textureDimensions(kept));
 let at=(uv*view.render_size-.5)*.5;
 let base=vec2<i32>(floor(at));
 let f=at-floor(at);
 let weights=vec4((1.-f.x)*(1.-f.y),f.x*(1.-f.y),(1.-f.x)*f.y,f.x*f.y);
 var value=vec4(0.);
 var weight=0.;
 for (var i=0u;i<SCREEN_INDIRECT_TAPS;i++) {
  let texel=screen_indirect_tap(base,i);
  if any(texel<vec2(0)) || any(texel>=size) || weights[i]<=0. {
   continue;
  }
  let tap=screen_indirect_unpack(textureLoad(kept,texel,0));
  if tap.count<=0. {
   continue;
  }
  let ndotn=dot(view_normal,tap.normal);
  if ndotn<0. || abs(tap.depth-view_depth)>SCREEN_INDIRECT_BEVEL_DEPTH_TOLERANCE*view_depth {
   continue;
  }
  let w=weights[i]*(ndotn+0.1);
  value+=tap.value*w;
  weight+=w;
 }
 if weight<=0. {
  return nothing;
 }
 let fallback=value/weight;
 return ScreenIndirect(fallback.rgb,clamp(fallback.a,0.,1.),true);
}
