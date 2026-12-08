// The screen probes' filter: each probe's 8×8 radiance shared with the
// probes beside it that stand on its surface, texel for texel, as the
// projection then reads it. A workgroup is a probe, a thread a texel. What
// it writes is the frame's alone: the integration's radiance stays the
// history the next frame's probes take (integrate.wgsl), so no frame's
// sharing reaches the next and the light does not spread from frame to
// frame.
//
// SGL3D's own, where Brixelizer GI filters no probe's radiance (its
// FfxBrixelizerGIBlurGI, ffx_brixelizergi_main.h 1725, filters the pixels'
// light after the gather; see common.wgsl). The practice it follows is the
// probe-space spatial filter of Unreal Engine 5's Lumen screen probe gather
// (Wright, "Radiance Caching for Real-Time Global Illumination", SIGGRAPH
// 2021 Advances in Real-Time Rendering: a probe's radiance filtered over
// the probes about it, direction for direction, a neighbour's ray left
// out where the probe would see its hit under another direction, and a
// neighbour's distant hit left out of a texel whose own hit is near, which
// keeps a contact's shadow and a near emitter's light the probe's own); no
// code is taken. The surface weight is Brixelizer GI's (screen_probe_weight), with
// the least weight that counts as sharing (SCREEN_PROBE_SHARED), and the
// test of what two probes see alike is the integration's
// (SCREEN_PROBE_PARALLAX). A texel one ray holds until the probe traces it
// again, at most the mean of nine probes' rays then: a pixel's light at a
// large render size, whose probes trace three rays a frame, came from one
// ray a texel, and a bright one stood as a blob a tile across for the
// frames the texel kept it (D-167).
@group(0) @binding(0) var<uniform> probes:ScreenProbeParams;
@group(0) @binding(1) var probe_position:texture_2d<f32>;
@group(0) @binding(2) var probe_normal:texture_2d<f32>;
// The probes' radiance as the integration left it (integrate.wgsl).
@group(0) @binding(3) var probe_radiance:texture_2d<f32>;
// Each texel's shared radiance (rgb) and the share of it that misses
// gave, 0 to 1 (a); SCREEN_PROBE_NONE in a where it holds nothing.
@group(0) @binding(4) var probe_filtered:texture_storage_2d<rgba16float,write>;

// The probes of a filter's footprint a side, about a probe: itself and the
// one on each side.
const FILTER_SIDE:u32=3u;
// A tent's weights over them, the footprint's the product of two.
const FILTER_TENT:array<f32,FILTER_SIDE> =array<f32,FILTER_SIDE>(1.,2.,1.);

@compute @workgroup_size(SCREEN_PROBE_SIDE,SCREEN_PROBE_SIDE)
fn share(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) thread:vec3<u32>) {
 let tile=group.xy;
 let texel=thread.xy;
 if any(tile>=probes.tiles) {
  return;
 }
 let at=screen_probe_atlas(tile,texel);
 let probe=screen_probe_unpack(textureLoad(probe_position,tile,0),textureLoad(probe_normal,tile,0));
 let own=textureLoad(probe_radiance,at,0);
 // A probe holds the texels it traces alone (integrate.wgsl), and one it
 // has not traced yet takes the volume's light in the projection
 // (project.wgsl), not its neighbours': theirs without the near hits the
 // test below leaves out would be too dark beside an emitter and too
 // bright beside an occluder.
 if !probe.valid || !screen_probe_traces(texel,probe.normal) || own.a<=0. {
  textureStore(probe_filtered,at,vec4(0.,0.,0.,SCREEN_PROBE_NONE));
  return;
 }
 // In one order, so the sum is the same whatever the threads' (D-85).
 var sum=vec4(0.);
 var total=0.;
 for(var y=0u;y<FILTER_SIDE;y++) {
  for(var x=0u;x<FILTER_SIDE;x++) {
   let beside=vec2<i32>(tile)+vec2<i32>(vec2(x,y))-1;
   if any(beside<vec2(0)) || any(beside>=vec2<i32>(probes.tiles)) {
    continue;
   }
   let other=screen_probe_unpack(textureLoad(probe_position,beside,0),textureLoad(probe_normal,beside,0));
   if !other.valid {
    continue;
   }
   let surface=screen_probe_weight(probe.position,probe.normal,probe.depth,other.position,other.normal);
   if surface<SCREEN_PROBE_SHARED {
    continue;
   }
   let held=textureLoad(probe_radiance,screen_probe_atlas(vec2<u32>(beside),texel),0);
   // Two probes see one thing along a direction where both their hits
   // lie far enough that the way between the probes is a small angle
   // from each: a hit nearer than that is its probe's alone, and so is
   // the texel of a probe whose own hit is, whatever the other's (were
   // the test the other's alone, a probe beside an emitter would share
   // its neighbours' misses and they not its hit, and the light be
   // lost). A miss lies along the same direction from both.
   if held.a<=0. || length(other.position-probe.position)>SCREEN_PROBE_PARALLAX*min(own.a,held.a) {
    continue;
   }
   let weight=FILTER_TENT[x]*FILTER_TENT[y]*surface;
   sum+=vec4(held.rgb,select(0.,1.,held.a>=SCREEN_PROBE_DISTANT))*weight;
   total+=weight;
  }
 }
 // The probe's own texel is among them, the way to itself being none.
 textureStore(probe_filtered,at,sum/total);
}
