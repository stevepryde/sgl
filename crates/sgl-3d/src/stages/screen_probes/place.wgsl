// The screen probes' placement: one probe a tile, on the lit opaque surface
// under the tile's pixel of the frame's lattice, or under another pixel of
// the tile where that one holds none, with its position, view depth and
// normal, and whether the last frame's probes about where it lay hold its
// surface, which a probe without (a fresh one) makes up for with a ray for
// every texel where the frame's budget holds them (screen_probe_rays).
//
// Ports FfxBrixelizerGISpawnScreenProbes (ffx_brixelizergi_main.h 444–502,
// see common.wgsl): a probe on a pixel of its tile, up to max_attempts
// pixels tried, and the test of ReprojectScreenProbes 646–676 for the kept
// probe that holds a new probe's surface. Changed: every tile's first pixel
// is the frame's one lattice offset, where Brixelizer GI draws each tile's
// own by a Hammersley point, so a pixel's four probes stand on a regular
// lattice and weigh bilinearly, and the lattice has a row and a column of
// tiles on the picture's border on each side, so a pixel of the border
// lies between probes as any other does; the later attempts are hashed. A
// probe
// takes lit surfaces alone, and keeps its world position where Brixelizer
// GI keeps its pixel and depth.
@group(0) @binding(0) var<uniform> probes:ScreenProbeParams;
@group(0) @binding(1) var place_depth:texture_depth_2d;
@group(0) @binding(2) var place_normal:texture_2d<f32>;
@group(0) @binding(3) var place_f0:texture_2d<f32>;
@group(0) @binding(4) var place_motion:texture_2d<f32>;
// The last frame's probes.
@group(0) @binding(5) var previous_position:texture_2d<f32>;
@group(0) @binding(6) var previous_normal:texture_2d<f32>;
// This frame's: screen_probe_unpack's two texels, and the pixel position
// each lay at in the last frame (xy), with whether that frame's probes
// about it hold it (w).
@group(0) @binding(7) var probe_position:texture_storage_2d<rgba32float,write>;
@group(0) @binding(8) var probe_normal:texture_storage_2d<rgba16float,write>;
@group(0) @binding(9) var probe_source:texture_storage_2d<rgba32float,write>;
// The frame's probes without history and with, which the trace's budget
// divides by (ScreenProbeParams.fresh and kept).
struct ScreenProbeCounts {
 fresh:atomic<u32>,
 kept:atomic<u32>,
}
@group(0) @binding(10) var<storage,read_write> counts:ScreenProbeCounts;

// Whether pixel `pixel` holds a lit opaque surface.
fn place_lit(pixel:vec2<u32>)->bool {
 return textureLoad(place_depth,pixel,0)>0. && gbuffer_lit(textureLoad(place_f0,pixel,0));
}
@compute @workgroup_size(8,8)
fn place(@builtin(global_invocation_id) id:vec3<u32>) {
 let tile=id.xy;
 if any(tile>=probes.tiles) {
  return;
 }
 var pixel=vec2<u32>(screen_probe_lattice_pixel(vec2<i32>(tile),probes.lattice,probes));
 var found=place_lit(pixel);
 // The later attempts fall within half a tile of the lattice's point.
 let first=(vec2<i32>(tile)-1)*i32(probes.tile)+vec2<i32>(probes.lattice)-i32(probes.tile/2u);
 for(var attempt=1u;attempt<SCREEN_PROBE_PLACE_ATTEMPTS && !found;attempt++) {
  let at=hash33(vec3(tile.y*probes.tiles.x+tile.x,probes.run,attempt)).xy%vec2(probes.tile);
  pixel=vec2<u32>(clamp(first+vec2<i32>(at),vec2(0),vec2<i32>(probes.size)-1));
  found=place_lit(pixel);
 }
 if !found {
  textureStore(probe_position,tile,vec4(0.));
  textureStore(probe_normal,tile,vec4(0.));
  textureStore(probe_source,tile,vec4(0.));
  return;
 }
 let device_depth=textureLoad(place_depth,pixel,0);
 let position=screen_probe_world(pixel,device_depth,probes);
 let depth=screen_probe_view_depth(device_depth,probes);
 let normals=textureLoad(place_normal,pixel,0);
 let normal=gbuffer_coat_normal(normals);
 // Where it lay in the last frame's lattice, and whether the probes about
 // that hold its surface.
 let motion=textureLoad(place_motion,pixel,0);
 let previous=screen_probe_previous_pixel(pixel,motion,probes);
 let footprint=screen_probe_footprint(previous,probes.previous_lattice,probes);
 var sharing=0.;
 if probes.run>0u && motion.w>0. {
  for(var tap=0u;tap<SCREEN_PROBE_TAPS;tap++) {
   let at=footprint.base+SCREEN_PROBE_TAP_OFFSETS[tap];
   if any(at<vec2(0)) || any(at>=vec2<i32>(probes.tiles)) {
    continue;
   }
   let kept=screen_probe_unpack(textureLoad(previous_position,at,0),textureLoad(previous_normal,at,0));
   if kept.valid {
    sharing+=footprint.weights[tap]*screen_probe_weight(position,normal,depth,kept.position+probes.shift,kept.normal);
   }
  }
 }
 let fresh=sharing<SCREEN_PROBE_SHARED;
 if fresh {
  atomicAdd(&counts.fresh,1u);
 } else {
  atomicAdd(&counts.kept,1u);
 }
 textureStore(probe_position,tile,vec4(position,depth));
 textureStore(probe_normal,tile,vec4(normals.zw,select(0.,1.,fresh),1.));
 textureStore(probe_source,tile,vec4(previous,0.,select(1.,0.,fresh)));
}
