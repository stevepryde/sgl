// The motion's tile maximum and its 3x3 tile neighbourhood maximum:
// Wicked Engine's motion blur tile passes, after Jimenez 2014 ("Next
// Generation Post Processing in Call of Duty: Advanced Warfare") and McGuire
// et al. 2012 ("A Reconstruction Filter for Plausible Motion Blur"). Motion
// blur (stages/motion_blur.wgsl) reduces its blur vectors with them at the
// scene size after antialiasing, and TAA's motion reach
// (stages/antialiasing/reach.rs) the frame's motion in pixels at the render
// size before it, each on its own targets (view/motion_tiles.rs).
//
// Ports Wicked Engine 4323a33 WickedEngine/shaders/
// motionblur_tileMaxVelocity_horizontalCS.hlsl,
// motionblur_tileMaxVelocity_verticalCS.hlsl and
// motionblur_neighborhoodMaxVelocityCS.hlsl, MIT (src/LICENSE-wicked.txt).
// Changes:
// - One tile pass (motionblur_tileMaxVelocity), a workgroup a tile, reduces
//   the tile's pixels through workgroup memory, where Wicked's horizontal
//   and vertical passes reduce them through a target of the tile columns'
//   rows: the longest of the same velocities, without that target or its
//   pass, and a spread carried from each row's longest to the tile's once,
//   where the vertical pass carried it across each row's in turn
//   (D-175).
// - Velocities are the motion target's times `velocity_scale`, in pixels of
//   the frame being tiled: blur vectors for motion blur (the frame's size
//   times the shutter), the motion in pixels for the reach (the render
//   size). Wicked scales UV velocity by its strength and the reciprocal
//   resolution.
// - Each velocity is at most two tiles long, as McGuire et al. 2012 clamp
//   each velocity's radius to the tile size: a 3x3 tile neighbourhood
//   carries a velocity one tile. Wicked does not clamp.
// - Each tile texture holds the longest velocity in xy and, in z, its
//   spread: a bound on how far any of the tile's velocities lies from the
//   longest or its negation, whichever is nearer (motion_tile_merge). Wicked keeps the shortest velocity
//   in zw, and its blur takes a tile for one of even blur where the
//   lengths agree, which crossing blurs of one length pass; the spread is
//   at least that difference of lengths and is under a pixel only where
//   the blurs agree as vectors, up to sign, which the mirrored average
//   cannot tell apart (D-126). Tiles beyond the frame's edge are its edge
//   tiles, and samples beyond it its edge pixels.
// - Each loop runs a thread's rows of a tile's MOTIONBLUR_TILESIZE pixels
//   or a tile's 3x3 tiles, pipeline-overridable constants set from Rust
//   ones (AR-12).
struct MotionTiles {
 // Frame pixels per unit of the motion target.
 velocity_scale:vec2<f32>,
 // The motion target's size over the frame's: motion texels per frame
 // pixel.
 render_scale:vec2<f32>,
}
@group(0) @binding(0) var<uniform> motion_tiles:MotionTiles;
@group(0) @binding(1) var texture_velocity:texture_2d<f32>;
// The frame being tiled, whose size the tiles cover.
@group(0) @binding(3) var input:texture_2d<f32>;
// The tile pass's result.
@group(0) @binding(4) var tiles:texture_2d<f32>;
// This pass's tiles.
@group(0) @binding(5) var output:texture_storage_2d<rgba16float,write>;

// Frame pixels per tile side (shading/motion_tiles.rs TILE_SIZE).
override MOTIONBLUR_TILESIZE:u32;

// The last pixel of the frame and the last texel of the motion target,
// which an invocation takes once for every velocity it reads.
struct MotionFrame {
 last:vec2<i32>,
 motion_last:vec2<u32>,
}
fn motion_frame()->MotionFrame {
 return MotionFrame(vec2<i32>(textureDimensions(input))-1,textureDimensions(texture_velocity)-1u);
}

// The blur vector at `pixel` of `frame`, edge pixels beyond it, at most
// two tiles long.
fn motionblur_velocity(pixel:vec2<i32>,frame:MotionFrame)->vec2<f32> {
 let frame_pixel=clamp(pixel,vec2(0),frame.last);
 let texel=min(vec2<u32>((vec2<f32>(frame_pixel)+0.5)*motion_tiles.render_scale),frame.motion_last);
 let velocity=textureLoad(texture_velocity,texel,0).xy*motion_tiles.velocity_scale;
 let longest=2.0*f32(MOTIONBLUR_TILESIZE);
 return velocity*min(1.0,longest/max(length(velocity),1e-30));
}

// How far `a` lies from `b` or its negation, whichever is nearer: the
// mirrored average samples a velocity and its negation alike.
fn motion_distance_up_to_sign(a:vec2<f32>,b:vec2<f32>)->f32 {
 return min(length(a-b),length(a+b));
}

// A tile's velocities as the passes reduce them: the longest, its length,
// and the spread, at least how far any velocity merged lies from the
// longest or its negation.
struct MotionTile {
 longest:vec2<f32>,
 longest_length:f32,
 spread:f32,
}

// A tile that holds no velocity yet: its spread, far below any distance,
// stays below while the longest changes and gives way to the first merged.
fn motion_tile_empty()->MotionTile {
 return MotionTile(vec2(0.0),0.0,-1e30);
}

// `tile` with the velocities `longest` stands for, which lie within
// `spread` of it or its negation. A merged velocity lies within its own
// spread of its longest and so, by the triangle inequality the distance up
// to sign keeps, within that plus the distance between that longest and
// whatever the tile chooses as its longest: the spread is carried across
// each change of longest, never understated beyond binary16's rounding of
// what a pass stores. Velocities that are all one vector or its negation
// add nothing.
fn motion_tile_merge(tile:MotionTile,longest:vec2<f32>,spread:f32)->MotionTile {
 var merged=tile;
 let magnitude=length(longest);
 if magnitude>merged.longest_length {
  merged.spread+=motion_distance_up_to_sign(merged.longest,longest);
  merged.longest=longest;
  merged.longest_length=magnitude;
 }
 merged.spread=max(merged.spread,spread+motion_distance_up_to_sign(longest,merged.longest));
 return merged;
}

fn motion_tile_store(id:vec2<u32>,tile:MotionTile) {
 textureStore(output,id,vec4(tile.longest,tile.spread,0.0));
}

// The threads of the tile pass's workgroup, which is one tile: one down
// each of its rows.
const MOTION_TILE_THREADS:u32=32u;
// A tile's reduction. Workgroup memory starts at zero: no length, no
// thread, no spread. The bits of the longest of the threads' velocities'
// lengths, which order as the lengths do, since none is negative;
// MOTION_TILE_NO_THREAD less the index of the first thread holding a
// velocity of that length; that velocity; and the bits of the tile's
// spread, as the lengths.
var<workgroup> motion_tile_length:atomic<u32>;
var<workgroup> motion_tile_thread:atomic<u32>;
var<workgroup> motion_tile_longest:vec2<f32>;
var<workgroup> motion_tile_spread:atomic<u32>;
const MOTION_TILE_NO_THREAD:u32=0xffffffffu;

// The tile pass: each tile's longest velocity and spread. Each thread
// merges the tile's pixels along MOTIONBLUR_TILESIZE / MOTION_TILE_THREADS
// of its rows (rounded up, within the tile), as Wicked's horizontal pass
// merges a row and motion_tile_merge velocities; the workgroup takes the
// longest of
// its threads' longest, the first thread's where several are as long, and
// merges every thread's into it, each carried to that longest once.
@compute @workgroup_size(1,MOTION_TILE_THREADS,1)
fn motionblur_tileMaxVelocity(@builtin(workgroup_id) id:vec3<u32>,@builtin(local_invocation_index) index:u32) {
 let frame=motion_frame();
 let rows=(MOTIONBLUR_TILESIZE+MOTION_TILE_THREADS-1u)/MOTION_TILE_THREADS;
 var tile=motion_tile_empty();
 for (var y=0u;y<rows;y+=1u) {
  for (var x=0u;x<MOTIONBLUR_TILESIZE;x+=1u) {
   let within=vec2(x,index*rows+y);
   if all(within<vec2(MOTIONBLUR_TILESIZE)) {
    let pixel=id.xy*MOTIONBLUR_TILESIZE+within;
    tile=motion_tile_merge(tile,motionblur_velocity(vec2<i32>(pixel),frame),0.0);
   }
  }
 }
 let length_bits=bitcast<u32>(tile.longest_length);
 atomicMax(&motion_tile_length,length_bits);
 workgroupBarrier();
 if length_bits==atomicLoad(&motion_tile_length) {
  atomicMax(&motion_tile_thread,MOTION_TILE_NO_THREAD-index);
 }
 workgroupBarrier();
 if atomicLoad(&motion_tile_thread)==MOTION_TILE_NO_THREAD-index {
  motion_tile_longest=tile.longest;
 }
 workgroupBarrier();
 // motion_tile_merge's spread for a tile whose longest is the
 // workgroup's: a thread that merged no pixel adds none.
 let spread=max(0.0,tile.spread+motion_distance_up_to_sign(tile.longest,motion_tile_longest));
 atomicMax(&motion_tile_spread,bitcast<u32>(spread));
 workgroupBarrier();
 if index==0u {
  textureStore(output,id.xy,vec4(motion_tile_longest,bitcast<f32>(atomicLoad(&motion_tile_spread)),0.0));
 }
}

@compute @workgroup_size(8,8,1)
fn motionblur_neighborhoodMaxVelocity(@builtin(global_invocation_id) DTid:vec3<u32>) {
 let dim=textureDimensions(output);
 if any(DTid.xy>=dim) {
  return;
 }
 var tile=motion_tile_empty();
 for (var x=-1;x<=1;x+=1) {
  for (var y=-1;y<=1;y+=1) {
   let neighbor=textureLoad(tiles,clamp(vec2<i32>(DTid.xy)+vec2(x,y),vec2(0),vec2<i32>(dim)-1),0);
   tile=motion_tile_merge(tile,neighbor.xy,neighbor.z);
  }
 }
 motion_tile_store(DTid.xy,tile);
}
