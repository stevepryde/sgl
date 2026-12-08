// Screen probes: what the stage's passes share. A lattice of probes, one a
// tile of ScreenProbeParams.tile pixels, each on the opaque surface under its
// pixel, holds the radiance that reaches its point over an 8×8 equal-area
// octahedral map of world directions (basis.rs), traced through the scene's
// ray source, and its irradiance over the normals about its own in a small
// map, from which each pixel takes its light (stages/screen_probes.rs,
// D-167).
//
// Ports the screen probes of AMD FidelityFX Brixelizer GI (FidelityFX SDK
// 1.1.4, revision c6efa6bf7f2027b3ec94f28578bb5965eabb9e55,
// sdk/include/FidelityFX/gpu/brixelizergi/ffx_brixelizergi_main.h; MIT,
// Copyright (C) 2024 Advanced Micro Devices, Inc., see
// LICENSE-amd-fidelityfx.txt): the weight two surface points share light by
// (FfxBrixelizerGIWeight, screen_probe_weight here). Each pass names what
// it ports. Changed throughout: a
// probe's directions are world directions over the whole sphere, in
// Clarberg's equal-area map, where Brixelizer GI maps the hemisphere about
// the probe's normal (FfxBrixelizerGIUVToHemioct), so probes whose normals
// differ share a texel for a texel and a pixel evaluates a probe along its
// own mapped normal.

// A probe's side in texels and its texels. A tile's side in pixels is the
// frame's (ScreenProbeParams.tile).
const SCREEN_PROBE_SIDE:u32=8u;
const SCREEN_PROBE_TEXELS:u32=64u;
// The cells of a texel, a grid of SCREEN_PROBE_COSINE_SIDE a side, at
// whose centres a probe samples its normal's cosine, and all its texels'
// cells.
const SCREEN_PROBE_COSINE_SIDE:u32=4u;
const SCREEN_PROBE_COSINE_SAMPLES:u32=16u;
const SCREEN_PROBE_COSINE_DIRECTIONS:u32=1024u;
// A probe's irradiance map: SCREEN_PROBE_MAP_SIDE texels a side over the
// normals about its own. A texel's place from the middle texel is the two
// components across the probe's normal of the normals it stands for, the
// outermost SCREEN_PROBE_MAP_SINE off (a sine: 53 degrees). The middle
// texel is the probe's own normal and holds its irradiance / PI as the
// texels' cosine shares sum it; the others hold its first-order change
// (project.wgsl), a plane over the two components, which a pixel reads
// bilinearly at its own normal's, clamped to the outermost.
const SCREEN_PROBE_MAP_SIDE:u32=3u;
const SCREEN_PROBE_MAP_SINE:f32=.8;
// The pixels of its tile a probe tries before it gives the tile up
// (Brixelizer GI's max_attempts, SpawnScreenProbes).
const SCREEN_PROBE_PLACE_ATTEMPTS:u32=8u;
// The rays a probe with history keeps each frame while the frame's probes
// without take more than their share (screen_probe_rays), where the budget
// holds as many for every probe, as the tile's side makes it at the stage's
// own budget (screen_probes::tile): a probe's 32 to 40 texels over its
// horizon (whatever its normal) are then traced again within fourteen
// frames, under half the frames a pixel accumulates
// (SCREEN_PROBE_MAX_HISTORY).
const SCREEN_PROBE_LEAST_RAYS:u32=3u;
// The most texels a probe traces, whatever its normal: those over its
// horizon (screen_probe_traces), 32 to 40 of the 64.
const SCREEN_PROBE_MOST_TRACED:u32=40u;
// A probe traces the texels whose centres lie above this sine below its
// tangent plane: a texel is about 25 degrees across, so one whose centre is
// under 9 degrees below still holds directions above the plane. A texel
// holds the mean radiance of its part above the plane, weighed by the
// cosine to the probe's normal, as its ray's direction is drawn
// (trace.wgsl): the texel's share of the probe's irradiance over its normal
// is then that mean times the texel's mean cosine, whatever the texel
// holds. A ray leaves at least SCREEN_PROBE_GRAZE (a sine) above the plane,
// and a texel's centre below it stands for its mirror in the plane
// (screen_probe_seen).
const SCREEN_PROBE_HORIZON:f32=.15;
const SCREEN_PROBE_GRAZE:f32=.02;
// A probe's rays start this share of its view depth off its surface.
const SCREEN_PROBE_BIAS:f32=.001;
// Two surface points share light while one lies within this share of the
// first's view depth of the other's tangent plane, by the power of their
// normals' cosine (Brixelizer GI's FfxBrixelizerGIWeight: there a world
// distance over a cascade's voxel size, to the power of 8).
const SCREEN_PROBE_PLANE:f32=.02;
const SCREEN_PROBE_NORMAL_POWER:f32=8.;
// The least weight that counts as sharing (Brixelizer GI's 0.1 in
// ReprojectScreenProbes, of weights that fall as these do): normals
// within 47 degrees. A probe's irradiance map reaches as far
// (SCREEN_PROBE_MAP_SINE).
const SCREEN_PROBE_SHARED:f32=.05;
// A kept probe within this share of a texel's distance of the new probe
// sees the texel's surface from the same place, to a tenth of a radian of a
// texel's 0.4 or so: its texel is the new probe's texel. A kept probe
// farther off sees it under another direction: its texel goes to the texel
// the new probe sees its hit point in.
const SCREEN_PROBE_PARALLAX:f32=.1;
// The hit distance that stands for a miss: the radiance comes from
// infinitely far, so no parallax moves it. A hit's lies between
// SCREEN_PROBE_NEAR, above the 0 of a texel that holds nothing, and
// SCREEN_PROBE_FAR; one at SCREEN_PROBE_DISTANT or more is a miss's. A
// texel's radiance is a half float's at most.
const SCREEN_PROBE_SKY:f32=30000.;
const SCREEN_PROBE_NEAR:f32=.001;
const SCREEN_PROBE_FAR:f32=15000.;
const SCREEN_PROBE_DISTANT:f32=22500.;
const SCREEN_PROBE_RADIANCE_MAX:f32=65504.;
// What a texel of the filtered radiance holds in alpha where it holds
// nothing (filter.wgsl): below every share of misses, 0 to 1.
const SCREEN_PROBE_NONE:f32=-1.;
// The frames a pixel accumulates (Brixelizer GI's FfxBrixelizerGIMAX_SAMPLES
// is 64) and the relative depth its history may differ by (the ambient
// occlusion's DEPTH_THRESHOLD, AO-5).
const SCREEN_PROBE_MAX_HISTORY:f32=32.;
const SCREEN_PROBE_DEPTH_THRESHOLD:f32=.01;
// The taps of a bilinear footprint: a pixel's four probes, and a
// reprojected position's four texels.
const SCREEN_PROBE_TAPS:u32=4u;

struct ScreenProbeParams {
 // A pixel's centre and device depth to its world position: the frame's
 // jittered view-projection inverted, as the depth buffer was drawn.
 inverse_view_projection:mat4x4<f32>,
 // The render size, and the lattice's in tiles.
 size:vec2<u32>,
 tiles:vec2<u32>,
 // The lattice's offset in pixels, each below `tile`: this frame's and
 // the last's.
 lattice:vec2<u32>,
 previous_lattice:vec2<u32>,
 // The change in the antialiasing jitter, last frame's less this frame's in
 // UV, which with a pixel's motion finds it in the last frame's grid.
 jitter_delta:vec2<f32>,
 // View depth from device depth: x/(depth+y).
 depth_unpack:vec2<f32>,
 // What takes a position the last frame stored to this frame's render
 // origin.
 shift:vec3<f32>,
 // The frames since the stage's history restarted: 0 restarts it.
 run:u32,
 // The camera's position, which a probe's surface is seen from, and a
 // tile's side in pixels, 16 or more: the least that leaves every probe
 // SCREEN_PROBE_LEAST_RAYS rays of the stage's budget at the render size.
 eye:vec3<f32>,
 tile:u32,
 // This encode's number, which the trace stamps its rays with.
 serial:u32,
 // The rays a frame may trace, and its probes without and with history,
 // which the placement counts.
 budget:u32,
 fresh:u32,
 kept:u32,
}
// Each texel's SCREEN_PROBE_COSINE_SAMPLES directions (basis.rs's
// cosine_directions), over which the mean of the clamped cosine to a
// probe's normal is the texel's share of the probe's irradiance over it.
struct ScreenProbeBasis {
 directions:array<vec4<f32>,SCREEN_PROBE_COSINE_DIRECTIONS>,
}

// `value` with the sign of `sign`, a zero's positive.
fn screen_probe_copysign(value:f32,sign:f32)->f32 {
 return select(-abs(value),abs(value),sign>=0.);
}
// The direction at `e` of the square [-1, 1]²: basis.rs's `direction`.
fn screen_probe_direction(e:vec2<f32>)->vec3<f32> {
 let a=abs(e);
 let distance=1.-(a.x+a.y);
 let radius=1.-abs(distance);
 var phi=.7853981634;
 if radius>0. {
  phi=.7853981634*((a.y-a.x)/radius+1.);
 }
 let z=screen_probe_copysign(1.-radius*radius,distance);
 let sine=radius*sqrt(2.-radius*radius);
 return vec3(screen_probe_copysign(cos(phi)*sine,e.x),screen_probe_copysign(sin(phi)*sine,e.y),z);
}
// Where the unit direction `d` lies in the square: basis.rs's `square`.
fn screen_probe_square(d:vec3<f32>)->vec2<f32> {
 let a=abs(d);
 let radius=sqrt(max(1.-a.z,0.));
 let most=max(a.x,a.y);
 var phi=0.;
 if most>0. {
  phi=atan(min(a.x,a.y)/most)*.6366197724;
 }
 var uv=vec2(radius-phi*radius,phi*radius);
 if a.x<a.y {
  uv=uv.yx;
 }
 if d.z<0. {
  uv=vec2(1.)-uv.yx;
 }
 return vec2(screen_probe_copysign(uv.x,d.x),screen_probe_copysign(uv.y,d.y));
}
// The direction at `at` (0 to 1 along each side) of a probe's texel `texel`.
fn screen_probe_texel_direction(texel:vec2<u32>,at:vec2<f32>)->vec3<f32> {
 return screen_probe_direction((vec2<f32>(texel)+at)*(2./f32(SCREEN_PROBE_SIDE))-1.);
}
// The texel of a probe that holds the unit direction `d`.
fn screen_probe_texel(d:vec3<f32>)->vec2<u32> {
 let at=(screen_probe_square(d)+1.)*(f32(SCREEN_PROBE_SIDE)*.5);
 return vec2<u32>(clamp(at,vec2(0.),vec2(f32(SCREEN_PROBE_SIDE)-.5)));
}
// Whether a probe of normal `normal` traces its texel `texel`.
fn screen_probe_traces(texel:vec2<u32>,normal:vec3<f32>)->bool {
 return dot(screen_probe_texel_direction(texel,vec2(.5)),normal)>-SCREEN_PROBE_HORIZON;
}
// The direction a probe of normal `normal` traces for its texel's
// direction `direction`: itself above the probe's tangent plane, its mirror
// in the plane below it, and at least SCREEN_PROBE_GRAZE above the plane.
fn screen_probe_seen(direction:vec3<f32>,normal:vec3<f32>)->vec3<f32> {
 let above=dot(direction,normal);
 let mirrored=direction+(abs(above)-above)*normal;
 return normalize(mirrored+max(SCREEN_PROBE_GRAZE-abs(above),0.)*normal);
}
// Where tile `tile`'s texel `texel` lies in the radiance targets.
fn screen_probe_atlas(tile:vec2<u32>,texel:vec2<u32>)->vec2<u32> {
 return tile*SCREEN_PROBE_SIDE+texel;
}
// Two unit vectors across the unit `n` and each other (Duff et al.,
// "Building an Orthonormal Basis, Revisited", JCGT 6(1), 2017).
struct ScreenProbeFrame {
 x:vec3<f32>,
 y:vec3<f32>,
}
fn screen_probe_frame(n:vec3<f32>)->ScreenProbeFrame {
 let s=select(-1.,1.,n.z>=0.);
 let a=-1./(s+n.z);
 let b=n.x*n.y*a;
 return ScreenProbeFrame(vec3(1.+s*n.x*n.x*a,s*b,-s*n.x),vec3(b,s+n.y*n.y*a,-n.y));
}
// Where the unit normal `n` reads the irradiance map of tile `tile`, a
// probe of normal `normal`, in the maps' target's texels, a texel's centre
// at its index and a half: within the centres of the probe's own texels,
// so a bilinear sample there reads no other probe's.
fn screen_probe_map_at(tile:vec2<u32>,n:vec3<f32>,normal:vec3<f32>)->vec2<f32> {
 let frame=screen_probe_frame(normal);
 let across=clamp(vec2(dot(n,frame.x),dot(n,frame.y))/SCREEN_PROBE_MAP_SINE,vec2(-1.),vec2(1.));
 return vec2<f32>(tile*SCREEN_PROBE_MAP_SIDE)+(across*.5+.5)*f32(SCREEN_PROBE_MAP_SIDE-1u)+.5;
}
// The world position of pixel `pixel`'s centre at device depth `depth`.
fn screen_probe_world(pixel:vec2<u32>,depth:f32,p:ScreenProbeParams)->vec3<f32> {
 let uv=(vec2<f32>(pixel)+.5)/vec2<f32>(p.size);
 let h=p.inverse_view_projection*vec4(uv*vec2(2.,-2.)+vec2(-1.,1.),depth,1.);
 return h.xyz/h.w;
}
fn screen_probe_view_depth(depth:f32,p:ScreenProbeParams)->f32 {
 return p.depth_unpack.x/(depth+p.depth_unpack.y);
}
// The weight by which the surface point at `position`, of normal `normal`
// and view depth `depth`, shares the light of a probe at `probe` of normal
// `probe_normal`: exactly none past SCREEN_PROBE_PLANE of the point's
// tangent plane or for a normal at a right angle or more.
fn screen_probe_weight(position:vec3<f32>,normal:vec3<f32>,depth:f32,probe:vec3<f32>,probe_normal:vec3<f32>)->f32 {
 let plane=abs(dot(probe-position,normal))/(SCREEN_PROBE_PLANE*depth);
 return pow(saturate(dot(normal,probe_normal)),SCREEN_PROBE_NORMAL_POWER)*saturate(1.-plane);
}
// A bilinear footprint in a lattice: its first tap and the weights of its
// four taps, (0,0), (1,0), (0,1) and (1,1) from it.
struct ScreenProbeFootprint {
 base:vec2<i32>,
 weights:vec4<f32>,
}
const SCREEN_PROBE_TAP_OFFSETS:array<vec2<i32>,SCREEN_PROBE_TAPS> =array<vec2<i32>,SCREEN_PROBE_TAPS>(vec2(0,0),vec2(1,0),vec2(0,1),vec2(1,1));
// The pixel the lattice offset by `lattice` pixels gives tile `tile` of
// `p`'s picture: the lattice's points a tile's side apart, from the one
// before the picture to the one past it, those two brought to its border,
// so that every pixel lies between four probes.
fn screen_probe_lattice_pixel(tile:vec2<i32>,lattice:vec2<u32>,p:ScreenProbeParams)->vec2<i32> {
 return clamp((tile-1)*i32(p.tile)+vec2<i32>(lattice),vec2(0),vec2<i32>(p.size)-1);
}
// The footprint of the pixel position `pixel` (a pixel's index is its
// centre) among the probes of that lattice, by where its pixels are.
fn screen_probe_footprint(pixel:vec2<f32>,lattice:vec2<u32>,p:ScreenProbeParams)->ScreenProbeFootprint {
 let base=vec2<i32>(floor((pixel-vec2<f32>(lattice))/f32(p.tile)))+1;
 let low=vec2<f32>(screen_probe_lattice_pixel(base,lattice,p));
 let high=vec2<f32>(screen_probe_lattice_pixel(base+1,lattice,p));
 let f=saturate((pixel-low)/max(high-low,vec2(1.)));
 return ScreenProbeFootprint(base,vec4((1.-f.x)*(1.-f.y),f.x*(1.-f.y),(1.-f.x)*f.y,f.x*f.y));
}
// Where pixel `pixel`, whose G-buffer motion is `motion`, lay in the last
// frame's grid (the ambient occlusion's reprojection, AO-5).
fn screen_probe_previous_pixel(pixel:vec2<u32>,motion:vec4<f32>,p:ScreenProbeParams)->vec2<f32> {
 return vec2<f32>(pixel)+(p.jitter_delta-motion.xy)*vec2<f32>(p.size);
}
// The rays the probe of tile `tile` traces this frame, `fresh` without
// history: at most a ray a texel, the frame's together the budget at most,
// whatever the placement counted. A fresh probe traces every texel over its
// horizon (SCREEN_PROBE_MOST_TRACED at most, so it is counted no ray it
// cannot trace) where the budget holds that beside what the kept probes
// keep, SCREEN_PROBE_LEAST_RAYS each or the budget's even share where that
// is less, and else what is left of the budget over the fresh ones, never
// less than the even share's rays it can trace; the kept probes share what
// the fresh ones leave. Where every probe is fresh (after a cut) each takes
// the even share, and where the probes outnumber the rays, one ray the
// tiles whose turn it is.
fn screen_probe_rays(tile:vec2<u32>,fresh:bool,p:ScreenProbeParams)->u32 {
 let placed=p.fresh+p.kept;
 if placed==0u {
  return 0u;
 }
 let each=min(p.budget/placed,SCREEN_PROBE_TEXELS);
 if each==0u {
  let tiles=p.tiles.x*p.tiles.y;
  let period=(tiles+p.budget-1u)/max(p.budget,1u);
  return select(0u,1u,p.budget>0u && (tile.y*p.tiles.x+tile.x+p.run)%period==0u);
 }
 // No more than the budget: `each` times the probes placed is within it.
 let kept=min(each,SCREEN_PROBE_LEAST_RAYS)*p.kept;
 let whole=min((p.budget-kept)/max(p.fresh,1u),SCREEN_PROBE_MOST_TRACED);
 if fresh {
  return whole;
 }
 return min((p.budget-whole*p.fresh)/max(p.kept,1u),SCREEN_PROBE_TEXELS);
}
// A probe's header: its world position and view depth (0: the tile holds
// no probe), its normal, and whether it found no history.
struct ScreenProbe {
 position:vec3<f32>,
 depth:f32,
 normal:vec3<f32>,
 fresh:bool,
 valid:bool,
}
// Its header from its texels of the position and normal targets: xyz the
// position and w the view depth; xy the normal, octahedral as the G-buffer
// holds one, z 1 for a fresh probe, w 1 for a valid one.
fn screen_probe_unpack(position:vec4<f32>,normal:vec4<f32>)->ScreenProbe {
 return ScreenProbe(position.xyz,position.w,gbuffer_octahedral_decode(normal.xy),normal.z>0.,normal.w>0.);
}
// The accumulated state of a pixel in one word: in the top six bits its
// frame count (0 to SCREEN_PROBE_MAX_HISTORY: none, no history), which a
// reader that keeps a word's top 24 bits still holds whole, below them its
// view depth's float less its six low bits.
fn screen_probe_pack_state(depth:f32,count:f32)->u32 {
 return (u32(clamp(count,0.,SCREEN_PROBE_MAX_HISTORY))<<26u)|(bitcast<u32>(depth)>>6u);
}
fn screen_probe_state_depth(state:u32)->f32 {
 return bitcast<f32>((state&0x3ffffffu)<<6u);
}
fn screen_probe_state_count(state:u32)->f32 {
 return f32(state>>26u);
}
