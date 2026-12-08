// The transmission copy (stages/transparent/transmission.rs): the composed
// frame copied into its first level, a texel a texel, then each further
// level from the level above it, bilinearly at its texel centres, a 2x2 box
// where the level above is twice its size, as three.js r185's WebGPU
// backend builds a texture's mipmaps
// (src/renderers/webgpu/utils/WebGPUTexturePassUtils.js 49-120, 317-333;
// commit 2431a09f, MIT, see stages/post/smaa/LICENSE-three.txt). The first
// level is drawn with the full-screen triangle (fullscreen_vs) and reads
// the composed frame through finite_scene_color (shading/scene_color.wgsl),
// so every level is finite: a texel of +infinity would filter into infinity
// or NaN down the chain and make NaN of the light a transmissive surface
// blends into the frame.
//
// Changed (D-174): three.js draws each further level in a render pass of
// its own. Here one compute pass builds them, a dispatch writing up to four
// levels (WebGPU's default of four storage textures a stage), the first
// sampled and the rest reduced in workgroup memory as AMD's single-pass
// downsampler reduces its tiles (FidelityFX SDK d7531ae,
// sdk/include/FidelityFX/gpu/spd/ffx_spd.h, SpdDownsample; MIT, see
// src/LICENSE-amd-spd.txt): a tile of the dispatch's first level, then its
// 2x2 means, level by level. A level joins the dispatch of the level above
// only where that level's sides are both even, where the 2x2 mean is the
// bilinear tap exactly and no tap crosses a tile; an odd side starts
// another dispatch, which samples the level above as three.js does
// (`transmission.rs`, `Levels::new`). A level the dispatch does not write
// binds a 1x1 stand-in of its own, which takes the stores.
@group(0) @binding(0) var source:texture_2d<f32>;
@group(0) @binding(1) var source_sampler:sampler;
@group(0) @binding(2) var level_a:texture_storage_2d<rgba16float,write>;
@group(0) @binding(3) var level_b:texture_storage_2d<rgba16float,write>;
@group(0) @binding(4) var level_c:texture_storage_2d<rgba16float,write>;
@group(0) @binding(5) var level_d:texture_storage_2d<rgba16float,write>;

// The first level: `source` is the composed frame.
@fragment fn transmission_copy_fs(@builtin(position) position:vec4<f32>)->@location(0) vec4<f32> {
 return finite_scene_color(textureLoad(source,vec2<i32>(position.xy),0));
}

// A workgroup's tile of a dispatch's first level, a side: TRANSMISSION_TILE.
const TRANSMISSION_TILE:u32=8u;
// The tile, and its 2x2 means twice over.
var<workgroup> tile_8:array<array<vec4<f32>,8>,8>;
var<workgroup> tile_4:array<array<vec4<f32>,4>,4>;
var<workgroup> tile_2:array<array<vec4<f32>,2>,2>;

fn mean_of_8(p:vec2<u32>)->vec4<f32> {
 let q=p*2u;
 return (tile_8[q.x][q.y]+tile_8[q.x+1u][q.y]+tile_8[q.x][q.y+1u]+tile_8[q.x+1u][q.y+1u])*.25;
}
fn mean_of_4(p:vec2<u32>)->vec4<f32> {
 let q=p*2u;
 return (tile_4[q.x][q.y]+tile_4[q.x+1u][q.y]+tile_4[q.x][q.y+1u]+tile_4[q.x+1u][q.y+1u])*.25;
}
fn mean_of_2()->vec4<f32> {
 return (tile_2[0][0]+tile_2[1][0]+tile_2[0][1]+tile_2[1][1])*.25;
}

// A dispatch: `source` is the level above level_a, which an invocation
// samples at its texel's centre, a workgroup 8x8 texels of level_a;
// level_b, level_c and level_d are the tile's means.
@compute @workgroup_size(8,8,1)
fn transmission_downsample_cs(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) local:vec3<u32>) {
 let size=textureDimensions(level_a);
 let at=group.xy*TRANSMISSION_TILE+local.xy;
 let color=textureSampleLevel(source,source_sampler,(vec2<f32>(at)+vec2(.5))/vec2<f32>(size),0.);
 tile_8[local.x][local.y]=color;
 if all(at<size) {
  textureStore(level_a,at,color);
 }
 workgroupBarrier();
 if all(local.xy<vec2(4u)) {
  let value=mean_of_8(local.xy);
  tile_4[local.x][local.y]=value;
  let texel=group.xy*4u+local.xy;
  if all(texel<textureDimensions(level_b)) {
   textureStore(level_b,texel,value);
  }
 }
 workgroupBarrier();
 if all(local.xy<vec2(2u)) {
  let value=mean_of_4(local.xy);
  tile_2[local.x][local.y]=value;
  let texel=group.xy*2u+local.xy;
  if all(texel<textureDimensions(level_c)) {
   textureStore(level_c,texel,value);
  }
 }
 workgroupBarrier();
 if all(local.xy==vec2(0u)) && all(group.xy<textureDimensions(level_d)) {
  textureStore(level_d,group.xy,mean_of_2());
 }
}
