// Photon scattering, Ray Tracing Gems II ch. 30 §30.3 (technique only).
// Scatter to horizontal slices in basin space instead of tracing scene
// hits. Every ray spends at most its share, even at a many-to-one fold.
@group(0) @binding(0) var<uniform> pool:WaterProjection;
@group(0) @binding(1) var<storage,read_write> flux:array<atomic<u32>>;
@group(0) @binding(2) var focused:texture_storage_3d<rgba16float,write>;
@group(0) @binding(3) var<storage,read> cells:array<vec4f>;
@group(0) @binding(4) var authored:texture_2d<f32>;

// Seven is the largest whole projected-area ratio safe at High.
// A ray contributes to any bin at most once, with transmission and
// overlap <= 1: 192² * 4 * 7 * 4096 = 4,227,858,432 < 2^32.
const MAX_FLUX:f32=7.;
const QUANTA:f32=4096.;
fn bin(cell:vec3u)->u32 {
 return ((cell.z*pool.side+cell.y)*pool.side+cell.x)*3u;
}
fn deposit(cell:vec2i,layer:u32,energy:vec3f) {
 if any(cell<vec2i(0)) || any(cell>=vec2i(i32(pool.side))) {
  return;
 }
 let i=bin(vec3u(vec2u(cell),layer));
 let e=vec3u(round(energy*QUANTA));
 atomicAdd(&flux[i],e.x);
 atomicAdd(&flux[i+1u],e.y);
 atomicAdd(&flux[i+2u],e.z);
}
fn clean(v:vec4f)->vec3f {
 if !all_finite(vec4f(v.xyz,0.)) {
  return vec3f(0.);
 }
 // Even a vertical cliff and a malformed height must project finitely.
 return clamp(v.xyz,vec3f(-1e6),vec3f(1e6));
}
fn project(id:vec3u,p:vec2f,a:vec3f,b:vec3f,c:vec3f,d:vec3f) {
 let t=fract(p);
 let wave=mix(mix(a,b,t.x),mix(c,d,t.x),t.y);
 let depth=mix(pool.depths.x,pool.depths.y,f32(id.z)/f32(pool.layers-1u));
 let height=depth+wave.x;
 if pool.ior==1. {
  // Straight light, no focusing or surface reflection. Approximate the
  // absorbing column by the local height along the incident direction.
  deposit(vec2i(id.xy/2u),id.z,volumeAttenuation(clamp(height/max(pool.toward.y,1e-30),0.,1e8),pool.absorption));
  return;
 }
 let normal=normalize(vec3f(wave.y,1.,wave.z));
 let cosine=dot(normal,pool.toward);
 let ray=refract(-pool.toward,normal,transmission_eta(pool.ior));
 if cosine<=0. || ray.y>=-1e-5 || height<=0. {
  return;
 }
 let distance=height/(-ray.y);
 let start=(vec2f(id.xy)+0.5)*0.5;
 let hit=start+ray.xz*(distance/pool.extent*f32(pool.side))-0.5;
 // Each ray covers a translated half-texel square. Its overlap with
 // the next texel starts 1/4 cell before the dividing line and ends
 // 1/4 cell past it. Clip deposits, never snap the centre to a wall.
 if any(hit<vec2f(-0.75)) || any(hit>=vec2f(f32(pool.side)-0.25)) {
  return;
 }
 let base=vec2i(floor(hit));
 let w=clamp(2.*fract(hit)-0.5,vec2f(0.),vec2f(1.));
 // Divide projected area by the horizontal cell's projected area.
 let incident=min(cosine/max(normal.y*pool.toward.y,1e-30),MAX_FLUX);
 let thru=1.-pbr_fresnel_schlick(cosine,vec3f(pool.f0),1.).x;
 // Clamp the path before multiplying by an opaque-channel coefficient.
 let energy=incident*thru*volumeAttenuation(min(distance,1e8),pool.absorption);
 deposit(base,id.z,energy*(1.-w.x)*(1.-w.y));
 deposit(base+vec2i(1,0),id.z,energy*w.x*(1.-w.y));
 deposit(base+vec2i(0,1),id.z,energy*(1.-w.x)*w.y);
 deposit(base+vec2i(1),id.z,energy*w.x*w.y);
}
fn position(id:vec3u)->vec2f {
 let uv=(vec2f(id.xy)+0.5)/(2.*f32(pool.side));
 return clamp(uv*vec2f(pool.size)-0.5,vec2f(0.),vec2f(pool.size-1u));
}
fn cell(p:vec2u)->vec3f {
 return clean(cells[p.y*pool.size.x+p.x]);
}
fn texel(p:vec2u)->vec3f {
 return clean(textureLoad(authored,p,0));
}
@compute @workgroup_size(8,8)
fn simulate(@builtin(global_invocation_id) id:vec3u) {
 let p=position(id);
 let lo=vec2u(p);
 let hi=min(lo+1u,pool.size-1u);
 project(id,p,cell(lo),cell(vec2u(hi.x,lo.y)),cell(vec2u(lo.x,hi.y)),cell(hi));
}
@compute @workgroup_size(8,8)
fn authored_field(@builtin(global_invocation_id) id:vec3u) {
 let p=position(id);
 let lo=vec2u(p);
 let hi=min(lo+1u,pool.size-1u);
 project(id,p,texel(lo),texel(vec2u(hi.x,lo.y)),texel(vec2u(lo.x,hi.y)),texel(hi));
}
@compute @workgroup_size(8,8)
fn resolve(@builtin(global_invocation_id) id:vec3u) {
 let i=bin(id);
 let rgb=vec3f(vec3u(atomicLoad(&flux[i]),atomicLoad(&flux[i+1u]),atomicLoad(&flux[i+2u])))/(4.*QUANTA);
 // Unit slope through 4x, asymptote at 8x. Preserve chromaticity.
 let peak=max(rgb.r,max(rgb.g,rgb.b));
 let extra=max(peak-4.,0.);
 let scale=(4.+4.*extra/(4.+extra))/max(4.,peak);
 textureStore(focused,id,vec4f(rgb*scale,1.));
}
