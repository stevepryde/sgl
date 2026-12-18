// Wicked Engine 4323a33, WickedEngine/wiEmittedParticle.cpp (MIT,
// LICENSE-wicked.txt). Emit then indirectly simulate into a dense next
// list. Appending a whole record keeps the committed list immutable.
struct NextParticles {
 count:atomic<u32>,
 particles:array<Particle>,
}
@group(0) @binding(0) var<uniform> params:ParticleParams;
@group(0) @binding(1) var<storage,read> live:LiveParticles;
@group(0) @binding(2) var<storage,read_write> output_particles:NextParticles;
@group(0) @binding(3) var<storage,read_write> groups:array<atomic<u32>>;
@group(0) @binding(4) var<storage,read> bursts:array<Burst>;
@group(0) @binding(5) var flow:texture_3d<f32>;
override PARTICLE_LANES:u32;

fn advection(p:vec3f)->vec3f {
 let size=textureDimensions(flow);
 let cell=min(vec3u(p/params.extent*vec3f(size)),size-1u);
 return textureLoad(flow,cell,0).xyz;
}

fn advance(p:Particle,wind:vec3f) {
 let t=params.dt;
 let age=p.age+t;
 if age>=params.lifetime { return; }
 // Exact ballistic drift, followed by exponential damping of momentum.
 let position=p.position+(p.velocity+wind+0.5*t*params.gravity)*t;
 if !all(position>=vec3f(0.)) || !all(position<=params.extent) { return; }
 let velocity=(p.velocity+t*params.gravity)*exp(-params.drag*t);
 // Emission admits at most capacity - live.count. Every old or
 // admitted particle appends at most once, so both arrays always fit.
 let slot=atomicAdd(&output_particles.count,1u);
 output_particles.particles[slot]=Particle(position,age,velocity,p.size_factor,p.position,p.brightness);
 if slot%PARTICLE_LANES==0u {
  atomicAdd(&groups[0],1u);
 }
}

// Binary search halves a u32 range each iteration. Real dispatch and
// buffer limits are smaller. Drop a birth if the range fails to converge.
const BURST_SEARCH_STEPS=32u;
fn burst_index(index:u32)->u32 {
 var lo=0u;
 var hi=params.burst_count;
 for(var step=0u;step<BURST_SEARCH_STEPS;step++){
  if lo>=hi {break;}
  let mid=lo+(hi-lo)/2u;
  if index<bursts[mid].end {
   hi=mid;
  } else {
   lo=mid+1u;
  }
 }
 return select(params.burst_count,lo,lo==hi);
}

// PCG RXS-M-XS permutation. Independent words for each component.
fn variation(word:u32)->f32 {
 let state=word*747796405u+2891336453u;
 let mixed=((state>>((state>>28u)+4u))^state)*277803737u;
 return f32((mixed>>22u)^mixed)*(2./4294967296.)-1.;
}
fn birth(index:u32,b:Burst)->Particle {
 let word=(params.seed+index)*5u;
 let noise=vec3f(variation(word),variation(word+1u),variation(word+2u));
 let scale=1.+variation(word+3u)*params.size_jitter;
 let brightness=1.+variation(word+4u)*params.brightness_jitter;
 return Particle(b.position,0.,b.velocity+noise*b.spread,scale,b.position,brightness);
}

@compute @workgroup_size(PARTICLE_LANES)
fn emit(@builtin(global_invocation_id) id:vec3u) {
 if id.x<min(params.count,arrayLength(&live.particles)-live.count) {
  let i=burst_index(id.x);
  if i<params.burst_count {advance(birth(id.x,bursts[i]),vec3f(0.));}
 }
}
@compute @workgroup_size(PARTICLE_LANES)
fn simulate(@builtin(global_invocation_id) id:vec3u) {
 if id.x<live.count {
  advance(live.particles[id.x],vec3f(0.));
 }
}
@compute @workgroup_size(PARTICLE_LANES)
fn emit_field(@builtin(global_invocation_id) id:vec3u) {
 if id.x<min(params.count,arrayLength(&live.particles)-live.count) {
  let i=burst_index(id.x);
  if i<params.burst_count {
   let b=bursts[i];
   advance(birth(id.x,b),advection(b.position));
  }
 }
}
@compute @workgroup_size(PARTICLE_LANES)
fn simulate_field(@builtin(global_invocation_id) id:vec3u) {
 if id.x<live.count {
  let p=live.particles[id.x];
  advance(p,advection(p.position));
 }
}
