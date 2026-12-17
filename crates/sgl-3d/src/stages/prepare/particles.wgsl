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
@group(0) @binding(4) var flow:texture_3d<f32>;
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
 output_particles.particles[slot]=Particle(position,age,velocity,p.position);
 if slot%PARTICLE_LANES==0u {
  atomicAdd(&groups[0],1u);
 }
}

fn birth(index:u32)->Particle {
 // PCG RXS-M-XS permutation, three independent input words per birth.
 let words=(params.seed+index)*3u+vec3u(0u,1u,2u);
 let state=words*747796405u+2891336453u;
 let mixed=((state>>((state>>vec3u(28u))+4u))^state)*277803737u;
 let noise=vec3f((mixed>>vec3u(22u))^mixed)*(2./4294967296.)-vec3f(1.);
 return Particle(params.position,0.,params.velocity+noise*params.spread,params.position);
}

@compute @workgroup_size(PARTICLE_LANES)
fn emit(@builtin(global_invocation_id) id:vec3u) {
 if id.x<min(params.count,arrayLength(&live.particles)-live.count) {
  advance(birth(id.x),vec3f(0.));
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
  advance(birth(id.x),advection(params.position));
 }
}
@compute @workgroup_size(PARTICLE_LANES)
fn simulate_field(@builtin(global_invocation_id) id:vec3u) {
 if id.x<live.count {
  let p=live.particles[id.x];
  advance(p,advection(p.position));
 }
}
