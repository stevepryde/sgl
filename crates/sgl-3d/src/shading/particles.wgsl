// Particle parameters and dense state (shading/particles.rs).
struct ParticleParams {
 origin:vec3f,
 size:f32,
 extent:vec3f,
 lifetime:f32,
 gravity:vec3f,
 drag:f32,
 color:vec4f,
 position:vec3f,
 spread:f32,
 velocity:vec3f,
 dt:f32,
 count:u32,
 seed:u32,
 soft_distance:f32,
}
struct Particle {
 position:vec3f,
 age:f32,
 velocity:vec3f,
 previous:vec3f,
}
struct LiveParticles {
 count:u32,
 particles:array<Particle>,
}
