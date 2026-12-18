// Particle parameters and dense state (shading/particles.rs).
struct ParticleParams {
 origin:vec3f,
 size:f32,
 extent:vec3f,
 lifetime:f32,
 gravity:vec3f,
 drag:f32,
 color:vec4f,
 size_scale:vec2f,
 fade_in:f32,
 fade_out:f32,
 size_jitter:f32,
 brightness_jitter:f32,
 max_size:f32,
 dt:f32,
 count:u32,
 seed:u32,
 soft_distance:f32,
 burst_count:u32,
}
struct Burst {
 position:vec3f,
 spread:f32,
 velocity:vec3f,
 end:u32,
}
struct Particle {
 position:vec3f,
 age:f32,
 velocity:vec3f,
 size_factor:f32,
 previous:vec3f,
 brightness:f32,
}
struct LiveParticles {
 count:u32,
 particles:array<Particle>,
}
