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
 appearance:u32,
}
struct LiveParticles {
 count:u32,
 particles:array<Particle>,
}

struct ParticleAppearance {
 rotation:f32,
 rotation_jitter:f32,
 angular_velocity:f32,
 angular_velocity_jitter:f32,
 color_end:vec3f,
 atlas_mode:u32,
 columns:u32,
 rows:u32,
}

const RANDOM_CELL=1u;

// PCG RXS-M-XS. Preserve the five original inputs per birth.
fn particle_random(word:u32)->u32 {
 let state=word*747796405u+2891336453u;
 let mixed=((state>>((state>>28u)+4u))^state)*277803737u;
 return (mixed>>22u)^mixed;
}
fn variation(word:u32)->f32 {
 return f32(particle_random(word))*(2./4294967296.)-1.;
}
fn particle_words(birth_word:u32)->u32 {
 return birth_word*5u;
}
fn particle_brightness(birth_word:u32,jitter:f32)->f32 {
 return 1.+variation(particle_words(birth_word)+4u)*jitter;
}
