// Velvet uses DiligentFX Hydrogent's perceptual limit (see velvet.rs).
// Selection, trace, temporal pass and resolve read it here. Composition and
// mip allocation use the Rust twin, velvet::ROUGHNESS_CUTOFF.
const ROUGHNESS_CUTOFF: f32 = 0.4;
