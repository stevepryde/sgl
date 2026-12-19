//! Game-stepped GPU particles.
use crate::{ShaderResourceId, SpriteImageId};
use glam::Vec3;

/// How a pool composites its camera-facing particles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleBlend {
    /// Add opacity-weighted light.
    Additive,
    /// Alpha over, without sorting individual particles. Seeded emission stays
    /// repeatable, though GPU atomic compaction does not impose a fixed draw
    /// order between overlapping blended particles of different brightnesses.
    Blended,
}

/// Which image cell a particle displays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleAtlasMode {
    /// Choose one seeded cell at birth.
    RandomCell,
    /// Play once from the first cell to the last over the particle's lifetime.
    Flipbook,
}

/// Equal cells in top-left row-major order, at least one base texel per axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParticleAtlas {
    pub columns: u32,
    pub rows: u32,
    pub mode: ParticleAtlasMode,
}

/// A fixed simulation box in render space.
/// Values are finite, times in seconds and distances in metres.
#[derive(Clone, Copy, Debug)]
pub struct ParticlePool {
    /// Maximum live particles. Must be positive and fit the device.
    pub capacity: u32,
    /// Minimum and maximum corners. A centre outside the box expires.
    pub bounds: [Vec3; 2],
    /// Positive lifetime from birth, including the spawning step.
    pub lifetime: f32,
    /// Seed of the repeatable sequence of burst velocities, sizes and brightnesses.
    pub seed: u32,
    /// Constant acceleration in m/s².
    pub gravity: Vec3,
    /// Nonnegative exponential velocity damping rate per second.
    pub drag: f32,
    /// Optional registered 3D float texture covering the box. RGB adds
    /// advection in m/s, nearest cell at the start of each step.
    pub velocity_field: Option<ShaderResourceId>,
    /// Side length of a camera-facing square.
    pub size: f32,
    /// Whole sprite image, or a soft radial orb without a texture.
    pub image: Option<SpriteImageId>,
    /// Optional grid within the image.
    pub atlas: Option<ParticleAtlas>,
    /// Anticlockwise angle at birth, in radians.
    pub rotation: f32,
    /// Independent uniform ±radians at birth.
    pub rotation_jitter: f32,
    /// Signed radians per second.
    pub angular_velocity: f32,
    /// Independent uniform ±radians per second at birth.
    pub angular_velocity_jitter: f32,
    /// Optional terminal linear RGB, interpolated before brightness jitter.
    pub color_end: Option<[f32; 3]>,
    pub blend: ParticleBlend,
    /// Fractions of lifetime for smooth opacity ramps, each in 0..=1.
    /// Zero disables that ramp. Overlapping ramps multiply.
    pub fade_in: f32,
    pub fade_out: f32,
    /// Nonnegative multipliers of size at birth and expiry, interpolated linearly.
    pub size_scale: [f32; 2],
    /// Independent uniform ±fractions of size and RGB intensity in 0..=1.
    pub size_jitter: f32,
    pub brightness_jitter: f32,
    /// Nonnegative linear radiance and opacity (0..=1).
    pub color: [f32; 4],
    /// Depth separation reaching full opacity, zero for hard intersections.
    pub soft_distance: f32,
}

impl ParticlePool {
    /// White 5 cm additive soft radial orbs under Earth gravity, living
    /// one second. Fade in over the first 10% and out over the last 20%,
    /// with constant size and no jitter. No texture is allocated.
    pub fn new(capacity: u32, bounds: [Vec3; 2]) -> Self {
        Self {
            capacity,
            bounds,
            lifetime: 1.,
            seed: 0,
            gravity: -9.81 * Vec3::Y,
            drag: 0.,
            velocity_field: None,
            size: 0.05,
            image: None,
            atlas: None,
            rotation: 0.,
            rotation_jitter: 0.,
            angular_velocity: 0.,
            angular_velocity_jitter: 0.,
            color_end: None,
            blend: ParticleBlend::Additive,
            fade_in: 0.1,
            fade_out: 0.2,
            size_scale: [1.; 2],
            size_jitter: 0.,
            brightness_jitter: 0.,
            color: [1.; 4],
            soft_distance: 0.1,
        }
    }
}

/// One burst at the start of a step. The first particles fitting alongside
/// the previous live set are admitted. No backlog. Omit to just advance.
#[derive(Clone, Copy, Debug)]
pub struct ParticleBurst {
    pub count: u32,
    /// Render-space centre inside the simulation box.
    pub position: Vec3,
    /// Initial velocity in m/s.
    pub velocity: Vec3,
    /// Independent uniform variation in ±this many m/s on each axis.
    pub spread: f32,
}
