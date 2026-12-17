//! One scene's game-stepped additive sparks.
use crate::ShaderResourceId;
use glam::Vec3;

/// A fixed simulation box in render space. Replacing it clears all particles.
/// Values are finite, times in seconds and distances in metres.
#[derive(Clone, Copy, Debug)]
pub struct ParticlePool {
    /// Maximum live particles. Must be positive and fit the device.
    pub capacity: u32,
    /// Minimum and maximum corners. A centre outside the box expires.
    pub bounds: [Vec3; 2],
    /// Positive lifetime from birth, including the spawning step.
    pub lifetime: f32,
    /// Seed of the repeatable sequence of burst velocities.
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
    /// Nonnegative linear radiance and opacity (0..=1).
    pub color: [f32; 4],
    /// Depth separation reaching full opacity, zero for hard intersections.
    pub soft_distance: f32,
}

impl ParticlePool {
    /// White 5 cm sparks under Earth gravity, living one second.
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
