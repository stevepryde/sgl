//! Directional Phillips spectrum adapted from Wicked Engine 4323a33,
//! WickedEngine/wiOcean.cpp (MIT, ../LICENSE-wicked.txt). SI units,
//! disjoint frequency rings and deterministic travelling modes. Normalise
//! the realised field to Hs = 4 sigma, independent of tile resolution.
use glam::Vec2;
use std::f64::consts::TAU;

/// A world-anchored sea. X and Z are the horizontal axes, Y is up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ocean {
    /// Significant wave height in metres (0..=100).
    pub height: f32,
    /// Wind towards X,Z in m/s (speed 1..=100).
    pub wind: Vec2,
    /// Longest tile side in metres (16..=4096). Detail repeats inside it.
    pub extent: f32,
    /// Explicit instant in seconds (|seconds| <= 1e12), independent of view clocks.
    pub seconds: f64,
    /// Publish whitecap coverage alongside folding.
    pub foam: bool,
}

impl Default for Ocean {
    fn default() -> Self {
        Self {
            height: 1.5,
            wind: Vec2::new(10., 4.),
            extent: 256.,
            seconds: 0.,
            foam: false,
        }
    }
}

impl Ocean {
    /// Maximum length of a sampled displacement. Add any local wake bound.
    pub fn displacement_bound(self) -> f32 {
        2. * self.height
    }

    pub(crate) fn valid(self) -> bool {
        (0.0..=100.).contains(&self.height)
            && (1.0..=100.).contains(&self.wind.length())
            && (16.0..=4096.).contains(&self.extent)
            && self.seconds.abs() <= 1e12
    }
}

pub(crate) const MAX_BANDS: usize = 4;
pub(crate) const BAND_RATIO: usize = 4;
// All wavelengths get at least eight spatial samples on the FFT grid.
pub(crate) const MODES: usize = 16;
pub(crate) const SIDE: usize = 64;

/// Sampling metadata at the start of each GPU surface.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Header {
    pub tile: [f32; 4],
    pub eye: [f32; 4],
    pub options: [u32; 4],
}
pub(crate) const HEADER_BYTES: usize = size_of::<Header>();
pub(crate) const CELL_BYTES: usize = size_of::<[[f32; 4]; 2]>();
pub(crate) const BAND_BYTES: usize = SIDE * SIDE * CELL_BYTES;
pub(crate) const MIN_BINDING: u64 = (HEADER_BYTES + CELL_BYTES) as u64;

#[derive(Clone, Copy, Default)]
struct Mode {
    index: usize,
    wave: Vec2,
    amplitude: f64,
    omega: f64,
    phase: f64,
}

#[derive(Default)]
pub(crate) struct Spectrum {
    sea: Option<Ocean>,
    modes: Vec<Mode>,
    data: Vec<[f32; 4]>,
}

impl Spectrum {
    fn rebuild(&mut self, sea: Ocean, bands: usize) {
        self.modes.clear();
        self.modes.reserve(MAX_BANDS * MODES * MODES / 2);
        let mut seed = 1u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (f64::from(seed) + 0.5) / 4294967296.
        };
        let wind = sea.wind.as_dvec2();
        let length = wind.length_squared() / 9.81;
        let mut peak = f64::NEG_INFINITY;
        // Find the log peak and energy over exactly the modes this quality
        // renders. The global peak can lie hundreds of e-folds beyond them.
        for band in 0..bands {
            let step = TAU * BAND_RATIO.pow(band as u32) as f64 / sea.extent as f64;
            let radius = (MODES / 2) as i32;
            // One representative per conjugate pair. Orient it downwind.
            for z in 0..radius {
                for x in 1 - radius..radius {
                    let r2 = x * x + z * z;
                    if (z == 0 && x <= 0)
                        || r2 >= radius * radius
                        || (band > 0 && r2 < (radius / BAND_RATIO as i32).pow(2))
                    {
                        continue;
                    }
                    let k = glam::dvec2(x as f64, z as f64) * step;
                    let k2 = k.length_squared();
                    let along = k.dot(wind.normalize());
                    let gaussian = (-2. * random().ln()).sqrt();
                    let phase = random() * TAU;
                    if along == 0. {
                        continue;
                    }
                    // Log weights keep the short tail normalisable even
                    // when wind and tile scale put the peak out of range.
                    let log = (step * along.abs() * gaussian).ln()
                        - 1.5 * k2.ln()
                        - 0.5 * (1. / (length * length * k2) + k2 * (length / 1000.).powi(2));
                    peak = peak.max(log);
                    let sign = if along < 0. { -1 } else { 1 };
                    let coord = |v: i32| (v * sign).rem_euclid(MODES as i32) as usize;
                    self.modes.push(Mode {
                        index: (band * MODES + coord(z)) * MODES + coord(x),
                        wave: (k * sign as f64).as_vec2(),
                        amplitude: log,
                        omega: (9.81 * k.length()).sqrt(),
                        phase,
                    });
                }
            }
        }
        let mut energy = 0.;
        for m in &mut self.modes {
            m.amplitude = (m.amplitude - peak).exp();
            energy += m.amplitude * m.amplitude * 0.5;
        }
        for m in &mut self.modes {
            m.amplitude *= sea.height as f64 / (4. * energy.sqrt());
        }
        self.data
            .reserve(MAX_BANDS * MODES * MODES - self.data.len());
        self.data.resize(bands * MODES * MODES, [0.; 4]);
        self.data.fill([0.; 4]);
        self.sea = Some(sea);
    }

    pub fn at(&mut self, sea: Ocean, bands: usize) -> &[[f32; 4]] {
        if self.data.len() != bands * MODES * MODES
            || self.sea.is_none_or(|s| {
                s.height != sea.height || s.wind != sea.wind || s.extent != sea.extent
            })
        {
            self.rebuild(sea, bands);
        }
        let data = &mut self.data;
        for m in &self.modes {
            let (sin, cos) = (m.phase - m.omega * sea.seconds).sin_cos();
            data[m.index] = [
                (cos * m.amplitude) as f32,
                (sin * m.amplitude) as f32,
                m.wave.x,
                m.wave.y,
            ];
        }
        data
    }
}

impl Ocean {
    /// Stitched horizontal patches centred on the model origin. Each mesh
    /// can be culled independently when placed as a separate model. Pass
    /// uv.x as the spacing to shader_vertex_N. Use translation-only poses.
    /// Radius is 256 times the repeat length. Off yields no geometry.
    pub fn patches(
        self,
        material: crate::MaterialId,
        quality: crate::settings::OceanQuality,
    ) -> impl Iterator<Item = crate::ModelMesh> {
        use crate::settings::OceanQuality::*;
        let cells = match quality {
            Off => 0,
            Low => 8,
            Medium => 16,
            High => 32,
        };
        (0..14).flat_map(move |ring| {
            let side = self.extent / 64. * (1 << ring) as f32;
            (0..16).filter_map(move |index| {
                let x = index % 4 - 2;
                let z = index / 4 - 2;
                if cells == 0 || (ring != 0 && (-1..=0).contains(&x) && (-1..=0).contains(&z)) {
                    return None;
                }
                Some(patch(material, side, cells, x, z))
            })
        })
    }
}

fn patch(material: crate::MaterialId, side: f32, n: i32, x: i32, z: i32) -> crate::ModelMesh {
    let step = side / n as f32;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let a = x * n + i;
            let b = z * n + j;
            // Interpolate the footprint to twice the interval at the
            // outer edge, matching the neighbouring ring exactly.
            let interval = step * (a.abs().max(b.abs()) as f32 / n as f32).max(1.);
            vertices.push(crate::asset::Vertex {
                position: [step * a as f32, 0., step * b as f32],
                normal: [0., 1., 0.],
                tangent: [1., 0., 0., 1.],
                uv: [interval, 0.],
                uv1: [0.; 2],
                color: [1.; 4],
            });
        }
    }
    // Snap odd outer vertices to the preceding even one so every edge
    // segment is shared with exactly one coarser triangle.
    let vertex = |mut i: i32, mut j: i32| {
        if (x * n + i).abs() == 2 * n {
            j &= !1;
        }
        if (z * n + j).abs() == 2 * n {
            i &= !1;
        }
        (j * (n + 1) + i) as u32
    };
    for j in 0..n {
        for i in 0..n {
            let a = vertex(i, j);
            let b = vertex(i + 1, j);
            let c = vertex(i, j + 1);
            let d = vertex(i + 1, j + 1);
            for tri in [[a, c, b], [b, c, d]] {
                if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
                    indices.extend(tri);
                }
            }
        }
    }
    crate::ModelMesh {
        vertices,
        indices,
        material,
        deformation: Default::default(),
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn changing_wind_and_time_reuses_spectrum_storage() {
    let mut spectrum = Spectrum::default();
    let mut sample = |wind, seconds| {
        std::hint::black_box(spectrum.at(
            Ocean {
                wind,
                seconds,
                ..Ocean::default()
            },
            MAX_BANDS,
        ));
    };
    sample(Vec2::X, 0.);
    assert_eq!(
        crate::test_support::allocations(|| {
            sample(Vec2::new(3., 7.), 10.);
            sample(Vec2::new(3., 7.), 11.);
        }),
        0
    );
}
