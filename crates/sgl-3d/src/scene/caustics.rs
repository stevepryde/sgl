//! One local basin. A view owns the projection. The scene can retire it
//! even when the game omits that view or unregisters an inactive field.
use super::{Scene, SceneError};
use crate::{MaterialId, ShaderResourceId as Id};
use glam::Vec3;
use std::sync::{Arc, Mutex, Weak};

/// A square water surface over one lit opaque or masked material.
/// Enable with [crate::settings::Settings::water_caustics].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterCaustics {
    /// A [crate::WaterField] or mip zero of a float 2D texture with the
    /// same height and negative X/Z slopes in RGB. X fastest, +Z down.
    pub field: Id,
    pub receiver: MaterialId,
    /// Minimum X and Z, Y at rest, in the current render frame.
    pub origin: Vec3,
    /// Side length in metres (0.001 to 1,000,000), matching the field.
    pub extent: f32,
    /// Positive depths below rest in metres, shallow to deep, below the
    /// troughs. Maximum 1,000,000. Leave a margin for receiver motion.
    pub depths: [f32; 2],
    /// Index in [crate::FrameInput::directional_lights].
    pub light: usize,
    /// Water index of refraction (1 to 3), normally 1.33.
    pub ior: f32,
    /// Linear RGB transmitted at attenuation_distance, as on [crate::SurfaceMaterial].
    pub attenuation_color: [f32; 3],
    /// Metres, or positive infinity for clear water.
    pub attenuation_distance: f32,
}

impl WaterCaustics {
    /// Clear water under the first light. Place and size it in render metres.
    pub fn new(
        field: Id,
        receiver: MaterialId,
        origin: Vec3,
        extent: f32,
        depths: [f32; 2],
    ) -> Self {
        Self {
            field,
            receiver,
            origin,
            extent,
            depths,
            light: 0,
            ior: 1.33,
            attenuation_color: [1.; 3],
            attenuation_distance: f32::INFINITY,
        }
    }
}

pub(crate) struct Surface<'a> {
    pub id: Id,
    pub revision: u64,
    pub size: [u32; 2],
    pub binding: wgpu::BindingResource<'a>,
}

// Raw allocations alone. The view decides when to allocate, which
// program to use and how to interpret the projected data.
pub(crate) struct Allocation {
    pub bins: wgpu::Buffer,
    pub uniform: wgpu::Buffer,
    pub volume: wgpu::TextureView,
    pub inputs: Vec<(Id, wgpu::BindGroup)>,
    pub lighting: Option<(
        Option<wgpu::TextureView>,
        Option<wgpu::Buffer>,
        wgpu::BindGroup,
    )>,
    pub attempt: u64,
    pub pending: bool,
    pub valid: bool,
}
pub(crate) type Lease = Mutex<Option<Allocation>>;

pub(crate) struct Source {
    pub config: WaterCaustics,
    pub revision: u64,
    leases: Mutex<Vec<Weak<Lease>>>,
}

impl Source {
    pub fn register(&self, lease: &Arc<Lease>) {
        self.leases.lock().unwrap().push(Arc::downgrade(lease));
    }

    fn visit(&mut self, mut f: impl FnMut(&mut Option<Allocation>)) {
        self.leases.get_mut().unwrap().retain(|weak| {
            let Some(lease) = weak.upgrade() else {
                return false;
            };
            let mut data = lease.lock().unwrap();
            f(&mut data);
            data.is_some()
        });
    }

    pub(super) fn finish(&mut self, attempt: u64) {
        self.visit(|data| {
            if let Some(a) = data {
                if a.attempt != attempt {
                    *data = None;
                } else if a.pending {
                    a.valid = true;
                    a.pending = false;
                }
            }
        });
    }

    pub(super) fn evict(&mut self, ids: &[Id]) {
        self.visit(|data| {
            if let Some(a) = data {
                a.inputs.retain(|(id, _)| !ids.contains(id));
            }
        });
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        self.visit(|data| *data = None);
    }
}

impl Scene {
    /// Replace or detach the basin. Report in-place texture edits with
    /// [Self::shader_resource_written]. A rejected edit leaves the old basin intact.
    pub fn set_water_caustics(&mut self, config: Option<WaterCaustics>) -> Result<(), SceneError> {
        let Some(c) = config else {
            self.caustics = None;
            return Ok(());
        };
        self.materials.get(c.receiver)?;
        if let Some(f) = self.water.iter().find(|f| f.ids[0] == c.field) {
            if f.extent != c.extent || c.depths[0] < f.current.area.bound {
                return Err(SceneError::InvalidShaderResource(
                    "match the water extent and start below its displacement bound",
                ));
            }
        } else {
            self.fields.water_texture(c.field)?;
        }
        let [near, far] = c.depths;
        let valid_depths =
            near.is_normal() && near > 0. && (far - near).is_normal() && near < far && far <= 1e6;
        let valid_optics = (1.0..=3.).contains(&c.ior)
            && c.attenuation_color.iter().all(|v| (0.0..=1.).contains(v))
            && c.attenuation_distance > 0.;
        if !c.origin.is_finite()
            || !(0.001..=1e6).contains(&c.extent)
            || !valid_depths
            || !valid_optics
            || c.light >= 2
        {
            return Err(SceneError::InvalidShaderResource(
                "invalid caustics bounds, light or water optics",
            ));
        }
        if let Some(source) = &mut self.caustics {
            if source.config.field != c.field {
                source.revision = super::next_generation();
            }
            source.config = c;
        } else {
            self.caustics = Some(Box::new(Source {
                config: c,
                revision: super::next_generation(),
                leases: Mutex::default(),
            }));
        }
        Ok(())
    }

    pub(crate) fn caustic_surface(&self, source: &Source) -> Surface<'_> {
        let id = source.config.field;
        if let Some(f) = self.water.iter().find(|f| f.ids[0] == id) {
            let state = &f.trial.as_ref().unwrap().state;
            return Surface {
                id: f.ids[state.surface],
                revision: state.optical_revision,
                size: [state.area.side; 2],
                binding: f.surfaces[state.surface].as_entire_binding(),
            };
        }
        let v = self.fields.water_texture(id).unwrap();
        Surface {
            id,
            revision: source.revision,
            size: [v.texture().width(), v.texture().height()],
            binding: wgpu::BindingResource::TextureView(v),
        }
    }

    pub(crate) fn caustics_attempt(&self) -> u64 {
        self.frame.open.unwrap()
    }
}
