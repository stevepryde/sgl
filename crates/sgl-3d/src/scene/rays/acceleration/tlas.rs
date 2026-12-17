//! A submitted TLAS owns its BLASes in wgpu-core. Invalidate even idle
//! views' cached groups on retirement, without keeping those views alive.
use super::allocated;
use std::sync::{Mutex, Weak};

pub(crate) trait TlasBinding: wgpu::WasmNotSendSync {
    fn forget_tlas(&self, generation: u64);
}

pub(crate) struct Tlas {
    pub raw: wgpu::Tlas,
    pub generation: u64,
    bindings: Mutex<Vec<Weak<dyn TlasBinding>>>,
}

impl Tlas {
    /// A TLAS of `capacity` instances, at least one, so wgpu builds it even
    /// when it holds none (wgpu-core 30 sizes its scratch from the capacity,
    /// `device/ray_tracing.rs` 242–255, and skips only a build with nothing at
    /// all to build, `command/ray_tracing.rs` 303–308). Bevy's flags
    /// (`binder.rs` 74–81): `PREFER_FAST_BUILD`, Wicked Engine's for a TLAS it
    /// rebuilds every frame (4323a33c `wiScene.cpp` 487), built no faster on
    /// Metal at 4,000 instances, and at 30,000 saved 5.6 ms a frame's build
    /// for 4 ms more on each million rays (D-122).
    pub fn new(device: &wgpu::Device, capacity: usize) -> Option<Self> {
        let raw = allocated(device, || {
            device.create_tlas(&wgpu::CreateTlasDescriptor {
                label: Some("scene TLAS"),
                max_instances: capacity as u32,
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            })
        })?;
        Some(Self {
            raw,
            generation: crate::scene::next_generation(),
            bindings: Mutex::default(),
        })
    }

    pub fn track(&self, binding: Weak<dyn TlasBinding>) {
        let mut bindings = self.bindings.lock().unwrap();
        bindings.retain(|b| b.strong_count() != 0 && !b.ptr_eq(&binding));
        bindings.push(binding);
    }
}

impl Drop for Tlas {
    fn drop(&mut self) {
        for binding in self
            .bindings
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter_map(Weak::upgrade)
        {
            binding.forget_tlas(self.generation);
        }
    }
}
