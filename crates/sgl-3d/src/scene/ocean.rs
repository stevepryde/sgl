//! Primary-view sampling footprint and two surface slots. Only finish
//! moves the committed pointer, including on transition to the flat slot.
use super::{Scene, SceneError};
use crate::{
    Camera, Ocean, ShaderResourceId as Id,
    content::ocean::{BAND_BYTES, HEADER_BYTES, Header, MAX_BANDS, MODES, Spectrum},
    counters,
    settings::OceanQuality,
};
use glam::DVec3;
use wgpu::BufferUsages as Usage;

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Snapshot {
    pub sea: Ocean,
    pub bands: usize,
    eye: DVec3,
    pixel: f32,
    perspective: bool,
}

impl Snapshot {
    pub fn new(
        sea: Ocean,
        level: OceanQuality,
        (camera, size): (&Camera, [u32; 2]),
        origin: DVec3,
    ) -> Option<Self> {
        let bands = match level {
            OceanQuality::Off => return None,
            OceanQuality::Low => 2,
            OceanQuality::Medium => 3,
            OceanQuality::High => MAX_BANDS,
        };
        let perspective = crate::frame_input::is_perspective(camera.projection);
        let mut pixel = (2. / (size[1] as f32 * camera.projection.y_axis.y.abs()))
            .max(2. / (size[0] as f32 * camera.projection.x_axis.x.abs()));
        if !perspective {
            // All orthographic rays have the same incidence on the rest plane.
            pixel /= camera.view.y_axis.z.abs().max(f32::EPSILON);
        }
        Some(Self {
            sea,
            bands,
            eye: origin + camera.eye.as_dvec3(),
            pixel,
            perspective,
        })
    }

    // Both stored poses have already moved into this render frame. Reduce
    // in f64 before converting to f32, including after a long voyage.
    fn header(self, origin: DVec3) -> Header {
        let wrap = |x: f64| x.rem_euclid(self.sea.extent.into()) as f32;
        let eye = (self.eye - origin).as_vec3();
        Header {
            tile: [
                wrap(origin.x),
                wrap(origin.z),
                self.sea.extent,
                self.sea.displacement_bound(),
            ],
            eye: [eye.x, eye.y, eye.z, self.pixel],
            options: [
                self.bands as u32,
                self.sea.foam.into(),
                self.perspective.into(),
                0,
            ],
        }
    }
}

pub(crate) struct Storage {
    headers: [Option<Header>; 2],
    pub modes: wgpu::Buffer,
    pub scratch: wgpu::Buffer,
    pub surfaces: [wgpu::Buffer; 2],
    pub groups: Option<(wgpu::BindGroupLayout, [wgpu::BindGroup; 2])>,
}

impl Storage {
    fn new(device: &wgpu::Device) -> Self {
        let buffer = |label, size, extra| {
            counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size: size as u64,
                    usage: Usage::STORAGE | extra,
                    mapped_at_creation: false,
                },
            )
        };
        let bytes = MAX_BANDS * BAND_BYTES;
        Self {
            headers: [None; 2],
            modes: buffer(
                "ocean modes",
                MAX_BANDS * MODES * MODES * 16,
                Usage::COPY_DST,
            ),
            scratch: buffer("ocean rows", bytes, Usage::empty()),
            surfaces: std::array::from_fn(|_| {
                buffer(
                    "ocean surface",
                    bytes + HEADER_BYTES,
                    Usage::COPY_DST | Usage::COPY_SRC,
                )
            }),
            groups: None,
        }
    }
}

pub(crate) struct Field {
    // Public identity doubles as the disabled, flat slot. No allocation.
    pub ids: [Id; 3],
    pub sea: Ocean,
    pub spectrum: Spectrum,
    pub gpu: Option<Storage>,
    pub committed: Option<Snapshot>,
    pub current: usize,
    pub trial: Option<Snapshot>,
    pub selected: Option<Snapshot>,
}

impl Field {
    pub fn target(&self) -> usize {
        if self.trial.is_none() {
            0
        } else if self.committed == self.trial {
            self.current
        } else if self.current == 1 {
            2
        } else {
            1
        }
    }
    pub fn upload(&mut self, queue: &wgpu::Queue, origin: DVec3) {
        let slots = [(self.current, self.committed), (self.target(), self.trial)];
        let Some(gpu) = &mut self.gpu else { return };
        for (index, snapshot) in slots {
            let Some(s) = snapshot else { continue };
            let header = s.header(origin);
            let cached = &mut gpu.headers[index - 1];
            if *cached != Some(header) {
                counters::write_buffer(
                    queue,
                    &gpu.surfaces[index - 1],
                    0,
                    bytemuck::bytes_of(&header),
                );
                *cached = Some(header);
            }
        }
    }
    #[cfg(any(test, feature = "diagnostics"))]
    pub(super) fn bytes(&self) -> u64 {
        self.gpu.as_ref().map_or(0, |g| {
            g.modes.size()
                + g.scratch.size()
                + g.surfaces.iter().map(wgpu::Buffer::size).sum::<u64>()
        })
    }
}

impl Scene {
    /// Register a periodic sea. An enabled frame or probe allocates its GPU storage.
    pub fn add_ocean(&mut self, sea: Ocean) -> Result<Id, SceneError> {
        validate(sea)?;
        let ids = std::array::from_fn(|_| self.fields.add_ocean());
        self.oceans.push(Field {
            ids,
            sea,
            spectrum: Default::default(),
            gpu: None,
            committed: None,
            current: 0,
            trial: None,
            selected: None,
        });
        Ok(ids[0])
    }

    /// Replace the sea state and absolute time for the next render or probe capture.
    pub fn set_ocean(&mut self, id: Id, sea: Ocean) -> Result<(), SceneError> {
        validate(sea)?;
        if let Some(m) = self.water_medium.filter(|m| m.ocean == Some(id)) {
            m.validate_bound(
                self.material(m.surface)?,
                m.waves(self).map_or(0., |w| w.current.area.bound) + sea.displacement_bound(),
            )?;
        }
        let f = self
            .oceans
            .iter_mut()
            .find(|f| f.ids[0] == id)
            .ok_or(SceneError::UnknownShaderResource)?;
        f.sea = sea;
        Ok(())
    }

    pub(crate) fn prepare_oceans(
        &mut self,
        device: &wgpu::Device,
        level: OceanQuality,
        view: (&Camera, [u32; 2]),
    ) {
        for f in &mut self.oceans {
            f.trial = Snapshot::new(f.sea, level, view, self.origin);
            if f.trial.is_some() && f.gpu.is_none() {
                let gpu = Storage::new(device);
                for (&id, b) in f.ids[1..].iter().zip(&gpu.surfaces) {
                    self.fields.set_ocean(id, Some(b.clone()));
                }
                f.gpu = Some(gpu);
            }
        }
        self.select_ocean_inputs(true);
    }

    pub(super) fn finish_oceans(&mut self) {
        for f in &mut self.oceans {
            f.current = f.target();
            f.committed = f.trial.take();
            if f.current == 0 && f.gpu.take().is_some() {
                for &id in &f.ids[1..] {
                    self.fields.set_ocean(id, None);
                    self.shaders.for_inputs(|i| i.evict(id));
                    for e in self
                        .hdr_effects
                        .modules_mut()
                        .chain(self.glow_shaders.modules_mut())
                    {
                        if let Some(i) = &mut e.inputs {
                            i.evict(id);
                        }
                    }
                }
            }
        }
    }
}

fn validate(sea: Ocean) -> Result<(), SceneError> {
    if !sea.valid() {
        return Err(SceneError::InvalidShaderResource(
            "invalid ocean height, wind, extent or time",
        ));
    }
    Ok(())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn active_flat_hdr_input_releases_replaced_object_storage() {
    use crate::{InstanceState, Mobility, ShaderSource, test_support};
    let Some((instance, device, queue)) = test_support::counted_device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let (asset, _) = test_support::add_static(&device, &queue, &mut scene, test_support::cube());
    let id = scene.add_ocean(Ocean::default()).unwrap();
    let effect = scene
        .add_hdr_effect(
            ShaderSource {
                label: "off sea".into(),
                wgsl: "struct EffectParams { unused:vec4f }
        fn hdr_effect(c:vec3f,ctx:EffectContext,p:EffectParams)->vec3f {
            return c+shader_input_0(vec3f(),0.).displacement;
        }"
                .into(),
            }
            .with_resources([id]),
        )
        .unwrap();
    let held = || {
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let report = instance.generate_report().unwrap();
        let hub = report.hub_report();
        (hub.buffers.num_allocated, hub.bind_groups.num_allocated)
    };
    let apply = |scene: &mut Scene| {
        let attempt = scene.begin_frame(&device, &queue);
        scene.prepare_effect_inputs(effect, attempt);
        let inputs = scene
            .hdr_effects
            .get(effect)
            .unwrap()
            .inputs
            .as_deref()
            .unwrap();
        std::hint::black_box(scene.input_group(inputs, false));
        scene.finish_frame(attempt);
    };
    let size = scene.instances.objects.buffer().size();
    apply(&mut scene);
    let (buffers, groups) = held();
    scene
        .add_instance(
            &device,
            &queue,
            InstanceState::new(asset.model),
            Mobility::Static,
        )
        .unwrap();
    assert!(scene.instances.objects.buffer().size() > size);
    // The old group is itself a strong owner of the borrowed allocation.
    assert_eq!(held(), (buffers, groups - 1));
    apply(&mut scene);
    assert_eq!(held(), (buffers, groups));
}
