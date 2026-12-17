//! Current textured medium, after ordinary history and before its filter.
//! Reverse the stable injection groups to reuse the predecessor as scratch.
use super::{
    FroxelVolumeUniform, Layouts, VOLUMETRIC_FOG, Volumes, programs::fog_pipeline, volume_froxels,
};
use crate::scene::shader_resources::FogGroups;
use crate::shading::{
    Module,
    fog::{self, FogVolumeRecord, MAX_FIELDS},
};
use crate::view::{
    compile::{Compiled, Creator, SharedModule},
    frame::FrameContext,
};

pub(crate) static FIELDS: Module = Module {
    name: "fog_fields",
    source: sgl_post_fx::embed_wgsl!("fields.wgsl"),
    deps: &[&VOLUMETRIC_FOG],
};
pub(crate) const ENTRY: &str = "inject_fields";

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct LocalField {
    volume: FogVolumeRecord,
    first: [u32; 3],
    count: u32,
    last: [u32; 3],
    padding: u32,
    emission: [f32; 3],
    tail: u32,
}

#[cfg(test)]
pub(crate) fn mirror() -> crate::shading::layout_tests::Mirror {
    crate::shading::layout_tests::mirror!(
        "fog_fields",
        "LocalField",
        LocalField,
        [volume, first, count, last, emission]
    )
}

pub(super) struct Programs {
    pub endpoints: [wgpu::ComputePipeline; 2],
    pub injection: wgpu::ComputePipeline,
    pub integration: wgpu::ComputePipeline,
    pub layout: wgpu::BindGroupLayout,
}

fn field_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entries: [_; MAX_FIELDS + 1] = std::array::from_fn(|i| wgpu::BindGroupLayoutEntry {
        binding: i as u32,
        visibility: wgpu::ShaderStages::COMPUTE,
        count: None,
        ty: if i == 0 {
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            }
        } else {
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            }
        },
    });
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("fog fields"),
        entries: &entries,
    })
}

pub(super) fn compile<'a>(
    slot: &'a mut Compiled<Box<Programs>>,
    ctx: &FrameContext<'_>,
    layouts: &Layouts,
    shader: &SharedModule,
) -> Option<&'a Programs> {
    slot.get(ctx.compiler, "volumetric fog fields", || {
        let lit = ctx.bindings.lit.layout.clone();
        let reach = layouts.reach.clone();
        let spread = layouts.spread.clone();
        let inject = layouts.inject.clone();
        let integrate = layouts.integrate.clone();
        let shader = shader.clone();
        move |creator: &Creator<'_>| {
            let device = creator.device();
            let layout = field_layout(device);
            let fields = SharedModule::composed("fog fields", &FIELDS);
            let endpoints = crate::view::compile::Creation::array(
                [
                    (&reach, super::BOUND_COLUMNS_ENTRY),
                    (&spread, super::SPREAD_BOUNDS_ENTRY),
                ]
                .map(|(layout, entry)| {
                    fog_pipeline(
                        creator,
                        shader.get(device),
                        "fog field endpoints",
                        &[None, Some(layout)],
                        entry,
                        &[("field_endpoints", 1.)],
                    )
                }),
            );
            let injection = fog_pipeline(
                creator,
                fields.get(device),
                "fog fields",
                &[Some(&lit), Some(&inject), Some(&layout)],
                ENTRY,
                &[],
            );
            let integration = fog_pipeline(
                creator,
                shader.get(device),
                "emitting fog integration",
                &[None, Some(&integrate)],
                super::INTEGRATE_ENTRY,
                &[("fog_emission", 1.)],
            );
            injection.zip(integration).zip(endpoints).map(
                move |((injection, integration), endpoints)| {
                    Box::new(Programs {
                        endpoints,
                        injection,
                        integration,
                        layout,
                    })
                },
            )
        }
    })
    .map(|p| &**p)
}

/// A view's only field allocation and the groups holding its live inputs.
pub(super) struct Live {
    buffer: wgpu::Buffer,
    inputs: FogGroups,
    filter: Option<[wgpu::BindGroup; 2]>,
}

impl Live {
    pub fn new(device: &wgpu::Device, scene: &crate::Scene) -> Box<Self> {
        let buffer = crate::counters::buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some("fog fields"),
                size: size_of::<[LocalField; MAX_FIELDS]>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        Box::new(Self {
            buffer,
            inputs: FogGroups::new(scene),
            filter: None,
        })
    }

    pub fn bind(
        &mut self,
        ctx: &FrameContext<'_>,
        uniform: &FroxelVolumeUniform,
        layout: &wgpu::BindGroupLayout,
    ) -> wgpu::BindGroup {
        let fields = &ctx.scene.transient.fog_fields;
        let mut records = [LocalField::default(); MAX_FIELDS];
        for (record, field) in records.iter_mut().zip(fields) {
            let corners = fog::corners(&field.volume);
            let Some([first, mut last]) =
                volume_froxels::bounds(&corners, ctx.input.camera.view, uniform)
            else {
                record.first = uniform.size;
                continue;
            };
            // The integration advances centre to centre, so the next
            // step may still include the far end of this box.
            last[2] += 1;
            record.first = first;
            record.last = last;
            record.volume = FogVolumeRecord::new(&field.volume);
            record.emission = field.emission;
        }
        records[0].count = fields.len() as u32;
        crate::counters::write_buffer(
            ctx.queue,
            &self.buffer,
            0,
            bytemuck::cast_slice(&records[..fields.len()]),
        );
        self.group(ctx.device, ctx.scene, layout)
    }

    fn group(
        &mut self,
        device: &wgpu::Device,
        scene: &crate::Scene,
        layout: &wgpu::BindGroupLayout,
    ) -> wgpu::BindGroup {
        self.inputs.get(scene, |ids| {
            let entries: [_; MAX_FIELDS + 1] = std::array::from_fn(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: if i == 0 {
                    self.buffer.as_entire_binding()
                } else {
                    wgpu::BindingResource::TextureView(
                        scene.fog_texture(ids[i - 1]).expect("validated fog field"),
                    )
                },
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fog fields"),
                layout,
                entries: &entries,
            })
        })
    }

    // Filter the combined result under current bounds. The y pass is
    // unchanged and writes back into the spare volume.
    pub fn filter_x(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform: &wgpu::Buffer,
        volumes: &Volumes,
        index: usize,
    ) -> &wgpu::BindGroup {
        &self.filter.get_or_insert_with(|| {
            [0, 1].map(|i| {
                super::volumes::filter_group(
                    device,
                    layout,
                    uniform,
                    &volumes.scattering[1 - i],
                    &volumes.integrated,
                    &volumes.bounds[i],
                )
            })
        })[index]
    }
}

// Measure binding selection itself, outside command recording and driver
// uploads. The steady-state frame trace separately counts GPU creations.
#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn independent_fog_fields_allocate_nothing_after_warmup() {
    use crate::test_support;
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = crate::Scene::new(&device, &queue);
    let fields: [_; 4] = std::array::from_fn(|_| test_support::fog_field(&device, &mut scene));
    let layout = field_layout(&device);
    let mut live = Live::new(&device, &scene);
    let mut cycle = || {
        for tick in 0..12 {
            scene
                .update_fog_fields(&[fields[(tick / 2) % 2], fields[2 + (tick / 3) % 2]])
                .unwrap();
            std::hint::black_box(live.group(&device, &scene, &layout));
        }
    };
    cycle();
    assert_eq!(test_support::allocations(cycle), 0);
}
