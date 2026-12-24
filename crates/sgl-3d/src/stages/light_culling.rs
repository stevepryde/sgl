//! Light culling: fills the camera's tiles (`view::clusters`), each with
//! the candidates prepare listed that reach its frustum and, of those, the
//! ones that reach its opaque pixels' depths, in one compute pass over the
//! camera's depth: a port of Wicked Engine's tiled light culling
//! (`light_culling.wgsl`, which states where it differs). The renderer runs
//! it once the opaque stage's depth part has left the depth complete, before
//! the lighting part; in the opaque stage's two-pass form, whose G-buffer
//! pass applies the decals before the depth is complete, while a decal
//! reaches the camera's frustum (`Clusters::has_decals`) it first runs
//! before the G-buffer pass over a depth of the sky alone, which leaves
//! every tile its frustum list.
//!
//! Reads: the camera's view uniform, its depth (complete), the scene's light
//! and decal records, and the candidates in its clusters.
//! Writes: the tiles of the camera's clusters, and its allocator.
//! Honours: nothing; it runs while the camera has a candidate.
//! Timing groups: `light culling`, and `light culling before geometry`.
use crate::shading;
use crate::view::cached_group::CachedGroup;
use crate::view::compile::{Compiled, Creator};
use crate::view::frame::FrameContext;

/// The pass's shader.
pub(crate) static LIGHT_CULLING: shading::Module = shading::Module {
    name: "light_culling",
    source: sgl_post_fx::embed_wgsl!("light_culling.wgsl"),
    deps: &[
        &shading::UNIFORMS,
        &shading::VIEW_DEPTH,
        &shading::LIGHT_RECORDS,
        &shading::DECAL_RECORDS,
        &shading::CLUSTERS,
    ],
};
/// The entry point its pipeline is created with.
pub(crate) const ENTRY: &str = "cull";

/// Which depth a pass culls the tiles over.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CullDepth {
    /// The camera's opaque depth, complete.
    Opaque,
    /// None yet: every tile is the sky's, and keeps its frustum list.
    Sky,
}

/// The light culling stage.
pub(crate) struct LightCulling {
    pipeline_layout: wgpu::PipelineLayout,
    pipeline: Compiled<wgpu::ComputePipeline>,
    /// The tiles' items placed so far in a pass, cleared before each.
    allocated: wgpu::Buffer,
    /// A depth target of one texel, the sky, which `CullDepth::Sky` binds.
    sky: wgpu::TextureView,
    /// The groups over the camera's depth and over `sky`.
    groups: [CachedGroup; 2],
}

impl LightCulling {
    pub fn new(device: &wgpu::Device) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let buffer = |binding, ty| {
            entry(
                binding,
                wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            )
        };
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("light culling"),
            entries: &[
                buffer(0, wgpu::BufferBindingType::Uniform),
                entry(
                    1,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                buffer(2, read),
                buffer(3, read),
                buffer(4, write),
                buffer(5, write),
            ],
        });
        // Its one texel is cleared to 0, the sky's reversed-Z depth.
        let sky = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("light culling sky depth"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: shading::gbuffer::DEPTH,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Self {
            pipeline_layout: device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("light culling"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            }),
            pipeline: Compiled::default(),
            allocated: crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("light culling allocator"),
                    size: 4,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            ),
            sky: sky.create_view(&Default::default()),
            groups: [CachedGroup::new(layout.clone()), CachedGroup::new(layout)],
        }
    }

    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced (#1007); the next frame that runs it makes them
    /// again.
    pub fn forget_inputs(&mut self) {
        for group in &mut self.groups {
            group.forget();
        }
    }

    /// Fills the camera's tiles over `depth`, while prepare listed a
    /// candidate for them.
    pub fn encode(&mut self, ctx: &mut FrameContext<'_>, depth: CullDepth) {
        let Some(tiles) = ctx.views.clusters.tile_layout() else {
            return;
        };
        let pipeline = self.pipeline.get(ctx.compiler, "light culling", || {
            let layout = self.pipeline_layout.clone();
            move |creator: &Creator<'_>| {
                let shader = creator
                    .device()
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some(LIGHT_CULLING.name),
                        source: wgpu::ShaderSource::Wgsl(
                            shading::compose(&[&LIGHT_CULLING]).into(),
                        ),
                    });
                creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("light culling"),
                    layout: Some(&layout),
                    module: &shader,
                    entry_point: Some(ENTRY),
                    compilation_options: Default::default(),
                    cache: None,
                })
            }
        });
        let Some(pipeline) = pipeline else {
            return;
        };
        let (group, view, name) = match depth {
            CullDepth::Opaque => (&mut self.groups[0], &ctx.targets.depth, "light culling"),
            CullDepth::Sky => (
                &mut self.groups[1],
                &self.sky,
                "light culling before geometry",
            ),
        };
        let group = group.get(
            ctx.device,
            "light culling",
            &[
                (0, ctx.views.camera.buffer.as_entire_binding()),
                (1, wgpu::BindingResource::TextureView(view)),
                (2, ctx.scene.lights.buffer().as_entire_binding()),
                (3, ctx.scene.decals.buffer().as_entire_binding()),
                (4, ctx.views.clusters.buffer().as_entire_binding()),
                (5, self.allocated.as_entire_binding()),
            ],
        );
        ctx.encoder.clear_buffer(&self.allocated, 0, None);
        let mut pass = ctx
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(name),
                timestamp_writes: ctx.timing.and_then(|t| t.compute_pass(name)),
            });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(tiles.tiles[0], tiles.tiles[1], 1);
    }
}
