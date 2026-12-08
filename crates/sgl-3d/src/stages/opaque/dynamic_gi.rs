//! The deferred dynamic GI resolve (D-169): the dynamic GI cascades'
//! irradiance once each visible opaque pixel the lit pass left it, with the
//! frame's ambient in the share they leave (dynamic_gi.wgsl), for source
//! completion to light the response the lit pass recorded with. It runs
//! after the G-buffer and lighting, over the camera's lit group 0.
use crate::shading;
use crate::timing::GpuTiming;
use crate::view::cached_group::CachedGroup;
use crate::view::compile::{Creation, Creator};
use crate::view::targets::{
    AMBIENT_VISIBILITY_FORMAT, AmbientVisibility, DYNAMIC_GI_LIGHT_FORMAT, DynamicGiLight,
    SharedTargets,
};

/// The resolve under the camera's lit group 0 of the Extended binding tier.
pub(crate) static RESOLVE: shading::Module = shading::Module {
    name: "dynamic_gi_resolve",
    source: sgl_post_fx::embed_wgsl!("dynamic_gi.wgsl"),
    deps: &[
        &shading::tiers::BIND_LIT_EXTENDED,
        &shading::DYNAMIC_GI_SAMPLE,
        &shading::ENVIRONMENT,
        &shading::PBR,
        &shading::GBUFFER,
        &shading::OCCLUSION,
    ],
};
/// The entry point its pipeline is created with.
pub(crate) const RESOLVE_ENTRY: &str = "resolve";
/// Its timing group and compile label.
const LABEL: &str = "dynamic GI resolve";

pub(crate) struct DynamicGi {
    pipeline: wgpu::ComputePipeline,
    /// A group for each half of ambient occlusion's history pair, which
    /// the frames alternate between, so neither is made again each frame.
    groups: [CachedGroup; 2],
    /// What binding 5 binds without ambient occlusion.
    unoccluded: wgpu::TextureView,
    /// The light, at the render size it was made for.
    light: Option<([u32; 2], wgpu::TextureView)>,
}

impl DynamicGi {
    /// The bindings of its own group 1.
    pub(crate) fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 6] {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let sampled = |sample_type| wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let unfilterable = sampled(wgpu::TextureSampleType::Float { filterable: false });
        [
            entry(0, sampled(wgpu::TextureSampleType::Depth)),
            entry(1, unfilterable),
            entry(2, unfilterable),
            entry(3, unfilterable),
            entry(
                4,
                wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: DYNAMIC_GI_LIGHT_FORMAT,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
            ),
            entry(5, unfilterable),
        ]
    }

    /// The resolve under the lit layout `lit`.
    pub(crate) fn new(
        creator: &Creator<'_>,
        queue: &wgpu::Queue,
        lit: &wgpu::BindGroupLayout,
    ) -> Creation<Self> {
        let device = creator.device();
        let unoccluded = crate::counters::texture_init(
            device,
            queue,
            &wgpu::TextureDescriptor {
                label: Some("dynamic GI resolve unoccluded"),
                size: wgpu::Extent3d::default(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: AMBIENT_VISIBILITY_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::bytes_of(&[1f32, 0., 0., 0.]),
        )
        .create_view(&Default::default());
        let own = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(LABEL),
            entries: &Self::layout_entries(),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(LABEL),
            bind_group_layouts: &[Some(lit), Some(&own)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(LABEL),
            source: wgpu::ShaderSource::Wgsl(shading::compose(&[&RESOLVE]).into()),
        });
        creator
            .compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(LABEL),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(RESOLVE_ENTRY),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
            .map(move |pipeline| Self {
                pipeline,
                groups: [0, 1].map(|_| CachedGroup::new(own.clone())),
                unoccluded,
                light: None,
            })
    }

    /// Lets go of the group that binds the view's targets, which its resize
    /// replaced (#1007), and of its own light.
    pub(crate) fn forget_inputs(&mut self) {
        self.groups.iter_mut().for_each(CachedGroup::forget);
        self.light = None;
    }

    /// The light the last `encode` wrote.
    pub(crate) fn light(&self) -> Option<DynamicGiLight<'_>> {
        self.light.as_ref().map(|(_, view)| DynamicGiLight { view })
    }

    /// Resolves the frame's light over `targets` at `size` under the
    /// camera's lit group 0, `lit`, gathered along the bent normals of
    /// `ambient_occlusion` where it ran.
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        (targets, size): (&SharedTargets, [u32; 2]),
        (lit, ambient_occlusion): (&wgpu::BindGroup, Option<AmbientVisibility<'_>>),
        timing: Option<&GpuTiming>,
    ) {
        let size = size.map(|side| side.max(1));
        if self.light.as_ref().is_none_or(|(made, _)| *made != size) {
            let light = crate::view::targets::target_with_usage(
                device,
                LABEL,
                size,
                DYNAMIC_GI_LIGHT_FORMAT,
                wgpu::TextureUsages::STORAGE_BINDING,
            );
            self.light = Some((size, light));
        }
        let (_, light) = self.light.as_ref().expect("made above");
        let view = wgpu::BindingResource::TextureView;
        let (half, occlusion) =
            ambient_occlusion.map_or((0, &self.unoccluded), |ao| (ao.half, ao.view));
        let group = self.groups[half].get(
            device,
            LABEL,
            &[
                (0, view(&targets.depth)),
                (1, view(&targets.normal)),
                (2, view(&targets.color)),
                (3, view(&targets.anisotropy)),
                (4, view(light)),
                (5, view(occlusion)),
            ],
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(LABEL),
            timestamp_writes: timing.and_then(|t| t.compute_pass(LABEL)),
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, lit, &[]);
        pass.set_bind_group(1, group, &[]);
        pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
    }
}
