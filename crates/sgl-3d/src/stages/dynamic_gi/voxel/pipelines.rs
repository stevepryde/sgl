//! All kernels compile as one stage job. Mip views and bind groups
//! depend on the grid, so only their layouts belong to the job.
use crate::shading::{self, Module};
use crate::view::cached_group::CachedGroup;
use crate::view::compile::{Compiled, Compiler, Creation, Creator};
use wgpu::{BindingType as Ty, BufferBindingType as Buffer};

static COMMON: Module = Module {
    name: "voxel_common",
    source: sgl_post_fx::embed_wgsl!("common.wgsl"),
    deps: &[&shading::DYNAMIC_GI],
};
pub(crate) static CULL: Module = Module {
    name: "voxel_sections",
    source: sgl_post_fx::embed_wgsl!("sections.wgsl"),
    deps: &[&COMMON, &shading::SCENE_RAYS_PREDICATE],
};
pub(crate) static VOXELIZE: Module = Module {
    name: "voxelize",
    source: sgl_post_fx::embed_wgsl!("voxelize.wgsl"),
    deps: &[&COMMON, &shading::SCENE_RAYS_PREDICATE],
};
pub(crate) static RESOLVE: Module = Module {
    name: "voxel_resolve",
    source: sgl_post_fx::embed_wgsl!("resolve.wgsl"),
    deps: &[&COMMON],
};
pub(crate) static FILTER: Module = Module {
    name: "voxel_filter",
    source: sgl_post_fx::embed_wgsl!("filter.wgsl"),
    deps: &[&shading::DYNAMIC_GI],
};

static MATERIAL: Module = Module {
    name: "voxel_material",
    source: sgl_post_fx::embed_wgsl!("material.wgsl"),
    deps: &[&shading::BIND_LIT, &shading::DECALS],
};
pub(crate) static DIRECT: Module = Module {
    name: "voxel_direct",
    source: sgl_post_fx::embed_wgsl!("direct.wgsl"),
    deps: &[
        &shading::BIND_LIT,
        &shading::ENVIRONMENT,
        &shading::LIGHT_GRID,
        &shading::VOXEL_CONES,
        &shading::LIGHT_REACH,
        &shading::LIGHT_COOKIE,
        &shading::RECT_LIGHT,
        &MATERIAL,
        &shading::SHADOW_SAMPLING,
    ],
};
pub(crate) static PROPAGATE: Module = Module {
    name: "voxel_propagate",
    source: sgl_post_fx::embed_wgsl!("propagate.wgsl"),
    deps: &[&MATERIAL, &shading::VOXEL_CONES],
};
pub(crate) const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub(crate) const CULL_ENTRY: &str = "cull_sections";
pub(crate) const BUILD: &str = "voxelize";
pub(crate) const BUILD_LARGE: &str = "voxelize_large";
pub(crate) const RESOLVE_ENTRY: &str = "resolve";
pub(crate) const PUBLISH: &str = "publish";
pub(crate) const REDUCE: &str = "reduce";

pub(crate) struct Pipelines {
    pub direct_inputs: CachedGroup,
    pub gather_inputs: CachedGroup,
    pub reset_section: wgpu::ComputePipeline,
    pub prepare_tri: wgpu::ComputePipeline,
    pub prepare_large: wgpu::ComputePipeline,
    pub reset: wgpu::ComputePipeline,
    pub direct: wgpu::ComputePipeline,
    pub propagate: wgpu::ComputePipeline,
    pub injection: wgpu::BindGroupLayout,
    pub gather: wgpu::BindGroupLayout,
    pub cull_layout: wgpu::BindGroupLayout,
    pub cull: wgpu::ComputePipeline,
    pub dispatch_layout: wgpu::BindGroupLayout,
    pub lists: wgpu::BindGroupLayout,
    pub build: wgpu::ComputePipeline,
    pub build_large: wgpu::ComputePipeline,
    pub resolve: wgpu::ComputePipeline,
    pub scan: wgpu::BindGroupLayout,
    pub relight_scan: wgpu::BindGroupLayout,
    pub compact: wgpu::ComputePipeline,
    pub compact_relight: wgpu::ComputePipeline,
    pub publish_direct_layout: wgpu::BindGroupLayout,
    pub publish_direct: wgpu::ComputePipeline,
    pub publish: wgpu::ComputePipeline,
    pub mask: wgpu::ComputePipeline,
    pub reduce: wgpu::ComputePipeline,
    pub structure: wgpu::BindGroupLayout,
    pub base: wgpu::BindGroupLayout,
    pub mip: wgpu::BindGroupLayout,
}
impl Pipelines {
    pub fn get<'a>(slot: &'a mut Compiled<Self>, compiler: &Compiler) -> Option<&'a mut Self> {
        slot.get(compiler, "voxel GI", || Self::compile)
    }
    fn compile(creator: &Creator<'_>) -> Creation<Self> {
        let device = creator.device();
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            ty,
            visibility: wgpu::ShaderStages::COMPUTE,
            count: None,
        };
        let buffer = |binding, ty, has_dynamic_offset| {
            entry(
                binding,
                Ty::Buffer {
                    ty,
                    has_dynamic_offset,
                    min_binding_size: None,
                },
            )
        };
        let uniform = buffer(0, Buffer::Uniform, false);
        let storage = |binding, read_only| buffer(binding, Buffer::Storage { read_only }, false);
        let output = entry(
            2,
            Ty::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: FORMAT,
                view_dimension: wgpu::TextureViewDimension::D3,
            },
        );
        let input = entry(
            3,
            Ty::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
        );
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let structure = layout(
            "voxel structure",
            &[
                uniform,
                buffer(1, Buffer::Storage { read_only: true }, true),
                storage(2, false),
                storage(4, true),
                storage(6, false),
                storage(7, false),
            ],
        );
        // Group 1 has three compute-visible storage bindings. Each
        // scene pass adds at most five, fitting WebGPU's 8-storage floor.
        let scene = shading::bind::scene(device);
        let maps = shading::bind::ray_maps::layout(device);
        let cull_layout = layout(
            "voxel sections",
            &[
                uniform,
                buffer(1, Buffer::Storage { read_only: true }, true),
                storage(4, true),
                storage(6, false),
            ],
        );
        let dispatch_layout = layout(
            "voxel dispatch",
            &[
                uniform,
                buffer(1, Buffer::Storage { read_only: true }, true),
                storage(3, false),
                storage(6, false),
                storage(7, false),
                storage(9, false),
            ],
        );
        let lists = layout(
            "voxel resolve",
            &[
                uniform,
                buffer(1, Buffer::Storage { read_only: true }, true),
                storage(2, false),
                storage(3, false),
                storage(5, false),
                storage(8, false),
            ],
        );
        let scan = layout(
            "GI occupied faces",
            &[
                uniform,
                storage(6, true),
                storage(4, false),
                storage(5, false),
            ],
        );
        let relight_scan = layout(
            "GI relight faces",
            &[
                uniform,
                storage(6, true),
                storage(4, false),
                storage(5, false),
                storage(8, true),
            ],
        );
        let base = layout("voxel publication", &[uniform, storage(1, true), output]);
        let publish_direct_layout = layout(
            "voxel direct publication",
            &[uniform, storage(1, true), output, storage(7, true)],
        );
        let mip = layout("voxel reduction", &[output, input]);
        let direct_inputs = shading::bind::voxel_inputs(device, true);
        let gather_inputs = shading::bind::voxel_inputs(device, false);
        let injection = layout(
            "voxel direct",
            &[
                storage(1, true),
                storage(2, false),
                input,
                storage(4, true),
                storage(5, true),
            ],
        );
        let gather = layout(
            "voxel propagation",
            &[storage(1, true), output, input, storage(4, true)],
        );
        let module = |root: &'static Module| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(root.name),
                source: wgpu::ShaderSource::Wgsl(
                    shading::compose_trace(
                        &[root],
                        maps.is_some() && std::ptr::eq(root, &VOXELIZE),
                    )
                    .into(),
                ),
            })
        };
        let filter = module(&FILTER);
        let pipeline = |entry_point, group: &wgpu::BindGroupLayout, module: &wgpu::ShaderModule| {
            let groups = if matches!(entry_point, "direct" | "propagate") {
                [
                    Some(if entry_point == "direct" {
                        &direct_inputs
                    } else {
                        &gather_inputs
                    }),
                    Some(group),
                    None,
                ]
            } else {
                [Some(group), Some(&scene), maps.as_ref()]
            };
            let count = match entry_point {
                CULL_ENTRY | "direct" | "propagate" => 2,
                BUILD | BUILD_LARGE => 2 + usize::from(maps.is_some()),
                _ => 1,
            };
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry_point),
                bind_group_layouts: &groups[..count],
                immediate_size: 0,
            });
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&layout),
                module,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: if matches!(entry_point, BUILD | BUILD_LARGE) {
                        &[("ray_hdr_enabled", 1.)]
                    } else {
                        &[]
                    },
                    ..Default::default()
                },
                cache: None,
            })
        };
        let resolve_module = module(&RESOLVE);
        let voxelize = module(&VOXELIZE);
        let kernels = Creation::array([
            pipeline(CULL_ENTRY, &cull_layout, &module(&CULL)),
            pipeline(BUILD, &structure, &voxelize),
            pipeline(BUILD_LARGE, &structure, &voxelize),
            pipeline(RESOLVE_ENTRY, &lists, &resolve_module),
            pipeline("reset_section_jobs", &dispatch_layout, &resolve_module),
            pipeline("prepare_tri_dispatch", &dispatch_layout, &resolve_module),
            pipeline("prepare_large_dispatch", &dispatch_layout, &resolve_module),
            pipeline("reset_jobs", &dispatch_layout, &resolve_module),
            pipeline("compact", &scan, &filter),
            pipeline("compact_relight", &relight_scan, &filter),
            pipeline("publish_direct", &publish_direct_layout, &filter),
            pipeline(PUBLISH, &base, &filter),
            pipeline("macro_mask", &mip, &filter),
            pipeline(REDUCE, &mip, &filter),
            pipeline("direct", &injection, &module(&DIRECT)),
            pipeline("propagate", &gather, &module(&PROPAGATE)),
        ]);
        kernels.map(move |all| {
            let [
                cull,
                build,
                build_large,
                resolve,
                reset_section,
                prepare_tri,
                prepare_large,
                reset,
                compact,
                compact_relight,
                publish_direct,
                publish,
                mask,
                reduce,
                direct,
                propagate,
            ] = all;
            Self {
                reset_section,
                prepare_tri,
                prepare_large,
                reset,
                direct_inputs: CachedGroup::new(direct_inputs),
                gather_inputs: CachedGroup::new(gather_inputs),
                mask,
                direct,
                propagate,
                injection,
                gather,
                cull_layout,
                cull,
                dispatch_layout,
                lists,
                build,
                build_large,
                resolve,
                scan,
                relight_scan,
                compact,
                compact_relight,
                publish_direct_layout,
                publish_direct,
                publish,
                reduce,
                structure,
                base,
                mip,
            }
        })
    }
}
