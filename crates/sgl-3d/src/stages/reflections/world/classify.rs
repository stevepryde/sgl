//! The classification of the world-space reflection rays' tracing grid
//! (world_reflections_classify.wgsl; the architecture's Reflections), as
//! FidelityFX SSSR classifies its tiles: which tracing pixels trace a ray,
//! listed for the trace's indirect dispatch, and which tiles the denoiser
//! runs over, listed for its indirect dispatches.
use crate::shading;
use crate::view::cached_group::CachedGroup;
use crate::view::compile::{Creation, Creator};

/// Tracing pixels on a side of the classification's tiles, its workgroups
/// (WGSL `WORLD_TILE`).
pub(crate) const TILE: u32 = 8;
/// The trace's threads in a workgroup, and the tile list's threads, and
/// the workgroups in a row of the indirect dispatches (`WORLD_TRACE_THREADS`,
/// `WORLD_GROUP_ROW`).
pub(crate) const TRACE_THREADS: u32 = 64;
pub(crate) const GROUP_ROW: u32 = 64;

/// The denoiser's tiles over a `full`-pixel frame (WGSL
/// `world_tile_grid`): squares of `TILE` tracing pixels, covering the last
/// column or row of an odd side, which holds no tracing pixel.
pub(crate) fn tile_grid(full: [u32; 2]) -> [u32; 2] {
    full.map(|side| side.div_ceil(TILE * super::DOWNSCALE))
}

pub(crate) static CLASSIFY: shading::Module = shading::Module {
    name: "world_reflections_classify",
    source: sgl_post_fx::embed_wgsl!("world_reflections_classify.wgsl"),
    deps: &[&super::COMMON],
};
/// The entry points the classification's pipelines are created with.
pub(crate) const CLASSIFY_ENTRY: &str = "world_classify";
pub(crate) const PREPARE_TILES_ENTRY: &str = "world_prepare_tiles";
pub(crate) const PREPARE_RAYS_ENTRY: &str = "world_prepare_rays";

/// `WorldRayCount` in world_reflections_classify.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct RayCount {
    rays: u32,
    groups: [u32; 3],
    tiles: u32,
    tile_groups: [u32; 3],
    upsample_groups: [u32; 3],
}

/// `WorldTile` in world_reflections_common.wgsl. Two bits per 2×2 block.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct WorldTile {
    pub entry: u32,
    pub rays: u32,
    pub offsets: [u32; (TILE * TILE / 16) as usize],
}

/// Where the ray count's rays and the indirect arguments of the trace, of
/// the resolve and temporal pass, and of the upsample lie in it.
pub(super) const RAYS_OFFSET: wgpu::BufferAddress = std::mem::offset_of!(RayCount, rays) as u64;
pub(super) const GROUPS_OFFSET: wgpu::BufferAddress = std::mem::offset_of!(RayCount, groups) as u64;
pub(super) const TILE_GROUPS_OFFSET: wgpu::BufferAddress =
    std::mem::offset_of!(RayCount, tile_groups) as u64;
pub(super) const UPSAMPLE_GROUPS_OFFSET: wgpu::BufferAddress =
    std::mem::offset_of!(RayCount, upsample_groups) as u64;

/// The classification's outputs for a `full`-pixel frame traced over a
/// grid of `reduced` pixels: the ray list, a texel a ray, at most one a
/// tracing pixel; the rays and tiles listed with the indirect arguments;
/// each tile's ray count, receiver offsets and persistent output record; and
/// the denoiser's tile list, with a row of workgroups' room past its end.
pub(super) struct Lists {
    pub rays: wgpu::TextureView,
    pub count: wgpu::Buffer,
    pub tile_state: wgpu::Buffer,
    pub tiles: wgpu::Buffer,
    pub tile_grid: [u32; 2],
}

impl Lists {
    pub fn new(device: &wgpu::Device, full: [u32; 2], reduced: [u32; 2]) -> Self {
        let rays = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("world reflection ray list"),
                size: wgpu::Extent3d {
                    width: reduced[0],
                    height: reduced[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Uint,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let count = crate::counters::buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some("world reflection ray count"),
                size: std::mem::size_of::<RayCount>() as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        let tile_grid = tile_grid(full);
        let tile_count = u64::from(tile_grid[0] * tile_grid[1]);
        let buffer = |label, size: u64| {
            crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                },
            )
        };
        Self {
            rays,
            count,
            tile_state: buffer("world reflection tile record", tile_count * 4),
            tiles: buffer(
                "world reflection denoiser tiles",
                (tile_count + u64::from(GROUP_ROW)) * size_of::<WorldTile>() as u64,
            ),
            tile_grid,
        }
    }
}

/// The classification's pipelines and their groups.
pub(super) struct Classify {
    classify: wgpu::ComputePipeline,
    prepare_tiles: wgpu::ComputePipeline,
    prepare: wgpu::ComputePipeline,
    /// Group 0 and 3 of each.
    classify_groups: [CachedGroup; 2],
    prepare_tiles_groups: [CachedGroup; 2],
    prepare_groups: [CachedGroup; 2],
}

/// What the classification reads and writes: its group 0's targets (the
/// trace's radiance, direction and pdf, and length), list and count; its
/// group 3's receiver depth, material and F0, parameters, the
/// screen-space method's result and the surface depth.
pub(super) struct Bindings<'a> {
    pub targets: [&'a wgpu::TextureView; 3],
    pub lists: &'a Lists,
    pub depth: &'a wgpu::TextureView,
    pub material: &'a wgpu::TextureView,
    pub f0: &'a wgpu::TextureView,
    pub params: &'a wgpu::Buffer,
    pub screen_space: &'a wgpu::TextureView,
    pub surface_depth: &'a wgpu::TextureView,
}

impl Classify {
    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced (#1007); the next frame that runs it makes them
    /// again.
    pub fn forget_inputs(&mut self) {
        self.classify_groups
            .iter_mut()
            .chain(&mut self.prepare_tiles_groups)
            .chain(&mut self.prepare_groups)
            .for_each(CachedGroup::forget);
    }

    pub fn new(creator: &Creator<'_>) -> Creation<Self> {
        let shader = creator
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("world-space reflection classification"),
                source: wgpu::ShaderSource::Wgsl(shading::compose(&[&CLASSIFY]).into()),
            });
        let pipeline = |entry_point| {
            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: None,
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let groups = |pipeline: &wgpu::ComputePipeline| {
            [0, 3].map(|index| CachedGroup::new(pipeline.get_bind_group_layout(index)))
        };
        // The groups' layouts are the pipelines', so they are made once
        // those are.
        Creation::array([
            pipeline(CLASSIFY_ENTRY),
            pipeline(PREPARE_TILES_ENTRY),
            pipeline(PREPARE_RAYS_ENTRY),
        ])
        .map(move |[classify, prepare_tiles, prepare]| Self {
            classify_groups: groups(&classify),
            prepare_tiles_groups: groups(&prepare_tiles),
            prepare_groups: groups(&prepare),
            classify,
            prepare_tiles,
            prepare,
        })
    }

    /// Records the classification over `lists`' tiles into `encoder`,
    /// after clearing the count, and the denoiser's tile list: the trace
    /// and the denoise passes then dispatch over `lists.count`'s arguments,
    /// and its count is copied into the parameters (world.rs).
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        bindings: Bindings<'_>,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let view = wgpu::BindingResource::TextureView;
        let lists = bindings.lists;
        encoder.clear_buffer(&lists.count, 0, None);
        let [indirect, direction_pdf, length] = bindings.targets;
        let [classify_0, classify_3] = &mut self.classify_groups;
        let [tiles_0, tiles_3] = &mut self.prepare_tiles_groups;
        let [prepare_0, prepare_3] = &mut self.prepare_groups;
        let classify_0 = classify_0.get(
            device,
            "world reflection classification",
            &[
                (10, view(indirect)),
                (11, view(direction_pdf)),
                (12, view(length)),
                (13, view(&lists.rays)),
                (14, lists.count.as_entire_binding()),
                (17, lists.tiles.as_entire_binding()),
            ],
        );
        let classify_3 = classify_3.get(
            device,
            "world reflection classification receivers",
            &[
                (0, view(bindings.depth)),
                (2, view(bindings.material)),
                (3, view(bindings.f0)),
                (4, bindings.params.as_entire_binding()),
                (5, view(bindings.screen_space)),
                (7, view(bindings.surface_depth)),
            ],
        );
        let tiles_0 = tiles_0.get(
            device,
            "world reflection denoiser tiles",
            &[
                (14, lists.count.as_entire_binding()),
                (16, lists.tile_state.as_entire_binding()),
                (17, lists.tiles.as_entire_binding()),
            ],
        );
        let tiles_3 = tiles_3.get(
            device,
            "world reflection denoiser tiles parameters",
            &[(4, bindings.params.as_entire_binding())],
        );
        let prepare_0 = prepare_0.get(
            device,
            "world reflection ray arguments",
            &[
                (14, lists.count.as_entire_binding()),
                (17, lists.tiles.as_entire_binding()),
            ],
        );
        let prepare_3 = prepare_3.get(
            device,
            "world reflection ray arguments parameters",
            &[(4, bindings.params.as_entire_binding())],
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("world reflection classification"),
            timestamp_writes: timing.and_then(|t| t.compute_pass("world reflection classify")),
        });
        pass.set_pipeline(&self.classify);
        pass.set_bind_group(0, classify_0, &[]);
        pass.set_bind_group(3, classify_3, &[]);
        let [columns, rows] = lists.tile_grid;
        pass.dispatch_workgroups(columns, rows, 1);
        pass.set_pipeline(&self.prepare_tiles);
        pass.set_bind_group(0, tiles_0, &[]);
        pass.set_bind_group(3, tiles_3, &[]);
        pass.dispatch_workgroups((columns * rows).div_ceil(TRACE_THREADS), 1, 1);
        pass.set_pipeline(&self.prepare);
        pass.set_bind_group(0, prepare_0, &[]);
        pass.set_bind_group(3, prepare_3, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
}

/// The constants with WGSL twins.
#[cfg(test)]
pub(crate) fn constants() -> [crate::shading::layout_tests::Constant; 4] {
    use crate::shading::layout_tests::Constant;
    [
        Constant::new(
            "world_reflections_classify",
            "WORLD_DOWNSCALE",
            naga::Literal::U32(super::DOWNSCALE),
        ),
        Constant::new(
            "world_reflections_classify",
            "WORLD_TILE",
            naga::Literal::U32(TILE),
        ),
        Constant::new(
            "world_reflections_classify",
            "WORLD_TRACE_THREADS",
            naga::Literal::U32(TRACE_THREADS),
        ),
        Constant::new(
            "world_reflections_classify",
            "WORLD_GROUP_ROW",
            naga::Literal::U32(GROUP_ROW),
        ),
    ]
}

/// Storage layouts shared with the classification shader.
#[cfg(test)]
pub(crate) fn mirrors() -> [crate::shading::layout_tests::Mirror; 2] {
    [
        crate::shading::layout_tests::mirror!(
            "world_reflections_classify",
            "WorldRayCount",
            RayCount,
            [rays, groups, tiles, tile_groups, upsample_groups]
        ),
        crate::shading::layout_tests::mirror!(
            "world_reflections_classify",
            "WorldTile",
            WorldTile,
            [entry, rays, offsets]
        ),
    ]
}
