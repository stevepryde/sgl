//! Group-0 layouts, one per bind module (bind_*.wgsl), group 1's,
//! group 2's (with its binding tiers),
//! the blended pipelines' group 3
//! and the GPU-built cascades' casters' group 3, and the binding numbers
//! they and the groups built for them use. The layout test checks every number
//! against naga's binding of the WGSL variable it is named after.

/// Bindings in bind_lit.wgsl, bind_unlit.wgsl and bind_shadow.wgsl.
pub(crate) mod group0 {
    pub(crate) const VIEW: u32 = 0;
    pub(crate) const FRAME: u32 = 1;
    pub(crate) const SHADOW_SAMPLER: u32 = 2;
    pub(crate) const BACKDROP_MAP: u32 = 3;
    pub(crate) const ENVIRONMENT_MAP: u32 = 5;
    pub(crate) const ENVIRONMENT_SAMPLER: u32 = 7;
    pub(crate) const LIGHTS: u32 = 10;
    pub(crate) const CLUSTERS: u32 = 11;
    pub(crate) const BAKED: u32 = 12;
    pub(crate) const COLLECTION: u32 = 13;
    pub(crate) const LOCAL_SHADOW_ATLAS: u32 = 15;
    pub(crate) const LOCAL_SHADOWS: u32 = 16;
    pub(crate) const DIRECTIONAL_SHADOW_MAP: u32 = 17;
    pub(crate) const LINEAR_SAMPLER: u32 = 20;
    pub(crate) const LOOKUP_TABLES: u32 = 22;
    pub(crate) const DECAL_ATLAS: u32 = 23;
    pub(crate) const DECAL_SAMPLER: u32 = 24;
    pub(crate) const DECALS: u32 = 25;
    pub(crate) const FOG_VOLUME: u32 = 27;
    pub(crate) const FOG_SAMPLER: u32 = 28;
    pub(crate) const BASIN: u32 = 31;
    pub(crate) const WATER_SPAN: u32 = 32;
    pub(crate) const LIGHT_GRID: u32 = 30;
    pub(crate) const DYNAMIC_GI_ATLAS: u32 = 29;
}

/// Group 1's bindings, as bind_scene.wgsl and scene_rays.wgsl declare them.
pub(crate) mod group1 {
    pub(crate) const OBJECTS: u32 = 0;
    pub(crate) const SCENE_SOURCE: u32 = 1;
    pub(crate) const SCENE_INSTANCES: u32 = 2;
    /// The instances' shader data (shader_inputs_bound.wgsl), which only a
    /// game's shader's programs read, in their vertex stage.
    pub(crate) const OBJECT_SHADER_DATA: u32 = 3;
}

/// Group 2's bindings and their tiers, the maps a material fills them with,
/// and its layout.
pub(crate) mod group2;
pub(crate) use group2::{BindingTier, material};

/// Native group 2 of the tracing passes. wgpu charges samplers against
/// both array limits. Reserve one colour/data pair per registry slot and
/// cap the padded table at 4096 descriptors even on million-entry heaps.
pub(crate) mod ray_maps {
    pub const FEATURES: wgpu::Features = wgpu::Features::TEXTURE_BINDING_ARRAY
        .union(wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
    pub const VIEWS: u32 = 0;
    pub const SAMPLERS: u32 = 1;
    pub const SAMPLER_COUNT: u32 = 2 * 3 * 3;
    pub const MAX_VIEWS: u32 = 4096;

    pub fn capacity(features: wgpu::Features, limits: &wgpu::Limits) -> u32 {
        if cfg!(target_arch = "wasm32")
            || !features.contains(FEATURES)
            || limits.max_binding_array_sampler_elements_per_shader_stage < SAMPLER_COUNT
        {
            return 0;
        }
        limits
            .max_binding_array_elements_per_shader_stage
            .saturating_sub(SAMPLER_COUNT)
            .min(MAX_VIEWS)
            / 2
    }

    pub fn layout(device: &wgpu::Device) -> Option<wgpu::BindGroupLayout> {
        let slots = capacity(device.features(), &device.limits());
        (slots != 0).then(|| {
            let entry = |binding, ty, count| wgpu::BindGroupLayoutEntry {
                binding,
                ty,
                visibility: wgpu::ShaderStages::COMPUTE,
                count: std::num::NonZeroU32::new(count),
            };
            super::layout(
                device,
                "ray material maps",
                &[
                    entry(
                        VIEWS,
                        wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        slots * 2,
                    ),
                    entry(
                        SAMPLERS,
                        wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        SAMPLER_COUNT,
                    ),
                ],
            )
        })
    }
}

/// The scene's TLAS, which each tracing pass binds in its own group 3, as
/// scene_rays_hardware.wgsl declares it.
pub(crate) mod hardware {
    pub(crate) const SCENE_TLAS: u32 = 16;
}

/// The entry a tracing pass's group 3 binds the scene's TLAS at
/// (`hardware::SCENE_TLAS`), which its compute stage reads: every pass that
/// traces is a compute pass.
pub(crate) fn tlas_entry() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: hardware::SCENE_TLAS,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::AccelerationStructure {
            vertex_return: false,
        },
        count: None,
    }
}

/// The GPU-built directional cascades' casters' group 3, as
/// bind_caster_positions.wgsl declares it.
pub(crate) mod caster {
    pub(crate) const POSITIONS: u32 = 0;
}

/// The blended pipelines' group 3, as bind_blended.wgsl and
/// bind_blended_extended.wgsl declare it, and the binding tier each takes.
pub(crate) mod blended {
    use super::BindingTier;

    pub(crate) const REFLECTIONS: u32 = 0;
    pub(crate) const SURFACE_DEPTH: u32 = 1;
    pub(crate) const TRACE: u32 = 2;
    pub(crate) const TRANSMISSION: u32 = 3;
    pub(crate) const SCENE_DEPTH: u32 = 4;
    /// The transparent stage's volume layers (`stages::transparent::volumes`).
    pub(crate) const VOLUME_ENTRY: u32 = 5;
    pub(crate) const VOLUME_EXIT: u32 = 6;
    pub(crate) const VOLUME_SECOND_EXIT: u32 = 7;

    /// The least binding tier that binds `binding`, the one declaration of
    /// each one's: the transparent stage's copy of the composed frame, below
    /// which transmitted light is blended through unrefracted, and the
    /// opaque depth and volume layers a game's shader reads
    /// (shader_scene_depth.wgsl), below which it reads none, are
    /// `Extended`'s alone.
    pub(crate) fn tier(binding: u32) -> BindingTier {
        match binding {
            TRANSMISSION | SCENE_DEPTH | VOLUME_ENTRY | VOLUME_EXIT | VOLUME_SECOND_EXIT => {
                BindingTier::Extended
            }
            _ => BindingTier::Basic,
        }
    }
}

/// The opaque stage's lighting pass's group 3 while ray-traced shadows run,
/// as bind_shadow_mask.wgsl declares it: numbers clear of the blended
/// group 3's, which the same program declares.
pub(crate) mod shadow_mask {
    pub(crate) const MASK: u32 = 8;
    pub(crate) const SLOTS: u32 = 9;
}

/// The opaque stage's lighting pass's group 3 while contact shadows run, as
/// bind_contact_shadow.wgsl declares it: a number clear of the blended
/// group 3's, which the same program declares, and the shadow mask's.
pub(crate) mod contact_shadow {
    pub(crate) const MASK: u32 = 12;
}

/// The screen-space method's cutoff and fade the blended draw composes its
/// result with, and whether the transmission copy and the volume layers
/// hold the frame; matches `BlendedTrace` in bind_blended.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct BlendedTrace {
    /// Perceptual roughness at which the method traces no lobe; 0 composes
    /// nothing.
    pub cutoff: f32,
    /// The width of its fade below the cutoff.
    pub fade: f32,
    /// 1 where the transmission copy holds this frame's composed frame.
    pub transmission: u32,
    /// 1 where the volume layers hold this frame's.
    pub volumes: u32,
}

use group0::*;

fn uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture(
    binding: u32,
    sample_type: wgpu::TextureSampleType,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        },
        count: None,
    }
}

fn storage(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// The frame's environment: its panorama, PMREM atlas and sampler.
fn environment() -> [wgpu::BindGroupLayoutEntry; 3] {
    let filterable = wgpu::TextureSampleType::Float { filterable: true };
    [
        texture(BACKDROP_MAP, filterable, wgpu::TextureViewDimension::D2),
        texture(
            ENVIRONMENT_MAP,
            filterable,
            wgpu::TextureViewDimension::D2Array,
        ),
        wgpu::BindGroupLayoutEntry {
            binding: ENVIRONMENT_SAMPLER,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
    ]
}

/// Every group-0 binding of lit and unlit views; each layout takes a subset.
fn entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let filterable = wgpu::TextureSampleType::Float { filterable: true };
    uniform_entries()
        .into_iter()
        .chain([wgpu::BindGroupLayoutEntry {
            binding: SHADOW_SAMPLER,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
            count: None,
        }])
        .chain(environment())
        .chain([
            texture(
                LOOKUP_TABLES,
                filterable,
                wgpu::TextureViewDimension::D2Array,
            ),
            storage(LIGHTS),
            storage(CLUSTERS),
            storage(DECALS),
            texture(DECAL_ATLAS, filterable, wgpu::TextureViewDimension::D2),
            wgpu::BindGroupLayoutEntry {
                binding: DECAL_SAMPLER,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            texture(BAKED, filterable, wgpu::TextureViewDimension::CubeArray),
            storage(COLLECTION),
            texture(
                LOCAL_SHADOW_ATLAS,
                wgpu::TextureSampleType::Depth,
                wgpu::TextureViewDimension::D2Array,
            ),
            storage(LOCAL_SHADOWS),
            texture(
                DIRECTIONAL_SHADOW_MAP,
                wgpu::TextureSampleType::Depth,
                wgpu::TextureViewDimension::D2Array,
            ),
            wgpu::BindGroupLayoutEntry {
                binding: LINEAR_SAMPLER,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            texture(LIGHT_GRID, filterable, wgpu::TextureViewDimension::D3),
            texture(DYNAMIC_GI_ATLAS, filterable, wgpu::TextureViewDimension::D3),
        ])
        .map(|mut entry| {
            entry.visibility |= wgpu::ShaderStages::COMPUTE;
            entry
        })
        .chain(fog())
        .collect()
}

/// The frame's fog volume and its sampler, which draws sample. Fragment
/// stages alone see them, so a compute pipeline over group 0, the fog's own
/// among them, counts neither.
fn fog() -> [wgpu::BindGroupLayoutEntry; 2] {
    [
        texture(
            FOG_VOLUME,
            wgpu::TextureSampleType::Float { filterable: true },
            wgpu::TextureViewDimension::D3,
        ),
        wgpu::BindGroupLayoutEntry {
            binding: FOG_SAMPLER,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
    ]
}

/// World-space voxel producers never read camera, shadow or environment textures.
pub(crate) fn voxel_inputs(device: &wgpu::Device, direct: bool) -> wgpu::BindGroupLayout {
    let mut inputs = entries();
    inputs.retain(|e| {
        matches!(
            e.binding,
            FRAME | CLUSTERS | DECALS | DECAL_ATLAS | DECAL_SAMPLER | LINEAR_SAMPLER
        ) || (direct
            && matches!(
                e.binding,
                LIGHTS | LOOKUP_TABLES | ENVIRONMENT_SAMPLER | LIGHT_GRID
            ))
    });
    layout(device, "voxel lighting inputs", &inputs)
}

/// Both tiers bind the same lit resources.
pub(crate) fn lit_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    entries()
        .into_iter()
        .filter(|entry| entry.binding != BACKDROP_MAP)
        .collect()
}

/// bind_unlit.wgsl's entries.
pub(crate) fn unlit_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    entries()
        .into_iter()
        .filter(|entry| {
            matches!(
                entry.binding,
                VIEW | FRAME
                    | BACKDROP_MAP
                    | ENVIRONMENT_MAP
                    | ENVIRONMENT_SAMPLER
                    | FOG_VOLUME
                    | FOG_SAMPLER
            )
        })
        .collect()
}

fn layout(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

/// Lit group 0's layout and the device tier used by material and blended groups.
#[derive(Clone)]
pub(crate) struct LitLayout {
    pub layout: wgpu::BindGroupLayout,
    pub tier: BindingTier,
}

/// bind_lit.wgsl.
pub(crate) fn lit(device: &wgpu::Device, tier: BindingTier) -> LitLayout {
    LitLayout {
        layout: layout(device, "lit frame", &lit_entries()),
        tier,
    }
}

pub(crate) const WATER_SPAN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;

pub(crate) fn water_frame_entries(lit: bool) -> Vec<wgpu::BindGroupLayoutEntry> {
    let mut entries = if lit { lit_entries() } else { unlit_entries() };
    entries.extend([
        uniform(BASIN),
        // Integer pixel loads only. Keep Basic's last sampled slot
        // available to the material's fragment shader.
        wgpu::BindGroupLayoutEntry {
            binding: WATER_SPAN,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::ReadOnly,
                format: WATER_SPAN_FORMAT,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        },
    ]);
    entries
}

pub(crate) fn water_frame(device: &wgpu::Device, lit: bool) -> wgpu::BindGroupLayout {
    layout(device, "water frame", &water_frame_entries(lit))
}

/// bind_unlit.wgsl.
pub(crate) fn unlit(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    layout(device, "sky and transient frame", &unlit_entries())
}

/// The view and frame uniforms, bind_shadow.wgsl's entries.
pub(crate) fn uniform_entries() -> [wgpu::BindGroupLayoutEntry; 2] {
    [uniform(VIEW), uniform(FRAME)]
}

/// bind_shadow.wgsl.
pub(crate) fn shadow(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    layout(device, "shadow frame", &uniform_entries())
}

/// The view and frame buffers.
pub(crate) fn uniforms<'a>(
    view: &'a wgpu::Buffer,
    frame: &'a wgpu::Buffer,
) -> [wgpu::BindGroupEntry<'a>; 2] {
    [
        wgpu::BindGroupEntry {
            binding: VIEW,
            resource: view.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: FRAME,
            resource: frame.as_entire_binding(),
        },
    ]
}

/// Group 1, the scene: bind_scene.wgsl's object records (`scene::objects`),
/// then scene_rays.wgsl's source and instance buffers, then
/// shader_inputs_bound.wgsl's instance shader data.
pub(crate) fn scene(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    layout(device, "scene objects and rays", &scene_entries())
}

/// Geometry and ray queries share object records and the scene source.
/// Only fragment and compute queries need the ray entries and portable
/// BVHs. Vertex-only shader data keeps lit fragments at S3D-1's limit.
pub(crate) fn scene_entries() -> [wgpu::BindGroupLayoutEntry; 4] {
    let storage = |binding, visibility| wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let rays = wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE;
    [
        storage(group1::OBJECTS, rays),
        storage(group1::SCENE_SOURCE, rays),
        storage(
            group1::SCENE_INSTANCES,
            wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
        ),
        storage(group1::OBJECT_SHADER_DATA, wgpu::ShaderStages::VERTEX),
    ]
}

/// The GPU-built directional cascades' casters' group 3:
/// bind_caster_positions.wgsl's positions slab (`scene::geometry`), which
/// their vertex stage reads.
pub(crate) fn caster_positions(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    layout(device, "caster positions", &caster_positions_entries())
}

/// Group 3's entries for the GPU-built cascades' casters.
pub(crate) fn caster_positions_entries() -> [wgpu::BindGroupLayoutEntry; 1] {
    [wgpu::BindGroupLayoutEntry {
        binding: caster::POSITIONS,
        visibility: wgpu::ShaderStages::VERTEX,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }]
}

/// The blended pipelines' group 3 on a device of `tier`: bind_blended.wgsl's
/// screen-space method's result, surface depth and trace, and on
/// `Extended` bind_blended_extended.wgsl's transmission copy, opaque depth
/// and volume layers.
pub(crate) fn blended(device: &wgpu::Device, tier: BindingTier) -> wgpu::BindGroupLayout {
    layout(device, "blended reflections", &blended_entries(tier))
}

/// Group 3's entries for the blended pipelines on a device of `tier`
/// (`blended::tier`).
pub(crate) fn blended_entries(tier: BindingTier) -> Vec<wgpu::BindGroupLayoutEntry> {
    let texture = |binding, sample_type| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    [
        texture(
            blended::REFLECTIONS,
            wgpu::TextureSampleType::Float { filterable: false },
        ),
        texture(blended::SURFACE_DEPTH, wgpu::TextureSampleType::Depth),
        wgpu::BindGroupLayoutEntry {
            binding: blended::TRACE,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        texture(
            blended::TRANSMISSION,
            wgpu::TextureSampleType::Float { filterable: true },
        ),
        texture(blended::SCENE_DEPTH, wgpu::TextureSampleType::Depth),
        texture(blended::VOLUME_ENTRY, wgpu::TextureSampleType::Depth),
        texture(blended::VOLUME_EXIT, wgpu::TextureSampleType::Depth),
        texture(blended::VOLUME_SECOND_EXIT, wgpu::TextureSampleType::Depth),
    ]
    .into_iter()
    .filter(|entry| blended::tier(entry.binding) <= tier)
    .collect()
}

pub(crate) mod caustics {
    use super::*;
    pub const PARAMS: u32 = 13;
    pub const VOLUME: u32 = 14;
    pub fn entries() -> [wgpu::BindGroupLayoutEntry; 2] {
        [
            wgpu::BindGroupLayoutEntry {
                visibility: wgpu::ShaderStages::FRAGMENT,
                ..uniform(PARAMS)
            },
            texture(
                VOLUME,
                wgpu::TextureSampleType::Float { filterable: true },
                wgpu::TextureViewDimension::D3,
            ),
        ]
    }
    pub fn lighting(
        device: &wgpu::Device,
        shadows: crate::shading::programs::CameraShadows,
    ) -> wgpu::BindGroupLayout {
        use crate::shading::programs::CameraShadows::*;
        let mut entries = entries().to_vec();
        match shadows {
            WaterShadowMask => entries.extend(shadow_mask_entries()),
            WaterContactMask => entries.extend(contact_shadow_entries()),
            WaterMaps => {}
            _ => unreachable!(),
        }
        layout(device, "water receiver", &entries)
    }
}

/// The lighting pass's group 3 while ray-traced shadows run:
/// bind_shadow_mask.wgsl's mask and slot table.
pub(crate) fn shadow_mask(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    layout(device, "ray-traced shadow mask", &shadow_mask_entries())
}

/// Group 3's entries for the lighting pass while ray-traced shadows run.
pub(crate) fn shadow_mask_entries() -> [wgpu::BindGroupLayoutEntry; 2] {
    [
        wgpu::BindGroupLayoutEntry {
            binding: shadow_mask::MASK,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: shadow_mask::SLOTS,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
    ]
}

/// The lighting pass's group 3 while contact shadows run:
/// bind_contact_shadow.wgsl's contact mask.
pub(crate) fn contact_shadow(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    layout(device, "contact shadow mask", &contact_shadow_entries())
}

/// Group 3's entries for the lighting pass while contact shadows run.
pub(crate) fn contact_shadow_entries() -> [wgpu::BindGroupLayoutEntry; 1] {
    [texture(
        contact_shadow::MASK,
        wgpu::TextureSampleType::Float { filterable: false },
        wgpu::TextureViewDimension::D2,
    )]
}

#[cfg(test)]
pub(crate) fn mirrors() -> [crate::shading::layout_tests::Mirror; 1] {
    [crate::shading::layout_tests::mirror!(
        "geometry",
        "BlendedTrace",
        BlendedTrace,
        [cutoff, fade, transmission, volumes]
    )]
}
