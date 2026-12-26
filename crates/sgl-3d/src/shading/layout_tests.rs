//! Every composed program parses and validates and holds exactly the entry
//! points its pipelines are created with, every Rust mirror of a WGSL
//! struct has its members' names, offsets and size as naga lays them out, and
//! every vertex buffer layout supplies what its vertex entry points read.
use super::compose;
use super::programs::GeometrySource::Instance;
use crate::stages::dynamic_gi::voxel::{buffers as voxel_buffers, pipelines as voxel};
use wasm_bindgen_test::wasm_bindgen_test;

/// A Rust struct mirroring the WGSL struct `wgsl` of program `program`, with
/// its field offsets in WGSL member order.
pub(crate) struct Mirror {
    pub program: &'static str,
    pub wgsl: &'static str,
    pub rust: &'static str,
    pub size: usize,
    pub fields: Vec<(&'static str, usize)>,
}

/// `mirror!("program", "WgslStruct", RustType, [field, rust_field as "wgsl_member", ...])`.
macro_rules! mirror {
    ($program:literal, $wgsl:literal, $rust:ty, [$($field:ident $(as $member:literal)?),* $(,)?]) => {
        $crate::shading::layout_tests::Mirror {
            program: $program,
            wgsl: $wgsl,
            rust: stringify!($rust),
            size: std::mem::size_of::<$rust>(),
            fields: vec![$((
                $crate::shading::layout_tests::mirror!(@member $field $($member)?),
                std::mem::offset_of!($rust, $field),
            )),*],
        }
    };
    (@member $field:ident $member:literal) => {
        $member
    };
    (@member $field:ident) => {
        stringify!($field)
    };
}
pub(crate) use mirror;

/// Source completion's program with the deferred dynamic GI light's
/// provider.
const SOURCE_DEFERRED_GI: &str = "reflection_source_deferred_gi";

/// Every program the crate composes, by its root module's name.
fn programs() -> Vec<(&'static str, String)> {
    let roots = [
        &crate::shading::PACKED_VERTEX,
        &crate::stages::reflections::planar::PLANAR,
        &crate::stages::reflections::planar::RECEIVER,
        &crate::stages::opaque::backdrop::BACKDROP,
        &crate::stages::sky::TRANSMITTANCE,
        &crate::stages::sky::MULTISCATTERING,
        &crate::stages::sky::SKY_VIEW,
        &crate::stages::sky::aerial::AERIAL_VIEW,
        &crate::stages::sky::environment::SKY_ENVIRONMENT,
        &crate::stages::prepare::particles::SIMULATION,
        &crate::stages::transparent::particles::CULL,
        &crate::stages::transparent::particles::DRAW,
        &crate::stages::transparent::effects::GLOW,
        &crate::stages::transparent::mist::MIST,
        &crate::stages::transparent::sprites::SPRITES,
        &crate::stages::transparent::footprints::FOOTPRINTS,
        &crate::stages::fog::fields::FIELDS,
        &crate::stages::fog::VOLUMETRIC_FOG,
        &crate::stages::transparent::heat::HEAT,
        &crate::stages::transparent::heat::HEAT_WET,
        &crate::stages::transparent::transmission::COPY,
        &crate::stages::opaque::ambient_occlusion::XE_GTAO,
        &crate::view::post_fx::TRACED_INPUTS,
        &crate::stages::reflections::probe_culling::PROBE_CULLING,
        &crate::stages::reflections::world::DENOISE,
        &crate::stages::reflections::world::classify::CLASSIFY,
        &crate::stages::post::smaa::SMAA,
        &crate::stages::probe_prefilter::PREFILTER,
        &crate::stages::post::bloom::BLOOM,
        &crate::stages::post::tone_map::TONE_MAP,
        &crate::stages::post::local_exposure::LOCAL_EXPOSURE_PASSES,
        &crate::stages::exposure::EXPOSURE,
        &crate::stages::water::WATER,
        &crate::stages::water::shore::SHORE,
        &crate::stages::opaque::caustics::PROJECT,
        &crate::stages::deform::DEFORM,
        &crate::stages::mip_chains::MIP_CHAIN,
        &crate::stages::mip_chains::emission::REFRESH,
        &crate::stages::cull::CULL,
        &crate::stages::cull::scatter::SCATTER,
        &crate::stages::cull::pyramid::PYRAMID,
        &crate::stages::sky::map::MAP,
        &voxel::CULL,
        &voxel::VOXELIZE,
        &voxel::RESOLVE,
        &voxel::FILTER,
        &voxel::DIRECT,
        &voxel::PROPAGATE,
        &super::VOXEL_CONES,
        &crate::stages::depth_of_field::DEPTH_OF_FIELD,
        &crate::stages::outline::OUTLINE,
        &crate::stages::motion_blur::MOTION_BLUR,
        &crate::shading::motion_tiles::MOTION_TILES,
        &crate::stages::shadows::traced::UPSAMPLE,
        &crate::stages::shadows::traced::denoise::TILE_CLASSIFICATION_FOUR,
        &crate::stages::shadows::traced::denoise::TILE_CLASSIFICATION_ONE,
        &crate::stages::shadows::traced::denoise::FILTER_FOUR,
        &crate::stages::shadows::traced::denoise::FILTER_ONE,
        &crate::stages::shadows::local::COPY,
        &crate::stages::shadows::contact::SHORT,
        &crate::stages::shadows::contact::MEDIUM,
        &crate::stages::shadows::contact::LONG,
    ];
    let mut programs: Vec<_> = roots
        .into_iter()
        .chain(
            crate::stages::reflections::velvet::PROGRAMS
                .iter()
                .map(|&(root, _)| root),
        )
        .map(|root| (root.name, compose(&[root])))
        .collect();
    programs.push((
        "waterline",
        crate::stages::transparent::waterline::program(),
    ));
    programs.push(("ocean", crate::stages::ocean::program()));
    programs.push(("ocean_access", ocean_access()));
    // The geometry program with each shadow-mask provider (exactly one, the
    // mask's for the lighting pass while ray-traced shadows run), each
    // contact provider (the contact mask's for the lighting pass while
    // contact shadows run, never with the shadow mask), each binding tier's
    // material-map provider and each occlusion and specular provider, and the
    // caster program, each with the default shader provider and with a game's
    // module (a fixture that reads every part of the contract), the blended
    // draws' with its scene depth on Extended.
    {
        use crate::shading::bind::BindingTier::{Basic, Extended};
        use crate::shading::programs::{
            CameraShadows::{ContactMask, ShadowMask},
            GeometryForm::{Blended, Camera, Depth, Plain},
            ProgramShader::{Default as Ordinary, Game},
            caster_program, geometry_program,
        };
        // Source completion with each provider of its deferred dynamic GI
        // light.
        programs.extend([
            (
                crate::stages::reflections::source::COMPLETION.name,
                crate::stages::reflections::source::program(false),
            ),
            (
                SOURCE_DEFERRED_GI,
                crate::stages::reflections::source::program(true),
            ),
        ]);
        programs.push((
            "hdr_effect",
            crate::shading::hdr_effect::program(crate::shading::hdr_effect::IDENTITY),
        ));
        let game = Game(crate::shading::shader::tests::FIXTURE);
        let shadow_mask = Camera {
            shadows: ShadowMask,
        };
        let contact = Camera {
            shadows: ContactMask,
        };
        programs.extend([
            (
                "material_outline",
                geometry_program(
                    Instance,
                    super::programs::GeometryForm::Outline,
                    Basic,
                    Ordinary,
                    false,
                    Default::default(),
                ),
            ),
            (
                "geometry",
                geometry_program(
                    Instance,
                    Plain,
                    Extended,
                    Ordinary,
                    false,
                    Default::default(),
                ),
            ),
            (
                "geometry_modifiers",
                geometry_program(
                    Instance,
                    Blended,
                    Basic,
                    game,
                    false,
                    super::material::Modifiers {
                        detail: true,
                        wet: true,
                    },
                ),
            ),
            (
                "geometry_basic",
                geometry_program(Instance, Plain, Basic, Ordinary, false, Default::default()),
            ),
            (
                "geometry_shadow_mask",
                geometry_program(
                    Instance,
                    shadow_mask,
                    Extended,
                    Ordinary,
                    false,
                    Default::default(),
                ),
            ),
            (
                "geometry_shadow_mask_basic",
                geometry_program(
                    Instance,
                    shadow_mask,
                    Basic,
                    Ordinary,
                    false,
                    Default::default(),
                ),
            ),
            (
                "geometry_contact_shadow",
                geometry_program(
                    Instance,
                    contact,
                    Extended,
                    Ordinary,
                    false,
                    Default::default(),
                ),
            ),
            (
                "geometry_contact_shadow_basic",
                geometry_program(
                    Instance,
                    contact,
                    Basic,
                    Ordinary,
                    false,
                    Default::default(),
                ),
            ),
            (
                "geometry_water",
                geometry_program(
                    Instance,
                    Camera {
                        shadows: ContactMask.water(),
                    },
                    Basic,
                    game,
                    false,
                    Default::default(),
                ),
            ),
            (
                "geometry_water_traced",
                geometry_program(
                    Instance,
                    Camera {
                        shadows: ShadowMask.water(),
                    },
                    Extended,
                    Ordinary,
                    false,
                    Default::default(),
                ),
            ),
            (
                "depth_prepass",
                geometry_program(
                    Instance,
                    Depth,
                    Extended,
                    Ordinary,
                    false,
                    Default::default(),
                ),
            ),
            (
                "depth_prepass_basic",
                geometry_program(Instance, Depth, Basic, Ordinary, false, Default::default()),
            ),
            (
                "depth_prepass_shader",
                geometry_program(Instance, Depth, Extended, game, false, Default::default()),
            ),
            (
                "depth_prepass_shader_basic",
                geometry_program(Instance, Depth, Basic, game, false, Default::default()),
            ),
            (
                "caster",
                caster_program(Instance, Extended, Ordinary, false, Default::default()),
            ),
            (
                "caster_basic",
                caster_program(Instance, Basic, Ordinary, false, Default::default()),
            ),
            (
                "geometry_shader",
                geometry_program(Instance, Plain, Extended, game, false, Default::default()),
            ),
            (
                "geometry_shader_basic",
                geometry_program(Instance, Plain, Basic, game, false, Default::default()),
            ),
            (
                "geometry_shader_shadow_mask",
                geometry_program(
                    Instance,
                    shadow_mask,
                    Extended,
                    game,
                    false,
                    Default::default(),
                ),
            ),
            (
                "geometry_shader_contact_shadow",
                geometry_program(Instance, contact, Extended, game, false, Default::default()),
            ),
            (
                "geometry_shader_blended",
                geometry_program(Instance, Blended, Extended, game, false, Default::default()),
            ),
            (
                "caster_shader",
                caster_program(Instance, Extended, game, false, Default::default()),
            ),
            (
                "caster_shader_basic",
                caster_program(Instance, Basic, game, false, Default::default()),
            ),
            // With the occlusion and specular maps' sampling provider, which
            // Extended alone composes.
            (
                "geometry_occlusion_specular",
                geometry_program(
                    Instance,
                    Plain,
                    Extended,
                    Ordinary,
                    true,
                    Default::default(),
                ),
            ),
            (
                "geometry_occlusion_specular_shader",
                geometry_program(
                    Instance,
                    shadow_mask,
                    Extended,
                    game,
                    true,
                    Default::default(),
                ),
            ),
            (
                "blended_occlusion_specular_shader",
                geometry_program(Instance, Blended, Extended, game, true, Default::default()),
            ),
            (
                "caster_occlusion_specular_shader",
                caster_program(Instance, Extended, game, true, Default::default()),
            ),
        ]);
    }
    // The tracing stages' programs on each path their rays take, with the
    // portable function set or a hardware form's query module as root
    // (`ray_trace_root`); the hardware module's `enable` directive must
    // reach the head.
    programs.extend(
        traced_programs(None)
            .into_iter()
            .chain(hardware_programs())
            .map(|(label, source, _)| (label, source)),
    );
    programs.extend([
        ("ray_vertices", super::shader::displacement_program(Some(super::shader::SHADER_DEFAULT.source))),
        ("ray_leaves", super::shader::displacement_program(None)),
        ("layer_capture", super::sky_layer::program(
            &super::sky_layer::SKY_ENVIRONMENT, super::sky_layer::IDENTITY,
        )),
        ("ray_bake", super::shader::emission_program("struct RayEmissionParams { value:f32 }
            fn ray_emission(uv:vec2f,c:RayEmissionContext,p:RayEmissionParams)->vec3f { return vec3f(uv,c.time) * p.value; }")),
    ]);
    programs.push(("lit_compute_library", crate::shading::lit_compute_library()));
    #[cfg(feature = "diagnostics")]
    programs.extend([
        (
            "frame_probe",
            compose(&[&crate::stages::frame_probe::PROBE]),
        ),
        (
            "frame_probe_coverage",
            compose(&[&crate::stages::frame_probe::COVERAGE]),
        ),
        (
            "ray_reduction",
            compose(&[&crate::shading::SCREEN_RAY_REDUCE]),
        ),
    ]);
    programs
}

/// A program's label, source and entry points.
type Program = (&'static str, String, Vec<(naga::ShaderStage, &'static str)>);

/// The entry points each program's pipelines are created with, by the
/// program's label: the constants beside its root that the pipeline code
/// names. Both geometry programs hold the geometry passes' entries, and a
/// tracing stage's program on each path its rays take holds its root's. A
/// library validated whole is listed nowhere and holds none.
fn pipeline_entries() -> Vec<(&'static str, Vec<&'static str>)> {
    use super::FULLSCREEN_VS_ENTRY;
    use crate::shading::programs as view;
    use crate::stages::cull::{self, pyramid};
    use crate::stages::opaque::{ambient_occlusion as ao, backdrop};
    use crate::stages::post::{bloom, inputs, local_exposure, smaa, tone_map};
    use crate::stages::reflections::{probe_culling, source, velvet, world};
    use crate::stages::shadows::{contact, local, traced, traced::denoise};
    use crate::stages::sky;
    use crate::stages::transparent::{effects, footprints, heat, mist, sprites, transmission};
    use crate::stages::{deform, exposure, fog, mip_chains, motion_blur, probe_prefilter};
    use crate::view::post_fx;
    let geometry = vec![
        view::SOURCE_VS_ENTRY,
        view::FS_ENTRY,
        view::STABLE_FS_ENTRY,
        view::STABLE_LEGACY_FS_ENTRY,
        view::ANISOTROPY_FS_ENTRY,
        view::SOURCE_FS_ENTRY,
        view::FUSED_OPAQUE_FS_ENTRY,
        view::DEPTH_MASKED_FS_ENTRY,
        view::BLENDED_DEPTH_FS_ENTRY,
        view::BLENDED_FS_ENTRY,
        view::BLENDED_MASKED_FS_ENTRY,
        view::RECEIVER_FS_ENTRY,
        view::TEMPORAL_COMPOSITION_FS_ENTRY,
        view::PLANAR_COVERAGE_FS_ENTRY,
        view::VOLUME_ENTRY_FS_ENTRY,
        view::VOLUME_EXIT_FS_ENTRY,
        view::VOLUME_SECOND_EXIT_FS_ENTRY,
    ];
    let caster = vec![
        view::SHADOW_VS_ENTRY,
        view::SHADOW_UNCLIPPED_VS_ENTRY,
        view::SHADOW_MASKED_VS_ENTRY,
        view::SHADOW_MASKED_UNCLIPPED_VS_ENTRY,
        view::SHADOW_PULLED_VS_ENTRY,
        view::SHADOW_PULLED_UNCLIPPED_VS_ENTRY,
        view::SHADOW_PULLED_MASKED_VS_ENTRY,
        view::SHADOW_PULLED_MASKED_UNCLIPPED_VS_ENTRY,
        view::SHADOW_PAIRED_VS_ENTRY,
        view::SHADOW_PAIRED_UNCLIPPED_VS_ENTRY,
        view::SHADOW_UNCLIPPED_FS_ENTRY,
        view::SHADOW_MASKED_FS_ENTRY,
        view::SHADOW_MASKED_UNCLIPPED_FS_ENTRY,
        view::SHADOW_SHADED_MASKED_VS_ENTRY,
        view::SHADOW_SHADED_MASKED_UNCLIPPED_VS_ENTRY,
        view::SHADOW_PULLED_SHADED_MASKED_VS_ENTRY,
        view::SHADOW_PULLED_SHADED_MASKED_UNCLIPPED_VS_ENTRY,
        view::SHADOW_SHADED_MASKED_FS_ENTRY,
        view::SHADOW_SHADED_MASKED_UNCLIPPED_FS_ENTRY,
    ];
    let mut entries = vec![
        (
            "ocean",
            vec![
                crate::stages::ocean::HORIZONTAL,
                crate::stages::ocean::VERTICAL,
            ],
        ),
        (view::GEOMETRY.name, geometry.clone()),
        ("material_outline", {
            let mut entries = geometry.clone();
            entries.extend([
                "ink_vs",
                "ink_stable_fs",
                "ink_legacy_fs",
                "ink_color_fs",
                "ink_fused_fs",
                "ink_anisotropy_fs",
            ]);
            entries
        }),
        ("geometry_basic", geometry.clone()),
        ("geometry_modifiers", geometry.clone()),
        ("geometry_shadow_mask", geometry.clone()),
        ("geometry_shadow_mask_basic", geometry.clone()),
        ("geometry_contact_shadow", geometry.clone()),
        ("geometry_contact_shadow_basic", geometry.clone()),
        ("geometry_shader", geometry.clone()),
        ("geometry_shader_basic", geometry.clone()),
        ("geometry_shader_shadow_mask", geometry.clone()),
        ("geometry_shader_contact_shadow", geometry.clone()),
        ("geometry_shader_blended", geometry.clone()),
        ("geometry_water", geometry.clone()),
        ("geometry_water_traced", geometry.clone()),
        ("geometry_occlusion_specular", geometry.clone()),
        ("geometry_occlusion_specular_shader", geometry.clone()),
        ("blended_occlusion_specular_shader", geometry),
        (view::DEPTH_PREPASS.name, vec![view::DEPTH_VS_ENTRY]),
        ("depth_prepass_basic", vec![view::DEPTH_VS_ENTRY]),
        ("depth_prepass_shader", vec![view::DEPTH_VS_ENTRY]),
        ("depth_prepass_shader_basic", vec![view::DEPTH_VS_ENTRY]),
        ("caster_occlusion_specular_shader", caster.clone()),
        ("caster_shader", caster.clone()),
        ("caster_shader_basic", caster.clone()),
        ("caster_basic", caster.clone()),
        (view::CASTER.name, caster),
        (
            backdrop::BACKDROP.name,
            vec![
                backdrop::BACKDROP_VS_ENTRY,
                backdrop::BACKDROP_FS_ENTRY,
                backdrop::BACKDROP_LIGHTING_FS_ENTRY,
                backdrop::BACKDROP_FUSED_FS_ENTRY,
            ],
        ),
        (sky::TRANSMITTANCE.name, vec![sky::TRANSMITTANCE_ENTRY]),
        (sky::MULTISCATTERING.name, vec![sky::MULTISCATTERING_ENTRY]),
        (sky::SKY_VIEW.name, vec![sky::SKY_VIEW_ENTRY]),
        (
            sky::aerial::AERIAL_VIEW.name,
            vec![sky::aerial::AERIAL_VIEW_ENTRY],
        ),
        (
            sky::environment::SKY_ENVIRONMENT.name,
            vec![
                sky::environment::CAPTURE_ENTRY,
                sky::environment::FILTER_ENTRY,
            ],
        ),
        (
            crate::stages::prepare::particles::SIMULATION.name,
            vec!["simulate", "emit", "simulate_field", "emit_field"],
        ),
        (
            crate::stages::transparent::particles::CULL.name,
            vec!["particle_cull"],
        ),
        (
            crate::stages::transparent::particles::DRAW.name,
            vec![
                "particle_vs",
                "particle_image_vs",
                "particle_orb_vs",
                "orb_fs",
                "orb_masked_fs",
                "orb_depth_fs",
                "image_fs",
                "image_masked_fs",
                "image_depth_fs",
            ],
        ),
        (
            effects::GLOW.name,
            vec![
                effects::GLOW_VS_ENTRY,
                effects::GLOW_SOFT_FS_ENTRY,
                effects::GLOW_SOFT_MASKED_FS_ENTRY,
                effects::GLOW_DEPTH_FS_ENTRY,
            ],
        ),
        (
            mist::MIST.name,
            vec![
                mist::MIST_VS_ENTRY,
                mist::MIST_FS_ENTRY,
                mist::MIST_MASKED_FS_ENTRY,
                mist::MIST_DEPTH_FS_ENTRY,
            ],
        ),
        (
            footprints::FOOTPRINTS.name,
            vec!["footprint_vs", "footprint_fs", "departed_vs", "departed_fs"],
        ),
        (
            sprites::SPRITES.name,
            vec![
                sprites::VS_ENTRY,
                "sprite_velocity_vs",
                "sprite_ordered_velocity_vs",
                "sprite_soft_blended_fs",
                "sprite_soft_additive_fs",
                "sprite_soft_blended_masked_fs",
                "sprite_soft_additive_masked_fs",
                sprites::ORDERED_VS_ENTRY,
                sprites::DEPTH_FS_ENTRY,
                sprites::MASKED_FS_ENTRY,
                sprites::MASKED_MASKED_FS_ENTRY,
                sprites::BLENDED_FS_ENTRY,
                sprites::BLENDED_MASKED_FS_ENTRY,
                sprites::ADDITIVE_FS_ENTRY,
                sprites::ADDITIVE_MASKED_FS_ENTRY,
                sprites::PRESENT_FS_ENTRY,
                sprites::FOOTPRINT_FS_ENTRY,
            ],
        ),
        (
            fog::fields::FIELDS.name,
            vec![
                fog::BOUND_COLUMNS_ENTRY,
                fog::SPREAD_BOUNDS_ENTRY,
                fog::INJECT_ENTRY,
                fog::FILTER_FROXELS_ENTRY,
                fog::INTEGRATE_ENTRY,
                fog::fields::ENTRY,
            ],
        ),
        (
            fog::VOLUMETRIC_FOG.name,
            vec![
                fog::BOUND_COLUMNS_ENTRY,
                fog::SPREAD_BOUNDS_ENTRY,
                fog::INJECT_ENTRY,
                fog::FILTER_FROXELS_ENTRY,
                fog::INTEGRATE_ENTRY,
            ],
        ),
        (
            heat::HEAT.name,
            vec![heat::VS_ENTRY, heat::FS_ENTRY, heat::FS_MASKED_ENTRY],
        ),
        (
            heat::HEAT_WET.name,
            vec![heat::VS_ENTRY, heat::FS_ENTRY, heat::FS_MASKED_ENTRY],
        ),
        (
            "hdr_effect",
            vec![FULLSCREEN_VS_ENTRY, super::hdr_effect::FRAGMENT_ENTRY],
        ),
        (
            "waterline",
            vec![super::FULLSCREEN_VS_ENTRY, "water_fs", "water_temporal_fs"],
        ),
        (
            transmission::COPY.name,
            vec![
                FULLSCREEN_VS_ENTRY,
                transmission::COPY_FS_ENTRY,
                transmission::DOWNSAMPLE_ENTRY,
            ],
        ),
        (
            ao::XE_GTAO.name,
            vec![
                ao::PREFILTER_ENTRY,
                ao::PREFILTER_MIP4_ENTRY,
                ao::MAIN_PASS_ENTRY,
                ao::DENOISE_ENTRY,
            ],
        ),
        (post_fx::TRACED_INPUTS.name, vec![post_fx::PACK_ENTRY]),
        (
            crate::stages::reflections::planar::RECEIVER.name,
            vec![
                FULLSCREEN_VS_ENTRY,
                crate::stages::reflections::planar::PICTURE_ENTRY,
                crate::stages::reflections::planar::DIRECT,
                crate::stages::reflections::planar::SCREEN,
                crate::stages::reflections::planar::FADE,
                crate::stages::reflections::planar::OVER,
                crate::stages::reflections::planar::CLEAR,
            ],
        ),
        (
            crate::stages::reflections::planar::PLANAR.name,
            vec![
                FULLSCREEN_VS_ENTRY,
                crate::stages::reflections::planar::PICTURE_ENTRY,
            ],
        ),
        (
            source::COMPLETION.name,
            vec![
                source::MAIN_ENTRY,
                FULLSCREEN_VS_ENTRY,
                source::COMPOSE_SCREEN_SPACE_ENTRY,
            ],
        ),
        (
            SOURCE_DEFERRED_GI,
            vec![
                source::RESOLVE_ENTRY,
                source::MAIN_ENTRY,
                FULLSCREEN_VS_ENTRY,
                source::COMPOSE_SCREEN_SPACE_ENTRY,
            ],
        ),
        (
            probe_culling::PROBE_CULLING.name,
            vec![probe_culling::MAIN_ENTRY],
        ),
        (
            world::DENOISE.name,
            vec![
                world::WORLD_RESOLVE_ENTRY,
                world::WORLD_TEMPORAL_ENTRY,
                world::WORLD_UPSAMPLE_ENTRY,
            ],
        ),
        (
            world::classify::CLASSIFY.name,
            vec![
                world::classify::CLASSIFY_ENTRY,
                world::classify::PREPARE_TILES_ENTRY,
                world::classify::PREPARE_RAYS_ENTRY,
            ],
        ),
        (
            smaa::SMAA.name,
            vec![
                smaa::DETECT_VERTEX_ENTRY,
                smaa::DETECT_ENTRY,
                smaa::CALCULATE_VERTEX_ENTRY,
                smaa::CALCULATE_ENTRY,
                smaa::BLEND_VERTEX_ENTRY,
                smaa::BLEND_ENTRY,
                smaa::BLEND_DIRECT_ENTRY,
            ],
        ),
        (
            probe_prefilter::PREFILTER.name,
            vec![
                probe_prefilter::PREFILTER_ENTRY,
                probe_prefilter::MIP_REDUCE_ENTRY,
            ],
        ),
        (
            bloom::BLOOM.name,
            vec![
                inputs::VS_ENTRY,
                bloom::DOWNSAMPLE_FIRST_ENTRY,
                bloom::DOWNSAMPLE_ENTRY,
                bloom::UPSAMPLE_ENTRY,
            ],
        ),
        (
            tone_map::TONE_MAP.name,
            vec![
                inputs::VS_ENTRY,
                tone_map::PRESENT_ENTRY,
                tone_map::PRESENT_DIRECT_ENTRY,
                tone_map::PRESENT_ENCODED_ENTRY,
                tone_map::COPY_PIXEL_ENTRY,
                tone_map::RESAMPLE_ENTRY,
                tone_map::RESAMPLE_DIRECT_ENTRY,
                tone_map::SHARPEN_ENTRY,
                tone_map::SHARPEN_DIRECT_ENTRY,
                tone_map::SHARPEN_RESAMPLED_ENTRY,
                tone_map::SHARPEN_RESAMPLED_DIRECT_ENTRY,
                tone_map::SHARPEN_ENCODED_ENTRY,
                tone_map::SHARPEN_ENCODED_DIRECT_ENTRY,
                tone_map::UPSCALE_ENTRY,
                tone_map::UPSCALE_DIRECT_ENTRY,
                "fsr1_easu",
            ],
        ),
        (
            local_exposure::LOCAL_EXPOSURE_PASSES.name,
            vec![
                local_exposure::BUILD_ENTRY,
                local_exposure::BLUR_GRID_ENTRY,
                local_exposure::GAUSSIAN_ENTRY,
                local_exposure::UPSAMPLE_ENTRY,
            ],
        ),
        (
            exposure::EXPOSURE.name,
            vec![
                exposure::COMPUTE_HISTOGRAM_ENTRY,
                exposure::COMPUTE_AVERAGE_ENTRY,
            ],
        ),
        ("water shore", vec!["shore_rows", "shore_columns"]),
        (crate::stages::water::WATER.name, vec!["advance", "publish"]),
        (
            crate::stages::opaque::caustics::PROJECT.name,
            vec!["simulate", "authored_field", "resolve"],
        ),
        (deform::DEFORM.name, vec![deform::DEFORM_ENTRY]),
        (
            mip_chains::emission::REFRESH.name,
            vec![mip_chains::emission::REFRESH_ENTRY],
        ),
        (
            mip_chains::MIP_CHAIN.name,
            vec![
                FULLSCREEN_VS_ENTRY,
                mip_chains::MIP_CHAIN_FS_ENTRY,
                mip_chains::MIP_CHAIN_BATCH_FS_ENTRY,
            ],
        ),
        (cull::scatter::SCATTER.name, vec!["scatter_cull"]),
        (
            cull::CULL.name,
            vec![
                cull::CULL_INSTANCES_ENTRY,
                cull::CULL_FINALIZE_ENTRY,
                cull::CULL_SECTIONS_ENTRY,
                cull::CULL_INSTANCES_LATE_ENTRY,
                cull::CULL_FINALIZE_LATE_ENTRY,
                cull::CULL_SECTIONS_LATE_ENTRY,
            ],
        ),
        (
            pyramid::PYRAMID.name,
            vec![
                pyramid::DOWNSAMPLE_DEPTH_FIRST_ENTRY,
                pyramid::DOWNSAMPLE_DEPTH_SECOND_ENTRY,
                pyramid::DOWNSAMPLE_DEPTH_FIRST_FOUR_ENTRY,
                pyramid::DOWNSAMPLE_DEPTH_NEXT_FOUR_ENTRY,
            ],
        ),
        (crate::stages::sky::map::MAP.name, vec!["map_axes"]),
        (voxel::CULL.name, vec![voxel::CULL_ENTRY]),
        (voxel::VOXELIZE.name, vec![voxel::BUILD, voxel::BUILD_LARGE]),
        (
            voxel::RESOLVE.name,
            vec![
                voxel::RESOLVE_ENTRY,
                "reset_section_jobs",
                "prepare_tri_dispatch",
                "prepare_large_dispatch",
                "reset_jobs",
            ],
        ),
        (voxel::DIRECT.name, vec!["direct"]),
        (voxel::PROPAGATE.name, vec!["propagate"]),
        (
            voxel::FILTER.name,
            vec![
                "compact",
                "compact_relight",
                "publish_direct",
                voxel::PUBLISH,
                voxel::REDUCE,
                "macro_mask",
            ],
        ),
        (
            crate::stages::depth_of_field::DEPTH_OF_FIELD.name,
            crate::stages::depth_of_field::ENTRY_POINTS.to_vec(),
        ),
        (
            crate::stages::outline::OUTLINE.name,
            vec![
                crate::shading::FULLSCREEN_VS_ENTRY,
                crate::stages::outline::ROWS_ENTRY,
                crate::stages::outline::COMPOSITE_ENTRY,
            ],
        ),
        (
            motion_blur::MOTION_BLUR.name,
            [
                crate::shading::motion_tiles::ENTRY_POINTS.as_slice(),
                &[motion_blur::FILTER_ENTRY],
            ]
            .concat(),
        ),
        (
            crate::shading::motion_tiles::MOTION_TILES.name,
            crate::shading::motion_tiles::ENTRY_POINTS.to_vec(),
        ),
        (contact::SHORT.name, vec![contact::ENTRY]),
        (contact::MEDIUM.name, vec![contact::ENTRY]),
        (contact::LONG.name, vec![contact::ENTRY]),
        (traced::UPSAMPLE.name, vec![traced::UPSAMPLE_ENTRY]),
        (
            denoise::TILE_CLASSIFICATION_FOUR.name,
            vec![denoise::TILE_CLASSIFICATION_ENTRY],
        ),
        (
            denoise::TILE_CLASSIFICATION_ONE.name,
            vec![denoise::TILE_CLASSIFICATION_ENTRY],
        ),
        (denoise::FILTER_FOUR.name, vec![denoise::FILTER_ENTRY]),
        (denoise::FILTER_ONE.name, vec![denoise::FILTER_ENTRY]),
        (
            local::COPY.name,
            vec![FULLSCREEN_VS_ENTRY, local::COPY_FS_ENTRY],
        ),
    ];
    entries.extend([
        ("ray_vertices", vec!["sgl_displace"]),
        ("ray_leaves", vec!["sgl_leaves"]),
        (
            "layer_capture",
            vec![
                sky::environment::CAPTURE_ENTRY,
                sky::environment::FILTER_ENTRY,
            ],
        ),
        ("ray_bake", vec!["sgl_bake"]),
    ]);
    entries.extend(
        velvet::PROGRAMS
            .iter()
            .map(|&(root, names)| (root.name, names.to_vec())),
    );
    for (label, _, points) in traced_programs(None).into_iter().chain(hardware_programs()) {
        let mut names: Vec<_> = points.into_iter().map(|(_, name)| name).collect();
        use crate::stages::{reflections::world, shadows::traced};
        match names[0] {
            world::WORLD_TRACE_ENTRY => names.push(world::OBSERVED_ENTRY),
            traced::TRACE_ENTRY => names.push(traced::OBSERVED_ENTRY),
            _ => {}
        }
        entries.push((label, names));
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::stages::frame_probe;
        entries.extend([
            ("frame_probe", vec![frame_probe::MAIN_ENTRY]),
            ("frame_probe_coverage", vec![frame_probe::MAIN_ENTRY]),
            ("ray_reduction", vec!["reduce_rays"]),
        ]);
    }
    entries
}

/// The tracing stages' programs, and the tests' scene ray dispatch, on the
/// path `form` takes (`ray_trace_root`), each with the pipeline constants
/// it needs and its entry points. Both tiers share the tracing programs.
fn traced_programs(form: Option<super::RayQueryForm>) -> Vec<Program> {
    use naga::ShaderStage::Compute;
    let root = super::ray_trace_root(form);
    // Exercise native descriptor indexing in the SPIR-V and HLSL writers.
    let compose = |roots: &[&'static super::Module]| super::compose_trace(roots, form.is_some());
    let world = &crate::stages::reflections::world::TRACE;
    let query = &crate::scene::rays::QUERY;
    let traced_shadows = &crate::stages::shadows::traced::TRACE;
    let label = |portable, baseline, candidates| match form {
        None => portable,
        Some(super::RayQueryForm::Baseline) => baseline,
        Some(super::RayQueryForm::Candidates) => candidates,
    };
    vec![
        (
            label(
                world.name,
                "world_reflections_hardware",
                "world_reflections_candidates",
            ),
            compose(&[world, root]),
            vec![(
                Compute,
                crate::stages::reflections::world::WORLD_TRACE_ENTRY,
            )],
        ),
        (
            label(
                traced_shadows.name,
                "traced_shadows_trace_hardware",
                "traced_shadows_trace_candidates",
            ),
            compose(&[traced_shadows, root]),
            vec![(Compute, crate::stages::shadows::traced::TRACE_ENTRY)],
        ),
        (
            label(
                "scene_rays_portable_query",
                "scene_rays_hardware_query",
                "scene_rays_candidates_query",
            ),
            compose(&[query, root]),
            vec![(Compute, crate::scene::rays::SCENE_INTERSECT_ENTRY)],
        ),
    ]
}

/// Every hardware form's traced programs.
fn hardware_programs() -> Vec<Program> {
    [
        super::RayQueryForm::Baseline,
        super::RayQueryForm::Candidates,
    ]
    .into_iter()
    .flat_map(|form| traced_programs(Some(form)))
    .collect()
}

fn parse(label: &str, source: &str) -> naga::Module {
    naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("{label}: {}", error.emit_to_string(source)))
}

// A module missing from a program's dependencies (an unresolved name), a
// declaration made twice, or a type error fails here, without a GPU.
#[wasm_bindgen_test(unsupported = test)]
fn every_program_composes_and_validates() {
    let entries = pipeline_entries();
    for (label, source) in programs() {
        let module = parse(label, &source);
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{label}: {}", error.emit_to_string(&source)));
        // A module that swallows the code after it, as a block comment left
        // open does (naga reads it to the program's end), leaves a valid
        // program without the entry points its pipelines are created with;
        // an entry point a program holds that no pipeline names is unlisted.
        let mut held: Vec<_> = module
            .entry_points
            .iter()
            .map(|point| point.name.as_str())
            .collect();
        let mut named: Vec<_> = entries
            .iter()
            .filter(|(program, _)| *program == label)
            .flat_map(|(_, names)| names.iter().copied())
            .collect();
        held.sort_unstable();
        named.sort_unstable();
        assert_eq!(
            held, named,
            "{label} holds other entry points than its pipelines are created with"
        );
    }
    // Validate both FP32 (portable floor) and FP16 (SHADER_F16) variants of
    // every precision-specialized shader program and verify Naga's parsed
    // workgroup storage types actually narrow to 16-bit floats under FP16.
    let f16_roots: [&super::Module; 2] = [
        &crate::stages::opaque::ambient_occlusion::TEMPORAL_MODULE,
        crate::stages::reflections::velvet::PROGRAMS[6].0,
    ];
    let has_workgroup_f16 = |module: &naga::Module| {
        fn contains_f16(
            types: &naga::UniqueArena<naga::Type>,
            ty: naga::Handle<naga::Type>,
        ) -> bool {
            match types[ty].inner {
                naga::TypeInner::Scalar(s) => s.kind == naga::ScalarKind::Float && s.width == 2,
                naga::TypeInner::Vector { scalar, .. } => {
                    scalar.kind == naga::ScalarKind::Float && scalar.width == 2
                }
                naga::TypeInner::Array { base, .. } => contains_f16(types, base),
                naga::TypeInner::Struct { ref members, .. } => {
                    members.iter().any(|m| contains_f16(types, m.ty))
                }
                _ => false,
            }
        }
        module.global_variables.iter().any(|(_, var)| {
            var.space == naga::AddressSpace::WorkGroup && contains_f16(&module.types, var.ty)
        })
    };
    for root in f16_roots {
        for (f16, caps) in [
            (
                false,
                naga::valid::Capabilities::all() - naga::valid::Capabilities::SHADER_FLOAT16,
            ),
            (true, naga::valid::Capabilities::all()),
        ] {
            let source = super::compose_precision(&[root], f16);
            let module = parse(root.name, &source);
            assert_eq!(
                has_workgroup_f16(&module),
                f16,
                "{}: unexpected f16 workgroup scalar specialization for f16={f16}",
                root.name
            );
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps)
                .validate(&module)
                .unwrap_or_else(|error| {
                    panic!(
                        "{} (f16={f16}): {}",
                        root.name,
                        error.emit_to_string(&source)
                    )
                });
        }
    }
}

// The hardware path's programs of both forms through naga 30's SPIR-V and
// HLSL writers, as wgpu-hal's Vulkan and DX12 backends write each entry
// point when they create its pipeline (`vulkan/adapter.rs` 2773–2877 sets
// the SPIR-V options followed here; DX12 needs shader model 6.5 for ray
// queries). Plausible defects: a construct that validates but that either
// writer cannot emit in the candidate loop or the baseline query, such as a
// hit's vertex positions read from the query, which naga's HLSL writer
// does not lower (`back/hlsl/writer.rs` 4643–4647): on that backend every
// tracing pipeline of the form would fail, the candidate form falling back
// to the baseline and the baseline leaving the device without a hardware
// trace, where no GPU here can show it. The oracle is the writers the
// backends run; DXC's compile of the HLSL and the driver's of the SPIR-V
// are not run here.
#[wasm_bindgen_test(unsupported = test)]
fn hardware_programs_write_for_vulkan_and_dx12() {
    let spv = naga::back::spv::Options {
        lang_version: (1, 5),
        capabilities: None,
        force_loop_bounding: true,
        ray_query_initialization_tracking: true,
        ..Default::default()
    };
    let hlsl = naga::back::hlsl::Options {
        shader_model: naga::back::hlsl::ShaderModel::V6_5,
        // DX12 supplies the length of an unsized texture binding array
        // from its bind group layout (wgpu-hal dx12/device.rs).
        binding_map: [(
            naga::ResourceBinding {
                group: 2,
                binding: super::bind::ray_maps::VIEWS,
            },
            naga::back::hlsl::BindTarget {
                space: 2,
                binding_array_size: Some(super::bind::ray_maps::MAX_VIEWS),
                ..Default::default()
            },
        )]
        .into(),
        ..Default::default()
    };
    for (label, source, entry_points) in hardware_programs() {
        let module = parse(label, &source);
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{label}: {}", error.emit_to_string(&source)));
        // The world-space trace's reach, which its pipelines set.
        let mut constants = naga::back::PipelineConstants::default();
        if module
            .overrides
            .iter()
            .any(|(_, value)| value.name.as_deref() == Some("world_reach_all"))
        {
            constants.insert("world_reach_all".into(), 1.);
        }
        let hdr = module
            .overrides
            .iter()
            .any(|(_, value)| value.name.as_deref() == Some("ray_hdr_enabled"));
        for (stage, name) in entry_points {
            for enabled in 0..=u8::from(hdr) {
                if hdr {
                    constants.insert("ray_hdr_enabled".into(), f64::from(enabled));
                }
                let (module, info) = naga::back::pipeline_constants::process_overrides(
                    &module,
                    &info,
                    Some((stage, name)),
                    &constants,
                )
                .unwrap_or_else(|error| panic!("{label} {name}: {error}"));
                naga::back::spv::write_vec(
                    &module,
                    &info,
                    &spv,
                    Some(&naga::back::spv::PipelineOptions {
                        shader_stage: stage,
                        entry_point: name.into(),
                    }),
                )
                .unwrap_or_else(|error| panic!("{label} {name} as SPIR-V: {error}"));
                let mut written = String::new();
                naga::back::hlsl::Writer::new(
                    &mut written,
                    &hlsl,
                    &naga::back::hlsl::PipelineOptions {
                        entry_point: Some((stage, name.into())),
                    },
                )
                .write(&module, &info, None)
                .unwrap_or_else(|error| panic!("{label} {name} as HLSL: {error}"));
            }
        }
    }
}

fn wgsl_constant(module: &naga::Module, name: &str) -> Option<naga::Literal> {
    let (_, constant) = module
        .constants
        .iter()
        .find(|(_, constant)| constant.name.as_deref() == Some(name))?;
    match module.global_expressions[constant.init] {
        naga::Expression::Literal(literal) => Some(literal),
        _ => None,
    }
}

// A field reordered, retyped, added or padded differently in either language
// fails here: offsets come from Rust's layout and naga's WGSL layout.
#[wasm_bindgen_test(unsupported = test)]
fn rust_mirrors_match_wgsl_layouts() {
    use super::dynamic_gi::*;
    use super::uniforms::*;
    let mirrors = [
        mirror!(
            "voxelize",
            "VoxelGiUniform",
            VoxelGiUniform,
            [eye, n, count, cones, steps, pad, cascades]
        ),
        mirror!(
            "voxelize",
            "VoxelCascadeUniform",
            VoxelCascadeUniform,
            [origin, cell, wrap, pad]
        ),
        mirror!(
            "voxelize",
            "VoxelSurface",
            VoxelSurface,
            [albedo_opacity, emission, caster]
        ),
        mirror!(
            "voxelize",
            "VoxelDispatches",
            voxel_buffers::VoxelDispatches,
            [tri_x, tri_y, tri_z, pad0, large_x, large_y, large_z, pad1]
        ),
        mirror!(
            "voxelize",
            "DirtyBrick",
            voxel_buffers::DirtyBrick,
            [base, cascade]
        ),
        mirror!(
            "voxelize",
            "SectionRef",
            voxel_buffers::SectionRef,
            [object, mesh, section, displaced]
        ),
        mirror!(
            "scatter_cull",
            "ScatterParams",
            crate::view::draw_list::gpu::scatter::Params,
            [
                current,
                previous,
                candidate,
                count,
                levels,
                radius,
                displacement
            ]
        ),
        mirror!(
            "scatter_cull",
            "ScatterRecord",
            super::scatter::ScatterRecord,
            [rows, shader_data]
        ),
        mirror!(
            "water caustics",
            "WaterProjection",
            super::caustics::Params,
            [
                origin, extent, toward, ior, absorption, f0, depths, size, side, layers, light, pad
            ]
        ),
        mirror!(
            "ocean",
            "OceanHeader",
            crate::content::ocean::Header,
            [tile, eye, options]
        ),
        mirror!(
            "water field",
            "WaterStep",
            crate::scene::water::Step,
            [
                start, end, side, count, masked, foam, spacing, depth, dt, decay, bound, gravity,
                pad1, pad2, impulses
            ]
        ),
        #[cfg(feature = "diagnostics")]
        crate::view::ray_observation::mirror(),
        mirror!(
            "material_outline",
            "OutlineInk",
            super::material_outline::OutlineInk,
            [color, width, limits]
        ),
        mirror!(
            "geometry",
            "View",
            ViewUniform,
            [
                view,
                projection,
                view_projection,
                inverse_view_projection,
                stable_view_projection,
                previous_view_projection,
                eye,
                mip_bias,
                jitter,
                viewport,
                flags,
                output_size,
            ]
        ),
        mirror!(
            "geometry",
            "Frame",
            FrameUniform,
            [
                directional_lights,
                shadow_cascades,
                hemisphere_sky_color,
                hemisphere_intensity,
                hemisphere_ground_color,
                diffuse_environment_yaw,
                backdrop_color,
                diffuse_environment_intensity,
                mist_thin_color,
                mist_opacity,
                mist_dense_color,
                backdrop_yaw,
                mist_size,
                mist_drift,
                backdrop_brightness,
                reflection_yaw,
                reflection_intensity,
                elapsed_seconds,
                visibility_mask,
                flags,
                shadow_cascade_count,
                frame_count,
                animation_phase,
                shadow_softness,
                grid_origin,
                grid_step,
                grid_cell_size,
                dynamic_gi,
                diffuse_sky,
                gi_padding,
                ambient_floor_far_scale,
                previous_elapsed_seconds,
                previous_animation_phase,
                previous_backdrop_yaw,
                sky_camera_radius,
                ambient_floor_sky,
                ambient_floor_near,
                ambient_floor_ground,
                ambient_floor_far,
                sky_discs,
                primary_sun,
                fog,
            ]
        ),
        mirror!(
            "geometry",
            "PrimarySun",
            PrimarySunUniform,
            [sun_dir, sun_color]
        ),
        mirror!(
            "geometry",
            "ShadowCascade",
            ShadowCascadeUniform,
            [clip_from_world, texel_size, far_bound]
        ),
        mirror!(
            "geometry",
            "DirectionalLight",
            DirectionalLightUniform,
            [
                direction_to_light,
                flags,
                color,
                illuminance,
                fog_energy,
                shadow_opacity,
                disc_radius
            ]
        ),
        mirror!(
            "geometry",
            "Object",
            ObjectUniform,
            [
                model,
                previous_model,
                flags,
                deformed_positions,
                previous_positions,
                deformed_normals,
                override_tint,
                override_emission,
                effect_mask
            ]
        ),
        mirror!(
            "geometry_modifiers",
            "MaterialModifiers",
            super::material::MaterialModifiers,
            [
                scale, strength, fade_start, fade_end, triplanar, wetness, porosity, padding
            ]
        ),
        mirror!(
            "geometry",
            "Material",
            super::material::MaterialUniform,
            [
                base,
                emission,
                environment_scale,
                metallic,
                roughness,
                coat,
                coat_roughness,
                normal_scale,
                bump_scale,
                anisotropy_strength,
                anisotropy_rotation,
                alpha_cutoff,
                visibility_group,
                flags,
                occlusion_strength,
                specular_f0,
                specular,
                normal_layers,
                maps,
                coat_normal_scale,
                iridescence,
                iridescence_ior,
                iridescence_thickness,
                map_uv_bits,
                toon_shadow,
                attenuation,
                transmission,
                thickness,
                ior,
                dispersion,
                toon_rim,
                sheen,
                sheen_roughness,
                diffuse_transmission_color,
                diffuse_transmission,
                map_samplers,
            ]
        ),
        mirror!(
            "geometry",
            "NormalLayer",
            super::material::NormalLayerUniform,
            [cycles, scale, strength]
        ),
    ]
    .into_iter()
    .chain(super::bind::mirrors())
    .chain(super::map_uvs::mirrors())
    .chain(super::lights::mirrors())
    .chain(super::clusters::mirrors())
    .chain(super::culling::mirrors())
    .chain(super::decals::mirrors())
    .chain(super::sprite::mirrors())
    .chain([
        mirror!(
            "particle simulation",
            "ParticleAppearance",
            super::particles::ParticleAppearance,
            [
                rotation,
                rotation_jitter,
                angular_velocity,
                angular_velocity_jitter,
                color_end,
                atlas_mode,
                columns,
                rows
            ]
        ),
        mirror!(
            "particle simulation",
            "ParticleParams",
            super::particles::Params,
            [
                origin,
                size,
                extent,
                lifetime,
                gravity,
                drag,
                color,
                size_scale,
                fade_in,
                fade_out,
                size_jitter,
                brightness_jitter,
                max_size,
                dt,
                count,
                seed,
                soft_distance,
                burst_count
            ]
        ),
        mirror!(
            "particle simulation",
            "Burst",
            super::particles::Burst,
            [position, spread, velocity, end]
        ),
        mirror!(
            "particle simulation",
            "Particle",
            super::particles::Particle,
            [position, age, velocity, size_factor, previous, appearance]
        ),
    ])
    .chain(crate::shading::deformation::mirrors())
    .chain(crate::scene::probes::mirrors())
    .chain(crate::stages::ray_producers::mirrors())
    .chain(crate::stages::reflections::source::mirrors())
    .chain([
        crate::stages::transparent::waterline::mirror(),
        crate::shading::water_style::mirror(),
    ])
    .chain(crate::stages::reflections::probe_culling::mirrors())
    .chain(crate::stages::reflections::world::mirrors())
    .chain(crate::stages::reflections::world::classify::mirrors())
    .chain(crate::stages::reflections::velvet::mirrors())
    .chain(crate::stages::reflections::planar::mirrors())
    .chain(crate::stages::opaque::ambient_occlusion::mirrors())
    .chain(crate::stages::exposure::mirrors())
    .chain(super::hdr_effect::mirrors())
    .chain(crate::stages::depth_of_field::mirrors())
    .chain(crate::stages::outline::mirrors())
    .chain(crate::stages::motion_blur::mirrors())
    .chain(super::motion_tiles::mirrors())
    .chain([crate::stages::fog::fields::mirror()])
    .chain(crate::stages::fog::mirrors())
    .chain(crate::stages::fog::volume_froxels::mirrors())
    .chain(super::fog::mirrors())
    .chain(crate::stages::post::bloom::mirrors())
    .chain(crate::stages::post::tone_map::mirrors())
    .chain(crate::stages::post::local_exposure::mirrors())
    .chain(super::shadow_mask::mirrors())
    .chain(crate::stages::shadows::traced::mirrors())
    .chain(crate::stages::shadows::contact::mirrors())
    .chain([mirror!(
        "layer_capture",
        "SkyLayerFrame",
        super::sky_layer::SkyLayerFrame,
        [sun_dir, time, phase]
    )])
    .chain(super::sky::mirrors())
    .chain(crate::stages::sky::mirrors())
    .chain(crate::stages::sky::environment::mirrors())
    .chain(crate::stages::sky::aerial::mirrors());
    let programs = programs();
    let module = |label: &str| {
        let (_, source) = programs
            .iter()
            .find(|(program, _)| *program == label)
            .unwrap_or_else(|| panic!("no program {label}"));
        parse(label, source)
    };
    for mirror in mirrors {
        let program = module(mirror.program);
        let (members, span) = program
            .types
            .iter()
            .find_map(|(_, ty)| match &ty.inner {
                naga::TypeInner::Struct { members, span }
                    if ty.name.as_deref() == Some(mirror.wgsl) =>
                {
                    Some((members, *span))
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("{} declares no struct {}", mirror.program, mirror.wgsl));
        let mut wgsl: Vec<_> = members
            .iter()
            .map(|member| (member.name.as_deref().unwrap_or(""), member.offset as usize))
            .collect();
        // A runtime-sized array that ends the struct (its buffer's tail)
        // starts where the Rust mirror of the rest ends.
        let tail = members.last().filter(|member| {
            matches!(
                program.types[member.ty].inner,
                naga::TypeInner::Array {
                    size: naga::ArraySize::Dynamic,
                    ..
                }
            )
        });
        let size = match tail {
            Some(tail) => {
                wgsl.pop();
                tail.offset
            }
            None => span,
        };
        assert_eq!(
            wgsl, mirror.fields,
            "{} members and offsets differ from {}",
            mirror.wgsl, mirror.rust
        );
        assert_eq!(
            size as usize, mirror.size,
            "{} and {} differ in size",
            mirror.wgsl, mirror.rust
        );
    }
    let uniforms = module("geometry");
    for (name, value) in [
        ("VIEW_PROBE_CAPTURE", VIEW_PROBE_CAPTURE),
        ("DIRECTIONAL_LIGHT_SHADOW", DIRECTIONAL_LIGHT_SHADOW),
        ("FRAME_FOG", FRAME_FOG),
        ("FRAME_BACKDROP_COLOR", FRAME_BACKDROP_COLOR),
        ("FRAME_HARDWARE_SHADOW_FILTER", FRAME_HARDWARE_SHADOW_FILTER),
        ("FRAME_BACKDROP_SKY", FRAME_BACKDROP_SKY),
        ("FRAME_SOFT_SHADOW_FILTER", FRAME_SOFT_SHADOW_FILTER),
        ("FRAME_AMBIENT_FLOOR", FRAME_AMBIENT_FLOOR),
        ("FRAME_HDR_EFFECT_MASK", FRAME_HDR_EFFECT_MASK),
        ("FRAME_SKY_ENVIRONMENT", FRAME_SKY_ENVIRONMENT),
        ("MATERIAL_UNLIT", super::material::MATERIAL_UNLIT),
        ("MATERIAL_TOON", super::material::MATERIAL_TOON),
        (
            "MATERIAL_DOUBLE_SIDED",
            super::material::MATERIAL_DOUBLE_SIDED,
        ),
        ("MATERIAL_ALPHA_MASK", super::material::MATERIAL_ALPHA_MASK),
        (
            "MATERIAL_ALPHA_BLEND",
            super::material::MATERIAL_ALPHA_BLEND,
        ),
        (
            "MATERIAL_RECEIVES_SCREEN_SPACE_REFLECTIONS",
            super::material::MATERIAL_RECEIVES_SCREEN_SPACE_REFLECTIONS,
        ),
        (
            "MATERIAL_NORMAL_LAYERS",
            super::material::MATERIAL_NORMAL_LAYERS,
        ),
        (
            "MATERIAL_EMITS_INTO_GI",
            super::material::MATERIAL_EMITS_INTO_GI,
        ),
        (
            "MATERIAL_KEEPS_SPECULAR",
            super::material::MATERIAL_KEEPS_SPECULAR,
        ),
        (
            "MATERIAL_TRANSMISSIVE",
            super::material::MATERIAL_TRANSMISSIVE,
        ),
    ]
    .into_iter()
    .chain(super::bind::group2::MaterialMap::ALL.map(|map| {
        use super::bind::group2::MaterialMap::*;
        let name = match map {
            Base => "MATERIAL_MAP_BASE",
            MetallicRoughness => "MATERIAL_MAP_METALLIC_ROUGHNESS",
            PackedOcclusion => "MATERIAL_MAP_PACKED_OCCLUSION",
            Emission => "MATERIAL_MAP_EMISSION",
            Normal => "MATERIAL_MAP_NORMAL",
            Bump => "MATERIAL_MAP_BUMP",
            Anisotropy => "MATERIAL_MAP_ANISOTROPY",
            Clearcoat => "MATERIAL_MAP_CLEARCOAT",
            CoatRoughness => "MATERIAL_MAP_COAT_ROUGHNESS",
            CoatNormal => "MATERIAL_MAP_COAT_NORMAL",
            Iridescence => "MATERIAL_MAP_IRIDESCENCE",
            IridescenceThickness => "MATERIAL_MAP_IRIDESCENCE_THICKNESS",
            Transmission => "MATERIAL_MAP_TRANSMISSION",
            Thickness => "MATERIAL_MAP_THICKNESS",
            SheenColor => "MATERIAL_MAP_SHEEN_COLOR",
            SheenRoughness => "MATERIAL_MAP_SHEEN_ROUGHNESS",
            DiffuseTransmission => "MATERIAL_MAP_DIFFUSE_TRANSMISSION",
            DiffuseTransmissionColor => "MATERIAL_MAP_DIFFUSE_TRANSMISSION_COLOR",
            Occlusion => "MATERIAL_MAP_OCCLUSION",
            Specular => "MATERIAL_MAP_SPECULAR",
            SpecularColor => "MATERIAL_MAP_SPECULAR_COLOR",
        };
        (name, map.bit())
    })) {
        assert_eq!(
            wgsl_constant(&uniforms, name),
            Some(naga::Literal::U32(value)),
            "{name}"
        );
    }
}

/// The vertex format a shader input of type `inner` reads exactly.
fn vertex_format(inner: &naga::TypeInner) -> wgpu::VertexFormat {
    use naga::{Scalar, TypeInner, VectorSize};
    use wgpu::VertexFormat::*;
    match *inner {
        TypeInner::Scalar(Scalar::U32) => Uint32,
        TypeInner::Scalar(Scalar::F32) => Float32,
        TypeInner::Vector {
            size: VectorSize::Bi,
            scalar: Scalar::F32,
        } => Float32x2,
        TypeInner::Vector {
            size: VectorSize::Tri,
            scalar: Scalar::F32,
        } => Float32x3,
        TypeInner::Vector {
            size: VectorSize::Quad,
            scalar: Scalar::F32,
        } => Float32x4,
        _ => panic!("no vertex format for {inner:?}"),
    }
}

/// Vertex entry point `entry`'s `@location` inputs, from its arguments and
/// their struct members: location, name, format and size in bytes.
fn vertex_inputs(
    module: &naga::Module,
    entry: &str,
) -> Vec<(u32, String, wgpu::VertexFormat, u32)> {
    let entry_point = module
        .entry_points
        .iter()
        .find(|point| point.name == entry && point.stage == naga::ShaderStage::Vertex)
        .unwrap_or_else(|| panic!("no vertex entry point {entry}"));
    let mut inputs = Vec::new();
    let mut input = |binding: &Option<naga::Binding>, name: &Option<String>, ty| {
        if let Some(naga::Binding::Location { location, .. }) = *binding {
            let inner = &module.types[ty].inner;
            inputs.push((
                location,
                name.clone().unwrap_or_default(),
                vertex_format(inner),
                inner.size(module.to_ctx()),
            ));
        }
    };
    for argument in &entry_point.function.arguments {
        match &module.types[argument.ty].inner {
            naga::TypeInner::Struct { members, .. } if argument.binding.is_none() => {
                for member in members {
                    input(&member.binding, &member.name, member.ty);
                }
            }
            _ => input(&argument.binding, &argument.name, argument.ty),
        }
    }
    inputs
}

// An attribute relocated, retyped, renamed or swapped with another on one
// side only, an attribute no shader reads, or a shader input no attribute
// supplies fails here: the inputs come from naga's parse of each entry point
// that reads the buffers, which its pipelines bind together. A layout may
// declare fewer attributes than its record has fields (the scene vertex's
// other fields reach the camera passes through the scene source), so the
// stride is not the inputs' sum.
#[wasm_bindgen_test(unsupported = test)]
fn vertex_layouts_match_wgsl_inputs() {
    use super::vertex::{CASTER_LAYOUT, DRAW_INSTANCE_LAYOUT};
    use crate::shading::programs as view;
    use crate::stages::transparent::{effects, heat, mist};
    let caster = view::CASTER.name;
    let pipelines = [
        (
            &[&DRAW_INSTANCE_LAYOUT, &CASTER_LAYOUT][..],
            &[
                (caster, view::SHADOW_VS_ENTRY),
                (caster, view::SHADOW_UNCLIPPED_VS_ENTRY),
                (caster, view::SHADOW_MASKED_VS_ENTRY),
                (caster, view::SHADOW_MASKED_UNCLIPPED_VS_ENTRY),
                (caster, view::SHADOW_SHADED_MASKED_VS_ENTRY),
                (caster, view::SHADOW_SHADED_MASKED_UNCLIPPED_VS_ENTRY),
            ][..],
        ),
        (
            &[&DRAW_INSTANCE_LAYOUT][..],
            &[
                (view::GEOMETRY.name, view::SOURCE_VS_ENTRY),
                (view::DEPTH_PREPASS.name, view::DEPTH_VS_ENTRY),
                (caster, view::SHADOW_PULLED_VS_ENTRY),
                (caster, view::SHADOW_PULLED_UNCLIPPED_VS_ENTRY),
                (caster, view::SHADOW_PULLED_MASKED_VS_ENTRY),
                (caster, view::SHADOW_PULLED_MASKED_UNCLIPPED_VS_ENTRY),
                (caster, view::SHADOW_PULLED_SHADED_MASKED_VS_ENTRY),
                (caster, view::SHADOW_PULLED_SHADED_MASKED_UNCLIPPED_VS_ENTRY),
            ][..],
        ),
        (
            &[&effects::GLOW_LAYOUT][..],
            &[(effects::GLOW.name, effects::GLOW_VS_ENTRY)][..],
        ),
        (
            &[&heat::HEAT_LAYOUT][..],
            &[
                (heat::HEAT.name, heat::VS_ENTRY),
                (heat::HEAT_WET.name, heat::VS_ENTRY),
            ][..],
        ),
        (
            &[&mist::MIST_LAYOUT][..],
            &[(mist::MIST.name, mist::MIST_VS_ENTRY)][..],
        ),
    ];
    let programs = programs();
    for (layouts, readers) in pipelines {
        let mut read = layouts
            .iter()
            .map(|layout| vec![false; layout.fields.len()])
            .collect::<Vec<_>>();
        for (label, entry) in readers {
            let (_, source) = programs
                .iter()
                .find(|(program, _)| program == label)
                .unwrap_or_else(|| panic!("no program {label}"));
            for (location, name, format, _) in vertex_inputs(&parse(label, source), entry) {
                let (layout, index) = layouts
                    .iter()
                    .enumerate()
                    .find_map(|(layout, buffer)| {
                        let index = buffer
                            .buffer
                            .attributes
                            .iter()
                            .position(|attribute| attribute.shader_location == location)?;
                        Some((layout, index))
                    })
                    .unwrap_or_else(|| {
                        panic!("{label} {entry}: no attribute at @location({location}) {name}")
                    });
                let buffer = layouts[layout];
                assert_eq!(
                    (buffer.fields[index], buffer.buffer.attributes[index].format),
                    (name.as_str(), format),
                    "{label} {entry}: @location({location})"
                );
                read[layout][index] = true;
            }
        }
        for (layout, read) in layouts.iter().zip(&read) {
            let unread: Vec<_> = layout
                .fields
                .iter()
                .zip(read)
                .filter_map(|(field, read)| (!read).then_some(*field))
                .collect();
            assert!(unread.is_empty(), "{readers:?} read no {unread:?}");
        }
    }
}

/// The `group` bindings `source` declares, by variable name.
fn declared_bindings(label: &str, source: &str, group: u32) -> Vec<(String, u32)> {
    let module = parse(label, source);
    module
        .global_variables
        .iter()
        .filter_map(|(_, variable)| {
            let binding = variable.binding.as_ref()?;
            (binding.group == group).then(|| (variable.name.clone().unwrap(), binding.binding))
        })
        .collect()
}

// A binding renumbered on one side only (a bind module's WGSL, the Rust name
// the layouts and groups bind it by, or a layout's entries), a WGSL binding
// with no Rust name, or a Rust name with no WGSL binding fails here: the
// numbers come from naga's parse of the WGSL.
#[wasm_bindgen_test(unsupported = test)]
fn rust_binding_names_match_wgsl_bindings() {
    use super::bind::{
        self, blended, caster, contact_shadow, group0, group1, group2, hardware, shadow_mask,
    };
    let named = [
        (0, "view", group0::VIEW),
        (0, "frame", group0::FRAME),
        (0, "shadow_sampler", group0::SHADOW_SAMPLER),
        (0, "backdrop_map", group0::BACKDROP_MAP),
        (0, "environment_map", group0::ENVIRONMENT_MAP),
        (0, "environment_sampler", group0::ENVIRONMENT_SAMPLER),
        (0, "lookup_tables", group0::LOOKUP_TABLES),
        (0, "lights", group0::LIGHTS),
        (0, "clusters", group0::CLUSTERS),
        (0, "decals", group0::DECALS),
        (0, "decal_atlas", group0::DECAL_ATLAS),
        (0, "decal_sampler", group0::DECAL_SAMPLER),
        (0, "baked", group0::BAKED),
        (0, "collection", group0::COLLECTION),
        (0, "local_shadow_atlas", group0::LOCAL_SHADOW_ATLAS),
        (0, "local_shadows", group0::LOCAL_SHADOWS),
        (0, "directional_shadow_map", group0::DIRECTIONAL_SHADOW_MAP),
        (0, "linear_sampler", group0::LINEAR_SAMPLER),
        (0, "fog_volume", group0::FOG_VOLUME),
        (0, "fog_sampler", group0::FOG_SAMPLER),
        (0, "light_grid", group0::LIGHT_GRID),
        (0, "dynamic_gi_atlas", group0::DYNAMIC_GI_ATLAS),
        (1, "objects", group1::OBJECTS),
        (1, "scene_source", group1::SCENE_SOURCE),
        (1, "scene_instances", group1::SCENE_INSTANCES),
        (1, "object_shader_data", group1::OBJECT_SHADER_DATA),
        (2, "modifiers", group2::MODIFIERS),
        (2, "detail_map", group2::DETAIL_MAP),
        (2, "detail_sampler", group2::DETAIL_SAMPLER),
        (2, "material", group2::MATERIAL),
        (2, "base_map", group2::BASE_MAP),
        (2, "mr_map", group2::MR_MAP),
        (2, "tex_sampler", group2::TEX_SAMPLER),
        (2, "emission_map", group2::EMISSION_MAP),
        (2, "relief_map", group2::RELIEF_MAP),
        (2, "material_bindings", group2::MATERIAL_BINDINGS),
        (2, "anisotropy_map", group2::ANISOTROPY_MAP),
        (2, "clearcoat_map", group2::CLEARCOAT_MAP),
        (2, "coat_roughness_map", group2::COAT_ROUGHNESS_MAP),
        (2, "coat_normal_map", group2::COAT_NORMAL_MAP),
        (2, "iridescence_map", group2::IRIDESCENCE_MAP),
        (
            2,
            "iridescence_thickness_map",
            group2::IRIDESCENCE_THICKNESS_MAP,
        ),
        (2, "transmission_map", group2::TRANSMISSION_MAP),
        (2, "thickness_map", group2::THICKNESS_MAP),
        (2, "sheen_color_map", group2::SHEEN_COLOR_MAP),
        (2, "sheen_roughness_map", group2::SHEEN_ROUGHNESS_MAP),
        (
            2,
            "diffuse_transmission_map",
            group2::DIFFUSE_TRANSMISSION_MAP,
        ),
        (
            2,
            "diffuse_transmission_color_map",
            group2::DIFFUSE_TRANSMISSION_COLOR_MAP,
        ),
        (2, "occlusion_map", group2::OCCLUSION_MAP),
        (2, "specular_map", group2::SPECULAR_MAP),
        (2, "specular_color_map", group2::SPECULAR_COLOR_MAP),
        (2, "shader_params", group2::SHADER_PARAMS),
        (2, "previous_shader_params", group2::PREVIOUS_SHADER_PARAMS),
        (3, "outline_words", super::material_outline::GEOMETRY),
        (3, "ink", super::material_outline::INK),
        (3, "blended_reflections", blended::REFLECTIONS),
        (3, "blended_surface_depth", blended::SURFACE_DEPTH),
        (3, "blended_trace", blended::TRACE),
        (3, "blended_transmission", blended::TRANSMISSION),
        (3, "blended_scene_depth", blended::SCENE_DEPTH),
        (3, "blended_volume_entry", blended::VOLUME_ENTRY),
        (3, "blended_volume_exit", blended::VOLUME_EXIT),
        (3, "blended_volume_second_exit", blended::VOLUME_SECOND_EXIT),
        (3, "caster_positions", caster::POSITIONS),
        (3, "scene_tlas", hardware::SCENE_TLAS),
        (3, "shadow_mask", shadow_mask::MASK),
        (3, "shadow_mask_slots", shadow_mask::SLOTS),
        (3, "contact_shadow_mask", contact_shadow::MASK),
        (3, "caustic_basin", bind::caustics::PARAMS),
        (3, "caustic_light", bind::caustics::VOLUME),
        (
            0,
            "pool",
            crate::stages::opaque::caustics::gpu::bindings::POOL,
        ),
        (
            0,
            "flux",
            crate::stages::opaque::caustics::gpu::bindings::FLUX,
        ),
        (
            0,
            "focused",
            crate::stages::opaque::caustics::gpu::bindings::FOCUSED,
        ),
        (
            0,
            "cells",
            crate::stages::opaque::caustics::gpu::bindings::CELLS,
        ),
        (
            0,
            "authored",
            crate::stages::opaque::caustics::gpu::bindings::AUTHORED,
        ),
    ];
    let numbers = |entries: &[wgpu::BindGroupLayoutEntry]| -> Vec<u32> {
        entries.iter().map(|entry| entry.binding).collect()
    };
    let modified = crate::shading::material::Modifiers {
        detail: true,
        wet: true,
    };
    let layouts = [
        (
            "bind_lit",
            &[&super::BIND_LIT][..],
            0,
            numbers(&bind::lit_entries()),
        ),
        (
            "bind_unlit",
            &[&super::BIND_UNLIT],
            0,
            numbers(&bind::unlit_entries()),
        ),
        (
            "bind_shadow",
            &[&super::BIND_SHADOW],
            0,
            numbers(&bind::uniform_entries()),
        ),
        // Group 1, with a game's shader's instance data (a ShaderParams the
        // default provider declares).
        (
            "bind_scene",
            &[
                &super::BIND_SCENE,
                &super::SCENE_RAYS,
                &super::shader::SHADER_INPUTS_BOUND,
                &super::shader::SHADER_DEFAULT,
            ],
            1,
            numbers(&bind::scene_entries()),
        ),
        // Group 2 on each binding tier, with a game's shader's parameter
        // blocks (a ShaderParams the default provider declares).
        (
            "bind_material",
            &[
                &super::BIND_MATERIAL,
                &super::shader::SHADER_INPUTS_BOUND,
                &super::BIND_SCENE,
                &super::shader::SHADER_DEFAULT,
            ][..],
            2,
            numbers(&group2::material_entries(bind::BindingTier::Basic)),
        ),
        (
            "bind_material_extended",
            &[
                &super::tiers::BIND_MATERIAL_EXTENDED,
                &super::shader::SHADER_INPUTS_BOUND,
                &super::BIND_SCENE,
                &super::shader::SHADER_DEFAULT,
            ],
            2,
            numbers(&group2::material_entries(bind::BindingTier::Extended)),
        ),
        // The blended group 3 on each binding tier.
        (
            "bind_blended",
            &[&super::BIND_BLENDED],
            3,
            numbers(&bind::blended_entries(bind::BindingTier::Basic)),
        ),
        (
            "bind_blended_extended",
            &[&super::tiers::BIND_BLENDED_EXTENDED],
            3,
            numbers(&bind::blended_entries(bind::BindingTier::Extended)),
        ),
        (
            "bind_caster_positions",
            &[&super::BIND_CASTER_POSITIONS],
            3,
            numbers(&bind::caster_positions_entries()),
        ),
        (
            "scene_rays_hardware",
            &[super::RayQueryForm::Baseline.tlas_root()],
            3,
            numbers(&[bind::tlas_entry()]),
        ),
        (
            "water_lookup",
            &[&super::WATER_LOOKUP],
            3,
            numbers(&bind::caustics::entries()),
        ),
        (
            "water_caustics",
            &[&crate::stages::opaque::caustics::PROJECT],
            0,
            {
                let mut all = numbers(&crate::stages::opaque::caustics::gpu::entries(false));
                all.extend(numbers(&crate::stages::opaque::caustics::gpu::entries(
                    true,
                )));
                all.sort_unstable();
                all.dedup();
                all
            },
        ),
        (
            "bind_shadow_mask",
            &[&super::BIND_SHADOW_MASK],
            3,
            numbers(&bind::shadow_mask_entries()),
        ),
        (
            "bind_contact_shadow",
            &[&super::BIND_CONTACT_SHADOW],
            3,
            numbers(&bind::contact_shadow_entries()),
        ),
    ];
    let mut used = vec![false; named.len()];
    let modified_program = super::programs::geometry_program(
        Instance,
        super::programs::GeometryForm::Plain,
        bind::BindingTier::Basic,
        super::programs::ProgramShader::Game(super::shader::tests::FIXTURE),
        false,
        modified,
    );
    for (label, source, group, mut layout) in layouts
        .into_iter()
        .map(|(label, modules, group, layout)| (label, compose(modules), group, layout))
        .chain([
            (
                "material_outline",
                super::programs::geometry_program(
                    Instance,
                    super::programs::GeometryForm::Outline,
                    bind::BindingTier::Basic,
                    super::programs::ProgramShader::Default,
                    false,
                    Default::default(),
                ),
                3,
                {
                    let mut slots = numbers(&bind::blended_entries(bind::BindingTier::Basic));
                    slots.extend(numbers(&super::material_outline::entries()));
                    slots
                },
            ),
            (
                "modified",
                modified_program,
                2,
                numbers(&group2::entries_for(bind::BindingTier::Basic, modified)),
            ),
        ])
    {
        let mut declared = declared_bindings(label, &source, group);
        for (name, binding) in &declared {
            let index = named
                .iter()
                .position(|(named_group, named, _)| *named_group == group && named == name)
                .unwrap_or_else(|| panic!("{label}: group {group} `{name}` has no Rust name"));
            assert_eq!(named[index].2, *binding, "{label}: `{name}`");
            used[index] = true;
        }
        let mut declared: Vec<u32> = declared.drain(..).map(|(_, binding)| binding).collect();
        declared.sort_unstable();
        layout.sort_unstable();
        assert_eq!(layout, declared, "{label}: the Rust layout's bindings");
    }
    for ((group, name, _), used) in named.iter().zip(used) {
        assert!(used, "group {group} `{name}` is declared by no bind module");
    }
}

// The mips a probe holds (LEVELS, which sizes captures, uploads and
// readbacks) and the roughness each mip holds in the shaders that write and
// sample probes come from one constant on each side.
#[wasm_bindgen_test(unsupported = test)]
fn specular_probe_levels_match_rust() {
    let program = parse(
        "probe_prefilter",
        &compose(&[&crate::stages::probe_prefilter::PREFILTER]),
    );
    assert_eq!(
        wgsl_constant(&program, "SPECULAR_PROBE_LEVELS"),
        Some(naga::Literal::U32(crate::baked_specular_probe::LEVELS)),
    );
}

/// A Rust constant and its WGSL twin, `name` in program `program`.
pub(crate) struct Constant {
    pub program: &'static str,
    pub name: &'static str,
    pub value: naga::Literal,
}

impl Constant {
    pub fn new(program: &'static str, name: &'static str, value: naga::Literal) -> Self {
        Self {
            program,
            name,
            value,
        }
    }
}

// A constant or flag bit changed in one language only fails here.
#[wasm_bindgen_test(unsupported = test)]
fn rust_constants_match_wgsl_twins() {
    let max_probes = u32::try_from(crate::baked_specular_probe::MAX_PROBES).unwrap();
    let constants = [
        Constant::new(
            "material_outline",
            "OUTLINE_DIRECTORY_STRIDE",
            naga::Literal::U32(super::material_outline::DIRECTORY_STRIDE as u32),
        ),
        Constant::new(
            "material_outline",
            "OUTLINE_MAX_INCIDENT_FACES",
            naga::Literal::U32(super::material_outline::MAX_INCIDENT_FACES as u32),
        ),
        Constant::new(
            "material_outline",
            "OUTLINE_ZERO_DIRECTION",
            naga::Literal::F32(super::material_outline::ZERO_DIRECTION),
        ),
        Constant::new(
            "water shore",
            "SHORE_SIDE",
            naga::Literal::U32(crate::scene::water::SHORE_SIDE),
        ),
        Constant::new(
            "probe_culling",
            "MAX_PROBES",
            naga::Literal::U32(max_probes),
        ),
        Constant::new(
            "probe_culling",
            "MAX_LIVE_PROBES",
            naga::Literal::U32(crate::content::live_specular_probe::MAX_LIVE_PROBES as u32),
        ),
        Constant::new(
            "geometry",
            "OBJECT_STATIC",
            naga::Literal::U32(crate::shading::uniforms::OBJECT_STATIC),
        ),
        Constant::new(
            "cull",
            "OBJECT_VISIBLE",
            naga::Literal::U32(crate::shading::uniforms::OBJECT_VISIBLE),
        ),
        Constant::new(
            "cull",
            "OBJECT_CAPTURE_VISIBLE",
            naga::Literal::U32(crate::shading::uniforms::OBJECT_CAPTURE_VISIBLE),
        ),
        Constant::new(
            "cull",
            "OBJECT_DEFORMING",
            naga::Literal::U32(crate::shading::uniforms::OBJECT_DEFORMING),
        ),
        Constant::new(
            "geometry",
            "OBJECT_HAS_OVERRIDE",
            naga::Literal::U32(crate::shading::uniforms::OBJECT_HAS_OVERRIDE),
        ),
        Constant::new(
            "geometry",
            "OBJECT_OVERRIDE_BLENDED",
            naga::Literal::U32(crate::shading::uniforms::OBJECT_OVERRIDE_BLENDED),
        ),
        Constant::new(
            "geometry",
            "OBJECT_MIRRORED",
            naga::Literal::U32(crate::shading::uniforms::OBJECT_MIRRORED),
        ),
        Constant::new(
            "geometry",
            "OBJECT_GI_STRUCTURAL",
            naga::Literal::U32(crate::shading::uniforms::OBJECT_GI_STRUCTURAL),
        ),
        Constant::new(
            "geometry",
            "OBJECT_PREVIOUS_MIRRORED",
            naga::Literal::U32(crate::shading::uniforms::OBJECT_PREVIOUS_MIRRORED),
        ),
        Constant::new(
            "cull",
            "LOD_PIXELS",
            naga::Literal::F32(crate::shading::lod::LOD_PIXELS),
        ),
        Constant::new(
            "cull",
            "LOD_ROUNDING",
            naga::Literal::F32(crate::shading::lod::LOD_ROUNDING),
        ),
        Constant::new(
            "geometry",
            "SHADOW_CASCADE_OVERLAP",
            naga::Literal::F32(crate::view::cascades::SHADOW_CASCADE_OVERLAP),
        ),
    ]
    .into_iter()
    .chain(super::lights::constants())
    .chain(super::clusters::constants())
    .chain(super::samplers::constants())
    .chain(super::map_uvs::constants())
    .chain([
        Constant::new(
            "voxelize",
            "VOXEL_BRICK",
            naga::Literal::U32(super::dynamic_gi::BRICK),
        ),
        Constant::new(
            "voxel_sections",
            "VOXEL_CULL_WIDTH",
            naga::Literal::U32(voxel_buffers::CULL_WIDTH),
        ),
        Constant::new(
            "voxel_filter",
            "VOXEL_MIP_WIDTH",
            naga::Literal::U32(voxel_buffers::MIP_WIDTH),
        ),
        Constant::new(
            "voxelize",
            "VOXEL_SUM_WORDS",
            naga::Literal::U32(voxel_buffers::SUM_WORDS),
        ),
        Constant::new(
            "dynamic_gi_sample",
            "VOXEL_LAST_MIP",
            naga::Literal::U32(super::dynamic_gi::MIPS - 1),
        ),
    ])
    .chain(super::vertex::constants())
    .chain(super::culling::constants())
    .chain(super::packed_vertex::constants())
    .chain(crate::scene::lookup_tables::constants())
    .chain(crate::scene::rays::constants())
    .chain(crate::shading::deformation::constants())
    .chain(crate::scene::probe_grid::constants())
    .chain(crate::stages::reflections::source::constants())
    .chain(crate::stages::reflections::probe_culling::constants())
    .chain(crate::stages::reflections::world::classify::constants())
    .chain(crate::stages::reflections::velvet::constants())
    .chain(crate::stages::exposure::constants())
    .chain(crate::stages::outline::constants())
    .chain(crate::stages::post::local_exposure::constants())
    .chain(crate::stages::opaque::ambient_occlusion::constants())
    .chain(crate::stages::fog::constants())
    .chain(super::shadow_mask::constants())
    .chain(super::sky::constants())
    .chain(crate::stages::sky::constants());
    // Each program is parsed once, however many constants it holds: parsing
    // a composed program per constant took this test past ten seconds.
    let programs = programs();
    let mut parsed = std::collections::HashMap::new();
    let mut module_of = |program: &str| -> std::rc::Rc<naga::Module> {
        let (label, source) = programs
            .iter()
            .find(|(label, _)| *label == program)
            .unwrap_or_else(|| panic!("no program {program}"));
        parsed
            .entry(*label)
            .or_insert_with(|| std::rc::Rc::new(parse(label, source)))
            .clone()
    };
    for constant in constants {
        assert_eq!(
            wgsl_constant(&module_of(constant.program), constant.name),
            Some(constant.value),
            "{}",
            constant.name
        );
    }
    for (program, name, value) in super::sky::vector_constants() {
        let module = module_of(program);
        let (_, constant) = module
            .constants
            .iter()
            .find(|(_, constant)| constant.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("no constant {name}"));
        let naga::Expression::Compose { ref components, .. } =
            module.global_expressions[constant.init]
        else {
            panic!("{name} is not a vector of literals");
        };
        let components: Vec<_> = components
            .iter()
            .map(|&component| module.global_expressions[component].clone())
            .collect();
        let expected: Vec<_> = value
            .iter()
            .map(|&value| naga::Expression::Literal(naga::Literal::F32(value)))
            .collect();
        assert_eq!(components, expected, "{name}");
    }
}

// Use the material compiler so both physical bindings and their accessors
// come from the same specialization as a moving, shaded ocean.
fn ocean_access() -> String {
    use super::shader::{
        self,
        resources::{Kind, Usage},
    };
    let mut source = String::from(
        "
struct ShaderParams { unused: vec4f }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {
    var out=v;
    out.position+=shader_vertex_0(ctx,v.position,0.).displacement;
    return out;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {
    var out=s;
    out.normal=shader_input_0(ctx.position,0.).normal;
    return out;
}",
    );
    shader::validate(
        &mut source,
        Usage::Material(super::bind::BindingTier::Basic),
        &[Kind::Ocean],
        &wgpu::Limits::default(),
    )
    .unwrap();
    compose(&[&shader::SHADER_CONTRACT]) + &source
}

#[wasm_bindgen_test(unsupported = test)]
fn ocean_storage_layouts_match_the_dispatch_and_draw() {
    use crate::content::ocean::{CELL_BYTES, HEADER_BYTES};
    use naga::{AddressSpace, StorageAccess, TypeInner};
    let compute = parse("ocean", &crate::stages::ocean::program());
    let access = parse("ocean access", &ocean_access());
    let binding = |module: &naga::Module, group, slot, writable| {
        let (_, var) = module
            .global_variables
            .iter()
            .find(|(_, v)| {
                v.binding
                    .as_ref()
                    .is_some_and(|b| b.group == group && b.binding == slot)
            })
            .unwrap();
        let AddressSpace::Storage { access } = var.space else {
            panic!("expected storage")
        };
        assert_eq!(access.contains(StorageAccess::STORE), writable);
        var.ty
    };
    let stride = |module: &naga::Module, ty| {
        let TypeInner::Array { stride, .. } = module.types[ty].inner else {
            panic!("expected array")
        };
        stride as usize
    };
    assert_eq!(
        stride(&compute, binding(&compute, 0, 0, false)),
        size_of::<[f32; 4]>()
    );
    assert_eq!(stride(&compute, binding(&compute, 0, 1, true)), CELL_BYTES);
    for (module, group, slot) in [
        (&compute, 0, 2),
        (&access, 1, super::bind::group1::OBJECT_SHADER_DATA + 1),
        (&access, 1, super::bind::group1::OBJECT_SHADER_DATA + 2),
    ] {
        let ty = binding(module, group, slot, group == 0);
        let TypeInner::Struct { members, .. } = &module.types[ty].inner else {
            panic!("expected surface")
        };
        assert_eq!(members[1].offset as usize, HEADER_BYTES);
        assert_eq!(stride(module, members[1].ty), CELL_BYTES);
    }
}

// The dry material can already fill all 16 sampled slots. Ask wgpu to
// create the actual wet layout on a device limited to WebGPU's floor.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn basic_wet_blend_fits_a_fragment_texture() {
    use super::{bind, shader};
    use shader::resources::{self, Kind, Usage};
    let Some(adapter) = crate::test_support::adapter() else {
        return;
    };
    let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let tier = bind::BindingTier::Basic;
    let usage = Usage::Material(tier);
    let mut source = String::from(
        r#"
struct ShaderParams { unused:vec4f }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {return v;}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {
 var out=s;
 out.base_color=shader_input_0(vec2u());
 return out;
}
"#,
    );
    let shader = shader::validate(
        &mut source,
        usage,
        &[Kind::Texture(wgpu::TextureViewDimension::D2)],
        &device.limits(),
    )
    .unwrap();
    // Detail alone must fit the same last slot. With both inputs a
    // registration must fail before wgpu sees a 17-texture pipeline.
    let modified = super::material::Modifiers {
        detail: true,
        wet: true,
    };
    assert!(matches!(
        resources::check_limits(
            usage,
            shader.inputs.iter().copied(),
            &device.limits(),
            modified
        ),
        Err(crate::shader::ShaderError::Limit {
            resource: "sampled textures per stage",
            ..
        })
    ));
    let _ = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Basic wet blended material with detail"),
        bind_group_layouts: &[
            Some(&bind::water_frame(&device, true)),
            Some(&bind::scene(&device)),
            Some(&bind::group2::modified_layout(&device, tier, modified)),
            Some(&bind::blended(&device, tier)),
        ],
        immediate_size: 0,
    });
    let _ = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Basic wet blended material with a fragment input"),
        bind_group_layouts: &[
            Some(&bind::water_frame(&device, true)),
            Some(&resources::layout(&device, usage, &shader.inputs)),
            Some(&bind::group2::material(&device, tier)),
            Some(&bind::blended(&device, tier)),
        ],
        immediate_size: 0,
    });
}

#[wasm_bindgen_test(unsupported = test)]
fn scatter_geometry_validates_on_basic() {
    use super::bind::BindingTier::Basic;
    use super::programs::{
        GeometryForm::Plain, GeometrySource::Scatter, ProgramShader::Game, caster_program,
        geometry_program,
    };
    let game = Game(crate::shading::shader::tests::FIXTURE);
    for source in [
        geometry_program(Scatter, Plain, Basic, game, false, Default::default()),
        caster_program(Scatter, Basic, game, false, Default::default()),
    ] {
        let module = parse("scatter", &source);
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    }
}
