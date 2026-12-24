//! The programs that rasterise scene geometry: the geometry program, whose
//! entry points every camera and probe-capture pass is created with, and the
//! caster program of every shadow view, with the entry points their
//! pipelines name. `view::pipelines` creates its pipelines from them; they
//! are the shading layer's so that the scene can compose and validate the
//! same programs (specs/sgl3d-architecture.md, Shader contract).
use super::Module;
use super::bind::BindingTier;
use super::material::Modifiers;
use super::shader::{
    SHADER_DEFAULT, SHADER_INPUTS_BOUND, SHADER_INPUTS_NONE, SHADER_SCENE_DEPTH,
    SHADER_SCENE_DEPTH_NONE,
};

/// The material shader a program composes: SGL3D's default provider, whose
/// functions return their argument, or a game's module
/// (`Scene::add_shader`), composed last, after the parameter blocks it reads
/// (`shading::shader`).
#[derive(Clone, Copy, Debug)]
pub(crate) enum ProgramShader<'a> {
    Default,
    Game(&'a str),
}

/// What marks where a game's module starts in a program it is composed
/// into.
pub(crate) const GAME_MODULE_HEADER: &str = "\n// ---- module game shader\n";

/// The source of a draw’s raster placement and material inputs.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum GeometrySource {
    #[default]
    Instance,
    Scatter,
}

/// `roots` composed with `shader`: the default provider and no binding of
/// its inputs, or the bindings of its parameter blocks and instance data
/// and the game's module after them.
pub(crate) fn compose_shaded(
    provider: GeometrySource,
    roots: &[&'static Module],
    shader: ProgramShader<'_>,
    caustics: bool,
    water_fog: bool,
    modifiers: Modifiers,
) -> String {
    let mut all = roots.to_vec();
    if provider == GeometrySource::Scatter {
        all.push(&super::scatter::STORAGE);
        if roots.iter().any(|r| std::ptr::eq(*r, &CASTER)) {
            static LOCAL: Module = Module {
                name: "scatter_local",
                source: sgl_post_fx::embed_wgsl!("scatter_local.wgsl"),
                deps: &[],
            };
            all.push(&LOCAL);
        }
    }
    if modifiers != Modifiers::default() {
        all.push(&MODIFIERS);
    }
    all.push(if modifiers.detail {
        &DETAIL
    } else {
        &NO_DETAIL
    });
    all.push(if modifiers.wet { &WETNESS } else { &DRY });
    if caustics {
        all.push(&super::WATER_PARAMS);
    }
    if water_fog {
        all.push(&super::WATER_OPTICS);
    }
    let compose = |roots: &[&'static Module]| {
        super::compose_with(roots, |module| {
            if provider == GeometrySource::Scatter && std::ptr::eq(module, &super::BIND_SCENE) {
                sgl_post_fx::embed_wgsl!("scatter_raster.wgsl")
            } else if caustics && std::ptr::eq(module, &super::WATER_RADIANCE) {
                super::WATER_LOOKUP.source
            } else if water_fog && std::ptr::eq(module, &super::FRAME_FOG) {
                sgl_post_fx::embed_wgsl!("water_fog.wgsl")
            } else {
                module.source
            }
        })
    };
    match shader {
        ProgramShader::Default => {
            all.extend([&SHADER_DEFAULT, &SHADER_INPUTS_NONE]);
            compose(&all)
        }
        ProgramShader::Game(source) => {
            all.push(&SHADER_INPUTS_BOUND);
            let mut program = compose(&all);
            program.push_str(GAME_MODULE_HEADER);
            program.push_str(source);
            program.push('\n');
            program
        }
    }
}

static MODIFIERS: Module = Module {
    name: "material_modifiers",
    source: sgl_post_fx::embed_wgsl!("material_modifiers.wgsl"),
    deps: &[],
};
static DETAIL: Module = Module {
    name: "material_detail",
    source: sgl_post_fx::embed_wgsl!("material_detail.wgsl"),
    deps: &[],
};
static NO_DETAIL: Module = Module {
    name: "material_detail_none",
    source: "fn material_detail(i:Fragment,front:bool,base:SurfaceNormalSample)->SurfaceNormalSample{return base;}",
    deps: &[],
};
static WETNESS: Module = Module {
    name: "material_wetness",
    source: sgl_post_fx::embed_wgsl!("material_wetness.wgsl"),
    deps: &[],
};
static DRY: Module = Module {
    name: "material_dry",
    source: "const MATERIAL_WET:bool=false;\nfn material_wetness(base:MaterialSurface)->MaterialSurface{return base;}",
    deps: &[],
};

/// Where the camera lighting's surfaces take their shadows from beside the
/// maps: one mask at most, bound at the pass's group 3.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CameraShadows {
    /// The maps alone.
    Maps,
    /// The lights the ray-traced shadow mask holds, from it
    /// (`shading::bind::shadow_mask`).
    ShadowMask,
    /// The directional light with the frame's cascades, the lesser of its
    /// cascades and the contact mask (`shading::bind::contact_shadow`).
    ContactMask,
    WaterMaps,
    WaterShadowMask,
    WaterContactMask,
}

impl CameraShadows {
    pub fn water(self) -> Self {
        match self {
            Self::Maps => Self::WaterMaps,
            Self::ShadowMask => Self::WaterShadowMask,
            Self::ContactMask => Self::WaterContactMask,
            wet => wet,
        }
    }
    pub fn has_water(self) -> bool {
        self.water() == self
    }
}

/// Which geometry program a pass draws with: the one every pass but the
/// opaque stage's camera lighting (fused or two-pass) and the camera's blended
/// draws takes; the camera lighting pass's with what it binds at its group 3:
/// the shadow mask's provider while ray-traced shadows run, or the contact
/// provider while contact shadows run; and the blended draws', which on the
/// Extended binding tier give a game's shader the opaque depth
/// (shader_scene_depth.wgsl).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum GeometryForm {
    Outline,
    Plain,
    Depth,
    Camera { shadows: CameraShadows },
    Blended,
    WaterBlended,
}

impl GeometryForm {
    /// Whether this form's program on a device of `tier` with `shader`
    /// differs from the plain one: the camera lighting's with a mask, and
    /// the blended draws' only for a game's shader on the Extended tier.
    pub fn distinct(self, tier: BindingTier, shader: ProgramShader<'_>) -> bool {
        match self {
            Self::Plain => false,
            Self::Outline | Self::Depth | Self::WaterBlended => true,
            Self::Camera { shadows } => shadows != CameraShadows::Maps,
            Self::Blended => {
                tier == BindingTier::Extended && matches!(shader, ProgramShader::Game(_))
            }
        }
    }
}

/// Scene geometry's camera and probe-capture passes. A program composes it
/// with one shadow-mask provider, one contact provider,
/// one material-map provider and one transmission provider
/// (`geometry_program`).
static OUTLINE: Module = Module {
    name: "material_outline",
    source: sgl_post_fx::embed_wgsl!("material_outline.wgsl"),
    deps: &[&GEOMETRY, &super::material_outline::PROJECTION],
};
pub(crate) static GEOMETRY: Module = Module {
    name: "geometry",
    source: sgl_post_fx::embed_wgsl!("geometry.wgsl"),
    deps: &[
        &super::BIND_LIT,
        &super::BIND_SCENE,
        &super::BIND_MATERIAL,
        &super::BIND_BLENDED,
        &super::GBUFFER,
        &super::VERTEX,
        &super::VERTEX_PULL,
        &super::SURFACE,
        &super::SURFACE_RASTER,
        &super::FRAME_FOG,
        &super::TEMPORAL_MASKS,
        &super::TRANSMISSION,
        &super::MATERIAL_SHADER,
    ],
};
/// The fused form's opaque depth prepass, pulling 12-byte rigid positions
/// from group 3 (`PULLED_CASTER_POSITION`).
pub(crate) static DEPTH_PREPASS: Module = Module {
    name: "depth_prepass",
    source: sgl_post_fx::embed_wgsl!("depth_prepass.wgsl"),
    deps: &[
        &super::BIND_LIT,
        &super::BIND_SCENE,
        &super::SCENE_RAYS,
        &super::VERTEX_PULL,
        &super::MATERIAL_SURFACE_RASTER,
        &super::PULLED_CASTER_POSITION,
        &super::MATERIAL_SHADER,
    ],
};
/// The entry points the geometry passes' pipelines are created with, from
/// either geometry program: the vertex all share and each pass's fragment.
pub(crate) const SOURCE_VS_ENTRY: &str = "source_vs";
pub(crate) const FS_ENTRY: &str = "fs";
pub(crate) const STABLE_FS_ENTRY: &str = "stable_fs";
pub(crate) const STABLE_LEGACY_FS_ENTRY: &str = "stable_legacy_fs";
pub(crate) const ANISOTROPY_FS_ENTRY: &str = "anisotropy_fs";
pub(crate) const SOURCE_FS_ENTRY: &str = "source_fs";
pub(crate) const FUSED_OPAQUE_FS_ENTRY: &str = "fused_opaque_fs";
/// The fused form's depth prepass: an opaque material's vertices by
/// position alone, a masked one's coverage.
pub(crate) const DEPTH_VS_ENTRY: &str = "depth_vs";
pub(crate) const DEPTH_MASKED_FS_ENTRY: &str = "depth_masked_fs";
pub(crate) const BLENDED_DEPTH_FS_ENTRY: &str = "blended_depth_fs";
pub(crate) const BLENDED_FS_ENTRY: &str = "blended_fs";
pub(crate) const BLENDED_MASKED_FS_ENTRY: &str = "blended_masked_fs";
pub(crate) const RECEIVER_FS_ENTRY: &str = "receiver_fs";
pub(crate) const TEMPORAL_COMPOSITION_FS_ENTRY: &str = "temporal_composition_fs";
pub(crate) const PLANAR_COVERAGE_FS_ENTRY: &str = "planar_coverage_fs";
/// The volume layers' fragments, each keeping one side
/// (`view::pipelines::GeometryPass::VolumeEntry` and its siblings).
pub(crate) const VOLUME_ENTRY_FS_ENTRY: &str = "volume_entry_fs";
pub(crate) const VOLUME_EXIT_FS_ENTRY: &str = "volume_exit_fs";
pub(crate) const VOLUME_SECOND_EXIT_FS_ENTRY: &str = "volume_second_exit_fs";

/// The geometry program of `form` on a device of `tier` with `shader`:
/// `GEOMETRY` with the shadow mask's provider for a camera form with the
/// shadow mask, else with the provider that holds no slot; the contact
/// provider for a camera form with the contact mask, else the one that
/// leaves the maps alone; the tier's material-map and transmission
/// providers; the occlusion and specular provider that samples those maps
/// where `occlusion_specular` (`view::pipelines::Variant::occlusion_specular`),
/// else their fallbacks'; and the scene depth provider of a game's shader's
/// blended draws on the Extended tier, else none.
pub(crate) fn geometry_program(
    provider: GeometrySource,
    form: GeometryForm,
    tier: BindingTier,
    shader: ProgramShader<'_>,
    occlusion_specular: bool,
    modifiers: Modifiers,
) -> String {
    if form == GeometryForm::Depth {
        return compose_shaded(
            provider,
            &[
                &DEPTH_PREPASS,
                super::material_provider(tier),
                super::occlusion_specular_provider(tier, occlusion_specular),
                &SHADER_SCENE_DEPTH_NONE,
            ],
            shader,
            false,
            false,
            modifiers,
        );
    }
    let shadows = match form {
        GeometryForm::Camera { shadows } => shadows,
        _ => CameraShadows::Maps,
    };
    let mask = if matches!(
        shadows,
        CameraShadows::ShadowMask | CameraShadows::WaterShadowMask
    ) {
        &super::SHADOW_MASK
    } else {
        &super::SHADOW_MASK_NONE
    };
    let contact = if matches!(
        shadows,
        CameraShadows::ContactMask | CameraShadows::WaterContactMask
    ) {
        &super::CONTACT_SHADOW
    } else {
        &super::CONTACT_SHADOW_NONE
    };
    let depth = if matches!(form, GeometryForm::Blended | GeometryForm::WaterBlended)
        && GeometryForm::Blended.distinct(tier, shader)
    {
        &SHADER_SCENE_DEPTH
    } else {
        &SHADER_SCENE_DEPTH_NONE
    };
    compose_shaded(
        provider,
        &[
            if form == GeometryForm::Outline {
                &OUTLINE
            } else {
                &GEOMETRY
            },
            mask,
            contact,
            super::material_provider(tier),
            super::occlusion_specular_provider(tier, occlusion_specular),
            super::transmission_provider(tier),
            depth,
        ],
        shader,
        shadows.has_water(),
        form == GeometryForm::WaterBlended,
        modifiers,
    )
}

/// The directional and local-light shadow casters.
pub(crate) static CASTER: Module = Module {
    name: "caster",
    source: sgl_post_fx::embed_wgsl!("caster.wgsl"),
    deps: &[
        &super::BIND_SHADOW,
        &super::BIND_SCENE,
        &super::SCENE_RAYS,
        &super::VERTEX_PULL,
        &super::MATERIAL_SURFACE_RASTER,
        &super::PULLED_CASTER_POSITION,
        &super::MATERIAL_SHADER,
    ],
};
/// The entry points the casters' pipelines are created with: a vertex for
/// each way a caster's vertices arrive and its depth is clipped, and the
/// fragments that clamp depth or cut out masked texels.
pub(crate) const SHADOW_VS_ENTRY: &str = "shadow_vs";
pub(crate) const SHADOW_UNCLIPPED_VS_ENTRY: &str = "shadow_unclipped_vs";
pub(crate) const SHADOW_MASKED_VS_ENTRY: &str = "shadow_masked_vs";
pub(crate) const SHADOW_MASKED_UNCLIPPED_VS_ENTRY: &str = "shadow_masked_unclipped_vs";
pub(crate) const SHADOW_PULLED_VS_ENTRY: &str = "shadow_pulled_vs";
pub(crate) const SHADOW_PULLED_UNCLIPPED_VS_ENTRY: &str = "shadow_pulled_unclipped_vs";
pub(crate) const SHADOW_PULLED_MASKED_VS_ENTRY: &str = "shadow_pulled_masked_vs";
pub(crate) const SHADOW_PULLED_MASKED_UNCLIPPED_VS_ENTRY: &str =
    "shadow_pulled_masked_unclipped_vs";
pub(crate) const SHADOW_PAIRED_VS_ENTRY: &str = "shadow_paired_vs";
pub(crate) const SHADOW_PAIRED_UNCLIPPED_VS_ENTRY: &str = "shadow_paired_unclipped_vs";
pub(crate) const SHADOW_UNCLIPPED_FS_ENTRY: &str = "shadow_unclipped_fs";
pub(crate) const SHADOW_MASKED_FS_ENTRY: &str = "shadow_masked_fs";
pub(crate) const SHADOW_MASKED_UNCLIPPED_FS_ENTRY: &str = "shadow_masked_unclipped_fs";
/// A masked material's casters where it has a shader, whose surface
/// function gives their coverage.
pub(crate) const SHADOW_SHADED_MASKED_VS_ENTRY: &str = "shadow_shaded_masked_vs";
pub(crate) const SHADOW_SHADED_MASKED_UNCLIPPED_VS_ENTRY: &str =
    "shadow_shaded_masked_unclipped_vs";
pub(crate) const SHADOW_PULLED_SHADED_MASKED_VS_ENTRY: &str = "shadow_pulled_shaded_masked_vs";
pub(crate) const SHADOW_PULLED_SHADED_MASKED_UNCLIPPED_VS_ENTRY: &str =
    "shadow_pulled_shaded_masked_unclipped_vs";
pub(crate) const SHADOW_SHADED_MASKED_FS_ENTRY: &str = "shadow_shaded_masked_fs";
pub(crate) const SHADOW_SHADED_MASKED_UNCLIPPED_FS_ENTRY: &str =
    "shadow_shaded_masked_unclipped_fs";

/// The caster program with `shader`, with the occlusion and specular
/// provider `geometry_program` takes for `occlusion_specular`: a shader's
/// masked casters evaluate its material whole.
pub(crate) fn caster_program(
    provider: GeometrySource,
    tier: BindingTier,
    shader: ProgramShader<'_>,
    occlusion_specular: bool,
    modifiers: Modifiers,
) -> String {
    compose_shaded(
        provider,
        &[
            &CASTER,
            super::material_provider(tier),
            super::occlusion_specular_provider(tier, occlusion_specular),
            &SHADER_SCENE_DEPTH_NONE,
        ],
        shader,
        false,
        false,
        modifiers,
    )
}
