//! The contracts a game's module is validated against
//! (`validate`): a material shader's (the shader contract) and an HDR
//! effect's or a ray emission shader's. Each specifies the functions, its
//! parameter limit, what it is parsed against and composed into, and the
//! names it may not take.
use super::super::bind::BindingTier;
use super::super::programs::{
    GeometryForm,
    GeometrySource::{Instance, Scatter},
    ProgramShader, caster_program, geometry_program,
};
use super::super::{hdr_effect, sky_layer};
use super::SHADER_DEFAULT;
use super::validate::CONTRACT_FUNCTIONS;
use super::{CONTRACT_NAMES, SHADER_SCENE_DEPTH_NONE, SHADER_TYPES};
use crate::content::shader::{HDR_EFFECT_PARAMS_MAX_BYTES, SHADER_PARAMS_MAX_BYTES};
use std::collections::HashSet;
use std::sync::OnceLock;

/// A function a contract has a game's module define: its name, its
/// arguments' and result's types, and how the contract writes it.
pub(super) struct Function {
    pub name: &'static str,
    pub arguments: [Type; 3],
    pub result: Type,
    pub expected: &'static str,
}

/// A type a contract's function takes or returns.
#[derive(Clone, Copy)]
pub(super) enum Type {
    /// A struct the contract declares.
    Named(&'static str),
    /// The module's parameter block.
    Params,
    Vec2F32,
    Vec3F32,
    Vec4F32,
}

/// What a contract asks of a game's module and composes it into.
pub(super) struct Contract {
    /// What the module defines, its parameter block first.
    pub names: &'static [&'static str],
    /// How the contract writes the parameter block.
    pub params_expected: &'static str,
    /// The contract's functions, which the module calls and does not define.
    pub provided: &'static [&'static str],
    pub functions: &'static [Function],
    /// The most bytes its parameter block may take.
    pub max_params: u32,
    /// The modules the game's module is parsed against alone.
    pub context: &'static [&'static super::super::Module],
    /// Every program a device of a tier composes the module into, by label.
    pub programs: fn(BindingTier, &str) -> Vec<(String, String)>,
    /// The names SGL3D's programs declare that the module may not.
    pub reserved: fn() -> &'static HashSet<String>,
}

// Only the signature is visible during isolated validation. Complete
// programs resolve the helper against PBR without exposing private symbols.
static FILTER_SIGNATURE: super::super::Module = super::super::Module {
    name: "filter_signature",
    source: "fn sgl_filter_roughness(roughness:f32,normal_variance:f32)->f32{return roughness;}",
    deps: &[],
};

/// A material shader's contract (the shader contract).
pub(super) static MATERIAL: Contract = Contract {
    names: &CONTRACT_NAMES,
    params_expected: "struct ShaderParams { ... }",
    provided: &CONTRACT_FUNCTIONS,
    functions: &[
        Function {
            name: "material_vertex",
            arguments: [
                Type::Named("MaterialVertex"),
                Type::Named("VertexContext"),
                Type::Params,
            ],
            result: Type::Named("MaterialVertex"),
            expected: VERTEX_EXPECTED,
        },
        Function {
            name: "material_surface",
            arguments: [
                Type::Named("MaterialSurface"),
                Type::Named("SurfaceContext"),
                Type::Params,
            ],
            result: Type::Named("MaterialSurface"),
            expected: SURFACE_EXPECTED,
        },
    ],
    max_params: SHADER_PARAMS_MAX_BYTES,
    context: &[&SHADER_TYPES, &SHADER_SCENE_DEPTH_NONE, &FILTER_SIGNATURE],
    programs: |tier, source| programs(tier, ProgramShader::Game(source)),
    reserved: reserved_names,
};

pub(super) static GLOW: Contract = Contract {
    names: &["GlowParams", "glow_fragment"],
    params_expected: "struct GlowParams { ... }",
    provided: &[],
    functions: &[Function {
        name: "glow_fragment",
        arguments: [Type::Vec4F32, Type::Named("GlowContext"), Type::Params],
        result: Type::Vec4F32,
        expected: "fn glow_fragment(color:vec4f,ctx:GlowContext,params:GlowParams)->vec4f",
    }],
    max_params: SHADER_PARAMS_MAX_BYTES,
    context: &[&super::super::glow::CONTEXT],
    programs: |_, source| {
        [false, true]
            .map(|wet| {
                (
                    format!("glow wet={wet}"),
                    super::super::glow::program(Some(source), wet),
                )
            })
            .into()
    },
    reserved: || {
        static NAMES: OnceLock<HashSet<String>> = OnceLock::new();
        NAMES.get_or_init(|| {
            let mut names = HashSet::new();
            let identity = "struct GlowParams{value:f32}
 fn glow_fragment(c:vec4f,x:GlowContext,p:GlowParams)->vec4f{return c;}";
            for (_, program) in (GLOW.programs)(BindingTier::Basic, identity) {
                let module = naga::front::wgsl::parse_str(&program)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&program)));
                names.extend(module_names(&module));
            }
            for &name in GLOW.names {
                names.remove(name);
            }
            names
        })
    },
};

/// An HDR effect's contract.
pub(super) static HDR_EFFECT: Contract = Contract {
    names: &hdr_effect::CONTRACT_NAMES,
    params_expected: "struct EffectParams { ... }",
    provided: &hdr_effect::CONTRACT_FUNCTIONS,
    functions: &[Function {
        name: "hdr_effect",
        arguments: [Type::Vec3F32, Type::Named("EffectContext"), Type::Params],
        result: Type::Vec3F32,
        expected: EFFECT_EXPECTED,
    }],
    max_params: HDR_EFFECT_PARAMS_MAX_BYTES,
    context: &[&hdr_effect::HDR_EFFECT_INPUTS_NONE],
    programs: |_, source| vec![("HDR effect".into(), hdr_effect::program(source))],
    reserved: effect_reserved_names,
};

const VERTEX_EXPECTED: &str = "fn material_vertex(v: MaterialVertex, ctx: VertexContext, params: ShaderParams) -> MaterialVertex";
const SURFACE_EXPECTED: &str = "fn material_surface(s: MaterialSurface, ctx: SurfaceContext, params: ShaderParams) -> MaterialSurface";
const EFFECT_EXPECTED: &str =
    "fn hdr_effect(color: vec3<f32>, ctx: EffectContext, params: EffectParams) -> vec3<f32>";

/// Every program a device of `tier` composes `shader` into, by label: the
/// geometry program of each form that differs (`GeometryForm::distinct`)
/// and the caster program, with the occlusion and specular maps' fallback
/// provider. Their sampling provider (`Variant::occlusion_specular`), which
/// a game's module may also be composed with, differs only in that
/// provider's function bodies, which name SGL3D's declarations alone, all
/// of them reserved from a game's module (`reserved_names`), so a module
/// these programs accept is accepted there too; the layout tests validate
/// those programs with a game's module.
fn programs(tier: BindingTier, shader: ProgramShader<'_>) -> Vec<(String, String)> {
    use crate::shading::programs::CameraShadows::{ContactMask, ShadowMask};
    // The plain form also checks the superset of both optional material
    // providers' declarations, including their reserved binding names.
    let mut programs = vec![(
        "geometry".to_owned(),
        geometry_program(
            Instance,
            GeometryForm::Plain,
            tier,
            shader,
            false,
            crate::shading::material::Modifiers {
                detail: true,
                wet: true,
            },
        ),
    )];
    programs.push((
        "material outline".to_owned(),
        geometry_program(
            Instance,
            GeometryForm::Outline,
            tier,
            shader,
            false,
            Default::default(),
        ),
    ));
    for (label, shadows) in [
        ("geometry with the shadow mask", ShadowMask),
        // The wet provider declares a superset of the dry names. Include
        // its globals in registration without adding another validation pass.
        ("geometry with the contact mask", ContactMask.water()),
    ] {
        let form = GeometryForm::Camera { shadows };
        programs.push((
            label.to_owned(),
            geometry_program(Instance, form, tier, shader, false, Default::default()),
        ));
    }
    if GeometryForm::Blended.distinct(tier, shader) {
        programs.push((
            "blended geometry".to_owned(),
            geometry_program(
                Instance,
                GeometryForm::Blended,
                tier,
                shader,
                false,
                Default::default(),
            ),
        ));
    }
    programs.push((
        "wet blended geometry".to_owned(),
        geometry_program(
            Instance,
            GeometryForm::WaterBlended,
            tier,
            shader,
            false,
            Default::default(),
        ),
    ));
    programs.push((
        "depth prepass".to_owned(),
        geometry_program(
            Instance,
            GeometryForm::Depth,
            tier,
            shader,
            false,
            Default::default(),
        ),
    ));
    programs.push((
        "casters".to_owned(),
        caster_program(Instance, tier, shader, false, Default::default()),
    ));
    programs
}

/// The names SGL3D's programs on a device of either binding tier declare
/// at module scope, but those a game's module defines: each program parsed
/// with the default provider's text where a game's module goes. Both
/// tiers', so a module one tier accepts never takes a name the other's
/// programs declare. Found once.
fn reserved_names() -> &'static HashSet<String> {
    static NAMES: OnceLock<HashSet<String>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let mut names = HashSet::new();
        let tiers = [BindingTier::Basic, BindingTier::Extended];
        let shader = ProgramShader::Game(SHADER_DEFAULT.source);
        for (label, program) in tiers.into_iter().flat_map(|tier| programs(tier, shader)) {
            let module = naga::front::wgsl::parse_str(&program)
                .unwrap_or_else(|error| panic!("{label}: {}", error.message()));
            names.extend(module_names(&module));
        }
        // The scatter caster also declares the compact placement and
        // direct-indexed local entry points. One tier owns the same names.
        let source = caster_program(
            Scatter,
            BindingTier::Basic,
            shader,
            false,
            Default::default(),
        );
        names.extend(module_names(
            &naga::front::wgsl::parse_str(&source).unwrap(),
        ));
        for name in CONTRACT_NAMES {
            names.remove(name);
        }
        names
    })
}

/// The names an HDR effect's program declares at module scope, but those
/// a game's module defines: the program parsed with an effect that returns
/// its colour. Found once.
fn effect_reserved_names() -> &'static HashSet<String> {
    static NAMES: OnceLock<HashSet<String>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let program = hdr_effect::program(hdr_effect::IDENTITY);
        let module = naga::front::wgsl::parse_str(&program)
            .unwrap_or_else(|error| panic!("HDR effect: {}", error.message()));
        let mut names = module_names(&module);
        for name in hdr_effect::CONTRACT_NAMES {
            names.remove(name);
        }
        names
    })
}

/// The names `module` declares at module scope.
fn module_names(module: &naga::Module) -> HashSet<String> {
    let mut names = HashSet::new();
    let name = |name: &Option<String>| name.clone();
    names.extend(module.types.iter().filter_map(|(_, ty)| name(&ty.name)));
    names.extend(module.constants.iter().filter_map(|(_, c)| name(&c.name)));
    names.extend(module.overrides.iter().filter_map(|(_, o)| name(&o.name)));
    names.extend(
        module
            .global_variables
            .iter()
            .filter_map(|(_, variable)| name(&variable.name)),
    );
    names.extend(module.functions.iter().filter_map(|(_, f)| name(&f.name)));
    names.extend(module.entry_points.iter().map(|entry| entry.name.clone()));
    names
}

static EMISSION_CONTEXT: super::super::Module = super::super::Module {
    name: "ray_emission_context",
    source: "struct RayEmissionContext { time:f32, phase:f32, }",
    deps: &[],
};

pub(crate) fn emission_program(source: &str) -> String {
    format!(
        "{}\n{source}\n{}",
        EMISSION_CONTEXT.source,
        sgl_post_fx::embed_wgsl!("ray_emission.wgsl")
    )
}

pub(super) static EMISSION: Contract = Contract {
    names: &["RayEmissionParams", "ray_emission"],
    params_expected: "struct RayEmissionParams { ... }",
    provided: &[],
    functions: &[Function {
        name: "ray_emission",
        arguments: [
            Type::Vec2F32,
            Type::Named("RayEmissionContext"),
            Type::Params,
        ],
        result: Type::Vec3F32,
        expected: "fn ray_emission(uv: vec2<f32>, ctx: RayEmissionContext, params: RayEmissionParams) -> vec3<f32>",
    }],
    max_params: SHADER_PARAMS_MAX_BYTES,
    context: &[&EMISSION_CONTEXT],
    programs: |_, source| vec![("ray emission".into(), emission_program(source))],
    reserved: || {
        static NAMES: OnceLock<HashSet<String>> = OnceLock::new();
        NAMES.get_or_init(|| {
            let program = emission_program(
                "struct RayEmissionParams { value: f32 }
                 fn ray_emission(uv:vec2f,c:RayEmissionContext,p:RayEmissionParams)->vec3f {
                     return vec3f(0.);
                 }",
            );
            let mut names = module_names(&naga::front::wgsl::parse_str(&program).unwrap());
            for name in EMISSION.names {
                names.remove(*name);
            }
            names
        })
    },
};

pub(super) static SKY_LAYER: Contract = Contract {
    names: &["SkyLayerParams", "sky_layer"],
    params_expected: "struct SkyLayerParams { ... }",
    provided: &[],
    functions: &[Function {
        name: "sky_layer",
        arguments: [Type::Vec3F32, Type::Named("SkyLayerContext"), Type::Params],
        result: Type::Vec3F32,
        expected: "fn sky_layer(base_sky: vec3f, ctx: SkyLayerContext, params: SkyLayerParams) -> vec3f",
    }],
    max_params: crate::shader::SKY_LAYER_PARAMS_MAX_BYTES,
    context: &[&sky_layer::CONTEXT],
    programs: |_, source| {
        [&sky_layer::BACKDROP, &sky_layer::SKY_ENVIRONMENT]
            .map(|root| (root.name.to_owned(), sky_layer::program(root, source)))
            .into()
    },
    reserved: || {
        static NAMES: OnceLock<HashSet<String>> = OnceLock::new();
        NAMES.get_or_init(|| {
            let mut names = HashSet::new();
            for (_, program) in (SKY_LAYER.programs)(BindingTier::Basic, sky_layer::IDENTITY) {
                names.extend(module_names(
                    &naga::front::wgsl::parse_str(&program).unwrap(),
                ));
            }
            for name in SKY_LAYER.names {
                names.remove(*name);
            }
            names
        })
    },
};
