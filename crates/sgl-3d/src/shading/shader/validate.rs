//! What `Scene::add_shader` and `Scene::add_hdr_effect` check of a game's
//! module before they accept it, so that no program created from an
//! accepted module later fails WGSL validation: no directive (it cannot
//! follow SGL3D's library) and no name SGL3D's programs declare; that it
//! parses against its contract alone, which leaves SGL3D's other
//! declarations unknown to it; that it declares only constants, structs,
//! aliases and functions, among them its parameter block and functions as
//! the contract gives them, without `discard`, with counted loops within
//! the budget (`sgl_wgsl`), derivatives only in uniform control flow
//! (`derivatives`) and parameters within the contract's limit; and that
//! every program the device's tier composes it into (`programs`) parses
//! and validates with the naga wgpu creates its modules with. One validator
//! for materials, glow, sky layers, HDR effects and procedural ray emission
//! (`Contract`). Bevy 9d12036 validates a
//! material's shader only when wgpu creates its module and logs the error
//! (crates/bevy_render/src/render_resource/pipeline_cache.rs 133–180);
//! validating at the add returns it to the game instead.
use super::super::bind::BindingTier;
use super::super::compose;
use super::super::programs::GAME_MODULE_HEADER;
use super::calls::reaches;
use super::contracts::{Contract, HDR_EFFECT, MATERIAL, Type};
use super::derivatives;
use super::resources::{self, Input, Kind, Usage};
use super::tokens::{declared_names, leading_directive, tokens};
use crate::content::shader::{ForbiddenItem, ShaderError, ShaderParamField, ShaderParamsLayout};
use std::collections::HashSet;

/// What validation learns of an accepted module.
#[derive(Clone, Debug)]
pub(crate) struct ValidatedShader {
    pub layout: ShaderParamsLayout,
    pub inputs: Vec<Input>,
    pub may_coat: bool,
    /// `material_surface` reaches `scene_volume_path`, itself or through a
    /// function it calls: the shader reads its volume path, so its blended
    /// materials' meshes are drawn into the volume layers.
    pub reads_volume_path: bool,
    /// One of its functions reads the frame's time from a context
    /// (`reads_time`), so what it does may change from frame to frame.
    pub reads_time: bool,
    pub vertex_reads_time: bool,
    /// `material_surface` reads `SurfaceContext::sun_dir` or
    /// `SurfaceContext::sun_color`, itself or through a helper it calls.
    pub reads_sun: bool,
}

/// The four fragment-only depth functions followed by the pure filter.
pub(super) const CONTRACT_FUNCTIONS: [&str; 5] = [
    "scene_depth_available",
    "scene_depth",
    "scene_depth_behind",
    VOLUME_PATH,
    "sgl_filter_roughness",
];

/// The predeclared types naga 30 resolves (`front::wgsl::parse::conv`,
/// `map_predeclared_type`) that its `keywords::wgsl::BUILTIN_IDENTIFIERS`
/// leaves out: WGSL's vector and matrix aliases, and naga's 16-bit integers
/// and ray query types.
const PREDECLARED_TYPES: [&str; 34] = [
    "i16",
    "u16",
    "vec2i",
    "vec3i",
    "vec4i",
    "vec2u",
    "vec3u",
    "vec4u",
    "vec2f",
    "vec3f",
    "vec4f",
    "vec2h",
    "vec3h",
    "vec4h",
    "mat2x2f",
    "mat2x3f",
    "mat2x4f",
    "mat3x2f",
    "mat3x3f",
    "mat3x4f",
    "mat4x2f",
    "mat4x3f",
    "mat4x4f",
    "mat2x2h",
    "mat2x3h",
    "mat2x4h",
    "mat3x2h",
    "mat3x3h",
    "mat3x4h",
    "mat4x2h",
    "mat4x3h",
    "mat4x4h",
    "RayDesc",
    "RayIntersection",
];

/// The scene depth function that measures a volume's path.
const VOLUME_PATH: &str = "scene_volume_path";

/// The validator wgpu creates modules with (`ValidationFlags::all()`), with
/// the capabilities SGL3D's programs need and nothing more, so a game's
/// module reaches no feature a device may lack: cube array textures, and
/// WGSL's core `pack2x16float` and `unpack2x16float`, which the G-buffer's
/// ambient split packs with (`gbuffer.wgsl`) and which wgpu grants every
/// WebGPU-compliant adapter (`DownlevelFlags::SHADER_F16_IN_F32`).
pub(crate) fn validator() -> naga::valid::Validator {
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::CUBE_ARRAY_TEXTURES
            | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
    )
}

/// What the checks common to both contracts learn of a module that passed
/// those before its parameter block's layout and its programs.
struct Parsed {
    module: naga::Module,
    info: naga::valid::ModuleInfo,
    params: naga::Handle<naga::Type>,
}

/// Validate untrusted source in isolation before composing the real inputs.
pub(crate) fn validate(
    source: &mut String,
    usage: Usage,
    kinds: &[Kind],
    limits: &wgpu::Limits,
) -> Result<ValidatedShader, ShaderError> {
    let (contract, tier) = match usage {
        Usage::Material(tier) => (&MATERIAL, tier),
        Usage::Glow(tier) => (&super::contracts::GLOW, tier),
        Usage::Effect => (&HDR_EFFECT, BindingTier::Basic),
    };
    let signatures = resources::signatures(kinds, usage);
    let Parsed {
        module,
        info,
        params,
    } = parse_checked(contract, source, &signatures)?;
    if matches!(usage, Usage::Material(_))
        && let Some(function) = reaches(&module, "material_vertex", &CONTRACT_FUNCTIONS[..4])
    {
        return Err(ShaderError::SceneDepthInVertex { function });
    }
    let inputs = resources::compose(&module, &info, source, kinds, usage, limits)?;
    Ok(ValidatedShader {
        layout: finish(contract, source, tier, &module, params)?,
        inputs,
        may_coat: matches!(usage, Usage::Material(_))
            && changes_output(&module, "material_surface", |field| field == "clearcoat"),
        reads_volume_path: matches!(usage, Usage::Material(_))
            && reaches(&module, "material_surface", &[VOLUME_PATH]).is_some(),
        reads_time: matches!(usage, Usage::Material(_)) && reads_time(&module, &info, None),
        vertex_reads_time: matches!(usage, Usage::Material(_))
            && reads_time(&module, &info, Some("material_vertex")),
        reads_sun: matches!(usage, Usage::Material(_)) && reads_sun(&module, &info),
    })
}

/// The checks of `contract` on `source` up to its parameter block's layout
/// and its programs.
fn parse_checked(
    contract: &Contract,
    source: &str,
    signatures_wgsl: &str,
) -> Result<Parsed, ShaderError> {
    let tokens = tokens(source);
    if let Some(directive) = leading_directive(&tokens) {
        return Err(ShaderError::Forbidden {
            item: ForbiddenItem::Directive,
            name: directive,
        });
    }
    let reserved = (contract.reserved)();
    let declared = declared_names(&tokens);
    // WGSL lets a module-scope declaration shadow a predeclared type,
    // enumerant or built-in function, and naga resolves the module's own
    // first, so a game's `smoothstep` would replace the one SGL3D's
    // programs call: those names are SGL3D's too.
    let builtin = |name: &String| {
        naga::keywords::wgsl::BUILTIN_IDENTIFIERS.contains(&name.as_str())
            || PREDECLARED_TYPES.contains(&name.as_str())
    };
    if let Some(name) = declared
        .iter()
        .find(|name| reserved.contains(*name) || builtin(name))
    {
        return Err(ShaderError::NameTaken { name: name.clone() });
    }
    // Missing before parsing, where an undeclared parameter block the
    // functions name would read as an unknown name.
    if let Some(&name) = contract
        .names
        .iter()
        .find(|&&name| !declared.iter().any(|declared| declared == name))
    {
        return Err(ShaderError::MissingFunction { name });
    }
    let module = parse_against_contract(contract, source, signatures_wgsl)?;
    let info = validator()
        .validate(&module)
        .map_err(|error| validation(&error))?;
    forbidden(&module)?;
    let params = signatures(contract, &module)?;
    let game = |name: &str| !contract.provided.contains(&name);
    for (_, function) in module.functions.iter() {
        let name = function.name.clone().unwrap_or_default();
        if !game(&name) {
            continue;
        }
        if any_statement(&function.body, &|stmt| {
            matches!(stmt, naga::Statement::Kill)
        }) {
            return Err(ShaderError::Discard { function: name });
        }
    }
    sgl_wgsl::check_loops(&module, |name, _| game(name)).map_err(|error| match error {
        sgl_wgsl::LoopError::Unbounded { function } => ShaderError::UnboundedLoop { function },
        sgl_wgsl::LoopError::OverBudget {
            function,
            iterations,
        } => ShaderError::LoopBudget {
            function,
            iterations,
        },
    })?;
    derivatives::check(&module, game)?;
    Ok(Parsed {
        module,
        info,
        params,
    })
}

/// The parameter block's layout of `module`, within `contract`'s limit,
/// once every program a device of `tier` composes `source` into parses and
/// validates.
fn finish(
    contract: &Contract,
    source: &str,
    tier: BindingTier,
    module: &naga::Module,
    params: naga::Handle<naga::Type>,
) -> Result<ShaderParamsLayout, ShaderError> {
    let layout = params_layout(module, params, contract.max_params)?;
    for (label, program) in (contract.programs)(tier, source) {
        let module =
            naga::front::wgsl::parse_str(&program).map_err(|error| ShaderError::Validate {
                message: format!("{label}: {}", error.message()),
            })?;
        validator()
            .validate(&module)
            .map_err(|error| validation(&error))?;
    }
    Ok(layout)
}

/// Whether a function of `module`, the game's or the contract's, reads the
/// `time` or `phase` member of a `VertexContext` or `SurfaceContext`, by
/// value or through a pointer. Displacement restricts the search to the
/// vertex call graph. Raster keeps the conservative test, as Godot b130438
/// marks a material animated where
/// its code reads TIME (`is_animated()`, scene_shader_forward_clustered.cpp
/// 250–252). Every read of a struct member is an access by constant index.
fn reads_time(module: &naga::Module, info: &naga::valid::ModuleInfo, root: Option<&str>) -> bool {
    reads_context(module, info, root, |context, member| {
        matches!(context, "VertexContext" | "SurfaceContext") && matches!(member, "time" | "phase")
    })
}

/// Whether `material_surface`, itself or through a function it calls, reads
/// `sun_dir` or `sun_color` of a `SurfaceContext`, by value or through a
/// pointer.
fn reads_sun(module: &naga::Module, info: &naga::valid::ModuleInfo) -> bool {
    reads_context(module, info, Some("material_surface"), |context, member| {
        context == "SurfaceContext" && matches!(member, "sun_dir" | "sun_color")
    })
}

/// Resolve member reads through local copies, pointers and helper calls,
/// ignoring write-only pointer accesses such as `var copy = ctx; copy.sun_color = ...;`.
/// With a root, ignore reads in functions the entry point cannot reach.
pub(super) fn reads_context(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    root: Option<&str>,
    reads: impl Fn(&str, &str) -> bool,
) -> bool {
    let matches_member = |ty: naga::Handle<naga::Type>, index: u32| {
        let ty = match module.types[ty].inner {
            naga::TypeInner::Pointer { base, .. } => base,
            _ => ty,
        };
        let naga::TypeInner::Struct { members, .. } = &module.types[ty].inner else {
            return false;
        };
        let Some(context) = module.types[ty].name.as_deref() else {
            return false;
        };
        members
            .get(index as usize)
            .and_then(|member| member.name.as_deref())
            .is_some_and(|member| reads(context, member))
    };
    module.functions.iter().any(|(handle, function)| {
        let info = &info[handle];
        function
            .expressions
            .iter()
            .any(|(expr_handle, expression)| {
                let naga::Expression::AccessIndex { base, index } = *expression else {
                    return false;
                };
                let (matched, is_pointer) = match &info[base].ty {
                    naga::proc::TypeResolution::Handle(ty) => (
                        matches_member(*ty, index),
                        matches!(module.types[*ty].inner, naga::TypeInner::Pointer { .. }),
                    ),
                    naga::proc::TypeResolution::Value(naga::TypeInner::Pointer {
                        base, ..
                    }) => (matches_member(*base, index), true),
                    naga::proc::TypeResolution::Value(_) => (false, false),
                };
                matched
                    && (!is_pointer
                        || pointer_access_is_read(module, function, expr_handle, &mut Vec::new()))
            })
            && root.is_none_or(|root| {
                let name = function.name.as_deref().unwrap_or_default();
                name == root || reaches(module, root, &[name]).is_some()
            })
    })
}

/// Whether a pointer `AccessIndex` (or pointer `FunctionArgument`) handle is
/// ever read (loaded, used in an atomic/uniform load, or passed to a callee
/// that reads that parameter) rather than only written through
/// `Statement::Store`.
fn pointer_access_is_read(
    module: &naga::Module,
    function: &naga::Function,
    root: naga::Handle<naga::Expression>,
    visited: &mut Vec<(naga::Handle<naga::Function>, u32)>,
) -> bool {
    let mut derived = vec![root];
    for (handle, expr) in function.expressions.iter() {
        match *expr {
            naga::Expression::Access { base, index } => {
                if derived.contains(&index) {
                    return true;
                }
                if derived.contains(&base) {
                    derived.push(handle);
                }
            }
            naga::Expression::AccessIndex { base, .. } => {
                if derived.contains(&base) {
                    derived.push(handle);
                }
            }
            _ if expression_uses_any(expr, &derived) => return true,
            _ => {}
        }
    }
    block_reads_any(module, &function.body, &derived, visited)
}

fn function_arg_is_read(
    module: &naga::Module,
    callee: naga::Handle<naga::Function>,
    arg_index: u32,
    visited: &mut Vec<(naga::Handle<naga::Function>, u32)>,
) -> bool {
    if visited.contains(&(callee, arg_index)) {
        return true;
    }
    visited.push((callee, arg_index));
    let func = &module.functions[callee];
    let read = func.expressions.iter().any(|(handle, expr)| {
        matches!(*expr, naga::Expression::FunctionArgument(index) if index == arg_index)
            && pointer_access_is_read(module, func, handle, visited)
    });
    visited.pop();
    read
}

fn expression_uses_any(
    expr: &naga::Expression,
    handles: &[naga::Handle<naga::Expression>],
) -> bool {
    let has = |h: naga::Handle<naga::Expression>| handles.contains(&h);
    match expr {
        naga::Expression::Load { pointer } => has(*pointer),
        naga::Expression::ArrayLength(h)
        | naga::Expression::Unary { expr: h, .. }
        | naga::Expression::Splat { value: h, .. }
        | naga::Expression::Swizzle { vector: h, .. }
        | naga::Expression::As { expr: h, .. }
        | naga::Expression::Relational { argument: h, .. }
        | naga::Expression::Derivative { expr: h, .. }
        | naga::Expression::RayQueryGetIntersection { query: h, .. } => has(*h),
        naga::Expression::Compose { components, .. } => components.iter().any(|&c| has(c)),
        naga::Expression::Binary { left, right, .. } => has(*left) || has(*right),
        naga::Expression::Select {
            condition,
            accept,
            reject,
        } => has(*condition) || has(*accept) || has(*reject),
        naga::Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => has(*arg) || arg1.is_some_and(has) || arg2.is_some_and(has) || arg3.is_some_and(has),
        naga::Expression::ImageSample {
            image,
            sampler,
            coordinate,
            array_index,
            offset,
            depth_ref,
            ..
        } => {
            has(*image)
                || has(*sampler)
                || has(*coordinate)
                || array_index.is_some_and(has)
                || offset.is_some_and(has)
                || depth_ref.is_some_and(has)
        }
        naga::Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            has(*image)
                || has(*coordinate)
                || array_index.is_some_and(has)
                || sample.is_some_and(has)
                || level.is_some_and(has)
        }
        naga::Expression::ImageQuery { image, .. } => has(*image),
        _ => false,
    }
}

fn block_reads_any(
    module: &naga::Module,
    block: &naga::Block,
    handles: &[naga::Handle<naga::Expression>],
    visited: &mut Vec<(naga::Handle<naga::Function>, u32)>,
) -> bool {
    let has = |h: naga::Handle<naga::Expression>| handles.contains(&h);
    block.iter().any(|stmt| match stmt {
        naga::Statement::Emit(_)
        | naga::Statement::Break
        | naga::Statement::Continue
        | naga::Statement::Kill
        | naga::Statement::ControlBarrier(_)
        | naga::Statement::MemoryBarrier(_) => false,
        naga::Statement::Block(inner) => block_reads_any(module, inner, handles, visited),
        naga::Statement::If {
            condition,
            accept,
            reject,
        } => {
            has(*condition)
                || block_reads_any(module, accept, handles, visited)
                || block_reads_any(module, reject, handles, visited)
        }
        naga::Statement::Switch { selector, cases } => {
            has(*selector)
                || cases
                    .iter()
                    .any(|c| block_reads_any(module, &c.body, handles, visited))
        }
        naga::Statement::Loop {
            body,
            continuing,
            break_if,
        } => {
            break_if.is_some_and(has)
                || block_reads_any(module, body, handles, visited)
                || block_reads_any(module, continuing, handles, visited)
        }
        naga::Statement::Return { value } => value.is_some_and(has),
        naga::Statement::Store { value, .. } => has(*value),
        naga::Statement::Call {
            function: callee,
            arguments,
            ..
        } => arguments.iter().enumerate().any(|(idx, &arg)| {
            has(arg) && function_arg_is_read(module, *callee, idx as u32, visited)
        }),
        naga::Statement::Atomic { pointer, value, .. } => has(*pointer) || has(*value),
        naga::Statement::WorkGroupUniformLoad { pointer, .. } => has(*pointer),
        naga::Statement::ImageStore {
            image,
            coordinate,
            array_index,
            value,
        } => has(*image) || has(*coordinate) || array_index.is_some_and(has) || has(*value),
        naga::Statement::ImageAtomic {
            image,
            coordinate,
            array_index,
            value,
            ..
        } => has(*image) || has(*coordinate) || array_index.is_some_and(has) || has(*value),
        naga::Statement::RayQuery { query, .. } => has(*query),
        naga::Statement::RayPipelineFunction(_) => false,
        naga::Statement::SubgroupBallot { predicate, .. } => predicate.is_some_and(has),
        naga::Statement::SubgroupCollectiveOperation { argument, .. } => has(*argument),
        naga::Statement::SubgroupGather { argument, .. } => has(*argument),
        naga::Statement::CooperativeStore { target, .. } => has(*target),
    })
}

/// Isolated Naga check of `reads_sun` against the material contract alone, for
/// fast classification tests without composing every geometry program variant.
#[cfg(test)]
pub(super) fn material_reads_sun(source: &str) -> Result<bool, ShaderError> {
    let Parsed { module, info, .. } = parse_checked(&MATERIAL, source, "")?;
    Ok(reads_sun(&module, &info))
}

/// A validation error with what it holds, outermost first.
fn validation(error: &dyn std::error::Error) -> ShaderError {
    let mut message = error.to_string();
    let mut source = error.source();
    while let Some(inner) = source {
        message.push_str(": ");
        message.push_str(&inner.to_string());
        source = inner.source();
    }
    ShaderError::Validate { message }
}

/// `source` composed after `contract`'s modules and the functions it may
/// call, parsed: a parse error placed in the game's source.
fn parse_against_contract(
    contract: &Contract,
    source: &str,
    signatures: &str,
) -> Result<naga::Module, ShaderError> {
    let mut program = compose(contract.context);
    program.push_str(signatures);
    program.push_str(GAME_MODULE_HEADER);
    let before = program.matches('\n').count() as u32;
    program.push_str(source);
    program.push('\n');
    naga::front::wgsl::parse_str(&program).map_err(|error| {
        let (line, column) = error
            .location(&program)
            .filter(|location| location.line_number > before)
            .map_or((0, 0), |location| {
                (location.line_number - before, location.line_position)
            });
        ShaderError::Parse {
            message: error.message().to_owned(),
            line,
            column,
        }
    })
}

/// Refuses a module-scope variable, binding, override or entry point.
fn forbidden(module: &naga::Module) -> Result<(), ShaderError> {
    let named = |name: &Option<String>| name.clone().unwrap_or_default();
    if let Some(entry) = module.entry_points.first() {
        return Err(ShaderError::Forbidden {
            item: ForbiddenItem::EntryPoint,
            name: entry.name.clone(),
        });
    }
    if let Some((_, variable)) = module.global_variables.iter().next() {
        let item = if variable.binding.is_some() {
            ForbiddenItem::Binding
        } else {
            ForbiddenItem::Variable
        };
        return Err(ShaderError::Forbidden {
            item,
            name: named(&variable.name),
        });
    }
    if let Some((_, constant)) = module.overrides.iter().next() {
        return Err(ShaderError::Forbidden {
            item: ForbiddenItem::Override,
            name: named(&constant.name),
        });
    }
    Ok(())
}

/// The named type `name`.
fn named_type(module: &naga::Module, name: &str) -> Option<naga::Handle<naga::Type>> {
    module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some(name))
        .map(|(handle, _)| handle)
}

/// `contract`'s parameter block a struct, and its functions with the
/// contract's signatures. Returns the parameter block.
fn signatures(
    contract: &Contract,
    module: &naga::Module,
) -> Result<naga::Handle<naga::Type>, ShaderError> {
    let name = contract.names[0];
    let params = named_type(module, name).ok_or(ShaderError::MissingFunction { name })?;
    if !matches!(module.types[params].inner, naga::TypeInner::Struct { .. }) {
        return Err(ShaderError::Signature {
            name,
            expected: contract.params_expected,
        });
    }
    let of = |ty: Type| match ty {
        Type::Named(name) => named_type(module, name),
        Type::Params => Some(params),
        vector @ (Type::Vec2F32 | Type::Vec3F32 | Type::Vec4F32) => module
            .types
            .iter()
            .find(|(_, ty)| {
                ty.name.is_none()
                    && ty.inner
                        == naga::TypeInner::Vector {
                            size: if matches!(vector, Type::Vec2F32) {
                                naga::VectorSize::Bi
                            } else if matches!(vector, Type::Vec4F32) {
                                naga::VectorSize::Quad
                            } else {
                                naga::VectorSize::Tri
                            },
                            scalar: naga::Scalar::F32,
                        }
            })
            .map(|(handle, _)| handle),
    };
    for function in contract.functions {
        let name = function.name;
        let (_, declared) = module
            .functions
            .iter()
            .find(|(_, declared)| declared.name.as_deref() == Some(name))
            .ok_or(ShaderError::MissingFunction { name })?;
        let arguments: Vec<_> = declared
            .arguments
            .iter()
            .map(|argument| Some(argument.ty))
            .collect();
        let expected: Vec<_> = function.arguments.iter().map(|&ty| of(ty)).collect();
        let result = declared.result.as_ref().map(|result| result.ty);
        if expected.iter().any(Option::is_none)
            || arguments != expected
            || result.is_none()
            || result != of(function.result)
        {
            return Err(ShaderError::Signature {
                name,
                expected: function.expected,
            });
        }
    }
    Ok(params)
}

fn any_statement(block: &naga::Block, test: &impl Fn(&naga::Statement) -> bool) -> bool {
    use naga::Statement as S;
    block.iter().any(|stmt| {
        test(stmt)
            || match stmt {
                S::Block(inner) => any_statement(inner, test),
                S::If { accept, reject, .. } => {
                    any_statement(accept, test) || any_statement(reject, test)
                }
                S::Switch { cases, .. } => cases.iter().any(|case| any_statement(&case.body, test)),
                S::Loop {
                    body, continuing, ..
                } => any_statement(body, test) || any_statement(continuing, test),
                _ => false,
            }
    })
}

/// Recognise the contract's pass-through and copy-and-edit idioms. A
/// reconstructed result, a returned helper result or an escaping pointer
/// may change any field. Never infer preservation from spelling alone.
pub(super) fn changes_output(
    module: &naga::Module,
    entry: &str,
    relevant: impl Fn(&str) -> bool,
) -> bool {
    use naga::{Expression as E, Statement as S};
    let (_, f) = module
        .functions
        .iter()
        .find(|(_, f)| f.name.as_deref() == Some(entry))
        .unwrap();
    let naga::TypeInner::Struct { members, .. } = &module.types[f.arguments[0].ty].inner else {
        unreachable!()
    };
    let expr = &f.expressions;
    let argument = |id| matches!(expr[id], E::FunctionArgument(0));
    let loaded_local = |id| {
        if let E::Load { pointer } = expr[id]
            && let E::LocalVariable(local) = expr[pointer]
            && f.local_variables[local].ty == f.arguments[0].ty
        {
            Some(local)
        } else {
            None
        }
    };
    // A direct copy must dominate every read. Track only unconditional
    // initialisers before control flow or a load of the whole result.
    let mut copies = HashSet::new();
    for stmt in f.body.iter() {
        match *stmt {
            S::Store { pointer, value } if argument(value) => {
                if let E::LocalVariable(local) = expr[pointer] {
                    copies.insert(local);
                }
            }
            S::Emit(ref range) if range.clone().any(|id| loaded_local(id).is_some()) => break,
            S::Block(_) | S::If { .. } | S::Switch { .. } | S::Loop { .. } | S::Return { .. } => {
                break;
            }
            _ => {}
        }
    }
    // Strip vector component and array accesses down to the field of
    // the returned struct. Passing a pointer can write through a helper.
    let touches = |mut id| {
        let mut field = None;
        loop {
            match expr[id] {
                E::AccessIndex { base, index } => {
                    id = base;
                    field = Some(index as usize);
                }
                E::Access { base, .. } => id = base,
                E::LocalVariable(local) if copies.contains(&local) => {
                    return field.is_none_or(|i| relevant(members[i].name.as_deref().unwrap()));
                }
                _ => return false,
            }
        }
    };
    any_statement(&f.body, &|stmt| match *stmt {
        S::Return { value: Some(id) } => {
            !argument(id) && !loaded_local(id).is_some_and(|local| copies.contains(&local))
        }
        S::Store { pointer, value } => !argument(value) && touches(pointer),
        S::Call { ref arguments, .. } => arguments.iter().copied().any(touches),
        _ => false,
    })
}

/// `params`' layout as naga lays out WGSL's host-shareable structs, which a
/// uniform block takes when it meets the uniform rules the programs'
/// validation checks; within `max` bytes.
fn params_layout(
    module: &naga::Module,
    params: naga::Handle<naga::Type>,
    max: u32,
) -> Result<ShaderParamsLayout, ShaderError> {
    let mut layouter = naga::proc::Layouter::default();
    layouter
        .update(module.to_ctx())
        .map_err(|error| validation(&error))?;
    let naga::TypeInner::Struct { members, span } = &module.types[params].inner else {
        unreachable!("the parameter block was found a struct");
    };
    if *span > max {
        return Err(ShaderError::ParamsTooLarge { size: *span, max });
    }
    Ok(ShaderParamsLayout {
        size: *span,
        fields: members
            .iter()
            .map(|member| ShaderParamField {
                name: member.name.clone().unwrap_or_default(),
                offset: member.offset,
                size: layouter[member.ty].size,
            })
            .collect(),
    })
}

pub(crate) fn validate_emission(source: &str) -> Result<(ShaderParamsLayout, bool), ShaderError> {
    let contract = &super::contracts::EMISSION;
    let parsed = parse_checked(contract, source, "")?;
    let animated = reads_context(&parsed.module, &parsed.info, None, |context, _| {
        context == "RayEmissionContext"
    });
    let layout = finish(
        contract,
        source,
        BindingTier::Basic,
        &parsed.module,
        parsed.params,
    )?;
    Ok((layout, animated))
}

pub(crate) fn validate_sky_layer(source: &str) -> Result<(ShaderParamsLayout, bool), ShaderError> {
    let contract = &super::contracts::SKY_LAYER;
    let parsed = parse_checked(contract, source, "")?;
    // Entry-point validation only sees reachable helpers. The layer
    // contract applies to the entire isolated module.
    if parsed.module.types.iter().any(|(_, ty)| {
        matches!(
            ty.inner,
            naga::TypeInner::Image { .. } | naga::TypeInner::Sampler { .. }
        )
    }) {
        return Err(ShaderError::Validate {
            message: "sky layers cannot use textures or samplers".into(),
        });
    }
    for (_, function) in parsed.module.functions.iter() {
        if function
            .expressions
            .iter()
            .any(|(_, expr)| matches!(expr, naga::Expression::Derivative { .. }))
        {
            return Err(ShaderError::Validate {
                message: format!(
                    "sky layers cannot take derivatives in {}",
                    function.name.as_deref().unwrap_or_default()
                ),
            });
        }
    }
    let animated = reads_context(
        &parsed.module,
        &parsed.info,
        Some("sky_layer"),
        |context, member| context == "SkyLayerContext" && matches!(member, "time" | "phase"),
    );
    let layout = finish(
        contract,
        source,
        BindingTier::Basic,
        &parsed.module,
        parsed.params,
    )?;
    Ok((layout, animated))
}
