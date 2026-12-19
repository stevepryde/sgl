//! A game's material shader (`Scene::add_shader`; specs/sgl3d-architecture.md,
//! Shader contract): the contract's WGSL module, the providers a program
//! composes in place of a game's module or beside it, and the validation
//! that refuses a module before any program is created from it
//! (`validate`).
use super::Module;

mod calls;
mod contracts;
mod derivatives;
mod loops;
pub(crate) mod resources;
mod tokens;
mod validate;
pub(crate) use contracts::emission_program;
pub(crate) use validate::{validate, validate_emission, validate_sky_layer};

/// The structs a game's module takes and returns.
pub(crate) static SHADER_TYPES: Module = Module {
    name: "shader_contract",
    source: sgl_post_fx::embed_wgsl!("shader_contract.wgsl"),
    deps: &[&super::VIEW_DEPTH],
};
/// The executable material contract. Validation uses only SHADER_TYPES
/// and a signature so that private PBR declarations stay inaccessible.
pub(crate) static SHADER_CONTRACT: Module = Module {
    name: "shader_filter",
    source: sgl_post_fx::embed_wgsl!("shader_filter.wgsl"),
    deps: &[&SHADER_TYPES, &super::PBR],
};
/// The default provider: `ShaderParams` and functions that return their
/// argument, composed by every program of a material without a shader.
pub(crate) static SHADER_DEFAULT: Module = Module {
    name: "shader_default",
    source: sgl_post_fx::embed_wgsl!("shader_default.wgsl"),
    deps: &[&SHADER_TYPES],
};
/// The inputs of the default provider's programs: a zero parameter block
/// and zero instance data, no binding.
pub(crate) static SHADER_INPUTS_NONE: Module = Module {
    name: "shader_inputs_none",
    source: sgl_post_fx::embed_wgsl!("shader_inputs_none.wgsl"),
    deps: &[],
};
/// The inputs of a game's shader's programs: group 2's two parameter blocks
/// and group 1's instance shader data.
pub(crate) static SHADER_INPUTS_BOUND: Module = Module {
    name: "shader_inputs_bound",
    source: sgl_post_fx::embed_wgsl!("shader_inputs_bound.wgsl"),
    deps: &[],
};
/// The scene depth provider of every pass but a game's shader's blended
/// draws on the Extended binding tier: none available.
pub(crate) static SHADER_SCENE_DEPTH_NONE: Module = Module {
    name: "shader_scene_depth_none",
    source: sgl_post_fx::embed_wgsl!("shader_scene_depth_none.wgsl"),
    deps: &[&SHADER_TYPES],
};
/// The scene depth provider of a game's shader's blended draws on the
/// Extended binding tier: the opaque depth.
pub(crate) static SHADER_SCENE_DEPTH: Module = Module {
    name: "shader_scene_depth",
    source: sgl_post_fx::embed_wgsl!("shader_scene_depth.wgsl"),
    deps: &[
        &SHADER_CONTRACT,
        &super::tiers::BIND_BLENDED_EXTENDED,
        &super::VIEW_DEPTH,
    ],
};

/// The names a game's module defines in place of the default provider's.
pub(crate) const CONTRACT_NAMES: [&str; 3] =
    ["ShaderParams", "material_vertex", "material_surface"];

#[cfg(test)]
pub(crate) mod hdr_effect_tests;
#[cfg(test)]
mod sky_layer_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod strip_tests;
#[cfg(test)]
pub(crate) mod tests;

pub(crate) fn displacement_program(source: Option<&str>) -> String {
    let mut program = super::compose(&[
        &super::PACKED_VERTEX,
        &super::SCENE_SOURCE,
        &SHADER_CONTRACT,
        &SHADER_SCENE_DEPTH_NONE,
    ]);
    program.push_str(sgl_post_fx::embed_wgsl!("shader/displacement.wgsl"));
    if let Some(source) = source {
        program.push_str(source);
        program.push('\n');
        program.push_str(sgl_post_fx::embed_wgsl!("shader/displace_vertex.wgsl"));
    } else {
        program.push_str(sgl_post_fx::embed_wgsl!("shader/displace_leaves.wgsl"));
    }
    program
}

pub(crate) fn validate_displacement(source: &str) -> Result<(), crate::shader::ShaderError> {
    use crate::shader::ShaderError;
    let module =
        naga::front::wgsl::parse_str(&displacement_program(Some(source))).map_err(|e| {
            ShaderError::Validate {
                message: e.to_string(),
            }
        })?;
    validate::validator()
        .validate(&module)
        .map_err(|e| ShaderError::Validate {
            message: e.to_string(),
        })?;
    Ok(())
}
