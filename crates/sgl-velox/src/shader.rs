// SPDX-License-Identifier: MIT OR Apache-2.0
//! Specialize static scene data once. Keeping the light basis constant allows
//! the shader compiler to fold the same expressions as the Velox source.

use crate::{DEFAULT_STYLE, Error, MAX_EMITTERS, MAX_POINT_LIGHTS, Scene, Settings, SpotLight};
use glam::Vec3;

pub(super) const GRID_WIDTH: u32 = 840;
pub(super) const SHADOW_SIZE: u32 = 2048;

// A vertical sun or spotlight needs a reference other than Y. CPU culling
// and the shader use this same choice, including at the pole.
pub(super) fn reference(direction: Vec3) -> Vec3 {
    if direction.x == 0. && direction.z == 0. {
        Vec3::X
    } else {
        Vec3::Y
    }
}

fn vector([x, y, z]: [f32; 3]) -> String {
    format!("vec3f({x:?},{y:?},{z:?})")
}

pub(super) fn source(scene: &Scene<'_>, settings: Settings) -> Result<String, Error> {
    let sun = scene.sun;
    let spot = scene.spot.unwrap_or(SpotLight {
        position: [0.; 3],
        direction: [0., 0., -1.],
        color: [0.; 3],
        intensity: 0.,
        range: 1.,
    });
    let [x, z] = scene.water.as_ref().map_or([0.; 2], |water| water.origin);

    let mut wgsl = format!(
        "diagnostic(off, derivative_uniformity);
         const GRID_WIDTH={GRID_WIDTH}u;
         const SHADOW_SIZE={SHADOW_SIZE}u;
         const MAX_LIGHTS={MAX_POINT_LIGHTS}u;
         const MAX_EMITTERS={MAX_EMITTERS}u;
         const LIGHT_COUNT={}u;
         const EMITTER_COUNT={}u;
         const HAS_WATER={};
         const HAS_SPOT={};
         const OUTPUT_SRGB={};
         const water_origin=vec2f({x:?},{z:?});
         const sun=normalize({});
         const solar={}*{:?};
         const sx=normalize(cross({},sun));
         const sy=cross(sun,sx);
         const spot={};
         const axis=normalize({});
         const side=normalize(cross(axis,{}));
         const vertical=cross(side,axis);
         const spot_color={};
         const spot_power={:?}f;
         const spot_range={:?}f;\n",
        scene.lights.len(),
        scene.emitters.len(),
        scene.water.is_some(),
        scene.spot.is_some(),
        settings.format.is_srgb(),
        vector(sun.direction),
        vector(sun.color),
        sun.intensity,
        vector(reference(sun.direction.into()).to_array()),
        vector(spot.position),
        vector(spot.direction),
        vector(reference(spot.direction.into()).to_array()),
        vector(spot.color),
        spot.intensity,
        spot.range,
    );

    for part in [
        include_str!("shaders/frame.wgsl"),
        include_str!("shaders/weather.wgsl"),
        include_str!("shaders/forward.wgsl"),
        include_str!("shaders/water.wgsl"),
        include_str!("shaders/ao.wgsl"),
        include_str!("shaders/post.wgsl"),
    ] {
        wgsl.push_str(part);
        wgsl.push('\n');
    }
    let start = wgsl.len();
    wgsl.push_str(scene.style.unwrap_or(DEFAULT_STYLE));
    wgsl.push('\n');
    if scene.style.is_some() {
        validate_style(&wgsl, start)?;
    }
    Ok(wgsl)
}

fn validate_style(source: &str, start: usize) -> Result<(), Error> {
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|e| Error::InvalidStyle(e.emit_to_string(source)))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::CUBE_ARRAY_TEXTURES
            | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
    )
    .validate(&module)
    .map_err(|e| Error::InvalidStyle(e.emit_to_string(source)))?;
    // Functions may be reordered by the parser. Source spans identify all
    // game helpers as well as the callbacks, independent of their names.
    let supplied = |span: naga::Span| span.to_range().is_none_or(|range| range.start >= start);
    if module.entry_points.iter().any(|entry| {
        entry
            .function
            .body
            .span_iter()
            .any(|(_, span)| span.to_range().is_some_and(|range| range.start >= start))
    }) {
        return Err(Error::InvalidStyle(
            "a style cannot add shader entry points".into(),
        ));
    }
    if module
        .global_variables
        .iter()
        .any(|(handle, _)| supplied(module.global_variables.get_span(handle)))
    {
        return Err(Error::InvalidStyle(
            "a style cannot add global variables or bindings".into(),
        ));
    }
    sgl_wgsl::check_loops(&module, |_, span| supplied(span)).map_err(Error::StyleLoop)
}
