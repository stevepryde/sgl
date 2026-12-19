//! The same roots and group declarations for validation and pipeline jobs.
use super::Module;
pub(crate) static SOFT_FADE: crate::shading::Module = crate::shading::Module {
    name: "soft fade",
    source: sgl_post_fx::embed_wgsl!("soft_fade.wgsl"),
    deps: &[&crate::shading::BIND_UNLIT, &crate::shading::VIEW_DEPTH],
};

pub(super) static CONTEXT: Module = Module {
    name: "glow context",
    source: "struct GlowContext {uv:vec2f,pixel:vec2f,view_depth:f32,time:f32,phase:f32,}",
    deps: &[],
};
static ROOT: Module = Module {
    name: "glow common",
    source: sgl_post_fx::embed_wgsl!("glow.wgsl"),
    deps: &[
        &SOFT_FADE,
        &super::FRAME_FOG,
        &super::TEMPORAL_MASKS,
        &CONTEXT,
        &super::FINITE,
        &super::SCENE_COLOR,
    ],
};
pub(crate) static GLOW: Module = Module {
    name: "glow",
    source: "fn glow_shade(color:vec4f,ctx:GlowContext)->vec4f{return color;}",
    deps: &[&ROOT],
};
pub(crate) fn program(source: Option<&str>, water: bool) -> String {
    let Some(source) = source else {
        return super::compose_transparent(&[&GLOW], water);
    };
    let mut wgsl = super::compose_transparent(&[&ROOT], water);
    wgsl.push('\n');
    wgsl.push_str(source);
    wgsl.push_str(
        "
 @group(2) @binding(0) var<uniform> glow_params:GlowParams;
 fn glow_shade(color:vec4f,ctx:GlowContext)->vec4f{
 let rgba=glow_fragment(color,ctx,glow_params);
 let bits=bitcast<vec4u>(rgba);
 let exponent=vec4u(FINITE_EXPONENT_BITS);
 let clean=bitcast<vec4f>(select(vec4u(0),bits,(bits&exponent)!=exponent));
 return clamp(clean,vec4f(0.),vec4f(vec3f(SCENE_COLOR_MAX),1.));
 }",
    );
    wgsl
}
pub(crate) fn params_entry() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: None,
        },
        count: None,
    }
}
pub(crate) fn depth_entries() -> [wgpu::BindGroupLayoutEntry; 2] {
    [
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
    ]
}
