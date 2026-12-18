//! Program roots shared by isolated registration and stage compilation.
use crate::shading::{self, Module};

pub(crate) static CONTEXT: Module = Module {
    name: "sky_layer_context",
    source: "struct SkyLayerContext { ray_dir:vec3f, sun_dir:vec3f, time:f32, phase:f32, }",
    deps: &[],
};
pub(crate) const IDENTITY: &str = "struct SkyLayerParams { value:f32 }
fn sky_layer(base:vec3f,c:SkyLayerContext,p:SkyLayerParams)->vec3f {return base;}";

static PLAIN: Module = Module {
    name: "sky_radiance",
    source: "fn sky_radiance(base:vec3f,direction:vec3f)->vec3f{return base;}",
    deps: &[],
};

pub(crate) static BACKDROP: Module = Module {
    name: "backdrop",
    source: sgl_post_fx::embed_wgsl!("sky/backdrop.wgsl"),
    deps: &[
        &PLAIN,
        &shading::BIND_UNLIT,
        &shading::ENVIRONMENT,
        &shading::FULLSCREEN,
        &shading::GBUFFER,
        &shading::SCENE_COLOR,
        &shading::sky::SKY,
    ],
};
pub(crate) static SKY_COMMON: Module = Module {
    name: "sky_common",
    source: sgl_post_fx::embed_wgsl!("sky/common.wgsl"),
    deps: &[&shading::sky::SKY, &shading::UNIFORMS],
};
pub(crate) static SKY_ENVIRONMENT: Module = Module {
    name: "sky_environment",
    source: sgl_post_fx::embed_wgsl!("sky/environment.wgsl"),
    deps: &[&SKY_COMMON, &super::pmrem_filter::PMREM_FILTER, &PLAIN],
};

/// Replace the identity function only in programs using a registered layer.
pub(crate) fn program(root: &'static Module, source: &str) -> String {
    let mut program = super::compose_with(&[root, &CONTEXT, &super::SCENE_COLOR], |module| {
        if std::ptr::eq(module, &PLAIN) {
            sgl_post_fx::embed_wgsl!("sky_layer.wgsl")
        } else {
            module.source
        }
    });
    program.push_str(source);
    program.push('\n');
    program
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SkyLayerFrame {
    pub sun_dir: [f32; 3],
    pub time: f32,
    pub phase: f32,
    pub padding: [f32; 3],
}
