//! AMD FSR1 EASU, after display mapping/antialiasing, writing gamma 2 for
//! RCAS. RCAS, whose kernel `fsr1.wgsl` also holds, runs in post's final
//! pass (`tone_map::Final`), which reads this pass's output; unsharpened,
//! the final pass runs EASU itself (`Final::Upscale`) and this pass does not
//! run. Same stage order on native and WebGPU, with no optional GPU features.
use super::inputs::{self, Inputs, draw, pipeline};
use crate::view::compile::{Compiled, Compiler, Creator};
use crate::view::targets::target;

pub(crate) static FSR1: crate::shading::Module = crate::shading::Module {
    name: "fsr1",
    source: sgl_post_fx::embed_wgsl!("fsr1.wgsl"),
    deps: &[&inputs::INPUTS],
};

/// The output-size targets RCAS reads, EASU's and tone mapping's: display
/// colour in 0..1 in FSR1's gamma 2, whose 10-bit steps are under two
/// fifths of the 8-bit sRGB steps the output is dithered at (D-127). Core
/// WebGPU renders to it.
pub(crate) const ENCODED: wgpu::TextureFormat = wgpu::TextureFormat::Rgb10a2Unorm;

#[derive(Default)]
pub(super) struct Fsr1 {
    easu: Compiled<wgpu::RenderPipeline>,
    target: Option<wgpu::TextureView>,
}
impl Fsr1 {
    pub fn target_is_held(&self) -> bool {
        self.target.is_some()
    }
    pub fn release(&mut self) {
        self.target = None;
    }
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        (device, compiler): (&wgpu::Device, &Compiler),
        encoder: &mut wgpu::CommandEncoder,
        inputs: &Inputs,
        scene: &wgpu::TextureView,
        bloom: &wgpu::TextureView,
        size: [u32; 2],
        timing: Option<&crate::timing::GpuTiming>,
    ) -> &wgpu::TextureView {
        let target = self
            .target
            .get_or_insert_with(|| target(device, "FSR1 EASU output", size, ENCODED));
        // A planning pass that lacks the pipeline leaves the pass out: the
        // target is handed on either way.
        let Some(easu) = self.easu.get(compiler, "FSR1 EASU", || {
            let layout = inputs.layout().clone();
            move |creator: &Creator<'_>| {
                let shader = creator
                    .device()
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("FSR1 EASU"),
                        source: wgpu::ShaderSource::Wgsl(crate::shading::compose(&[&FSR1]).into()),
                    });
                pipeline(
                    creator,
                    &[Some(&layout)],
                    &shader,
                    "fsr1_easu",
                    &[ENCODED],
                    (None, &[]),
                )
            }
        }) else {
            return target;
        };
        let group = inputs.group(device, scene, bloom);
        draw(
            encoder,
            easu,
            &group,
            target,
            "FSR1 EASU",
            timing.and_then(|t| t.render_pass("spatial upscale")),
        );
        target
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
