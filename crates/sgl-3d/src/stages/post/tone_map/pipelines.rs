//! Presentation pipelines retained by a view, each built for the first pass
//! that draws with it. Intermediate and capture targets both hold
//! display-linear colour; the encoded target holds FSR1's gamma 2.
use super::{
    COPY_PIXEL_ENTRY, PRESENT_DIRECT_ENTRY, PRESENT_ENCODED_ENTRY, PRESENT_ENTRY,
    RESAMPLE_DIRECT_ENTRY, RESAMPLE_ENTRY, RcasInput, SHARPEN_DIRECT_ENTRY,
    SHARPEN_ENCODED_DIRECT_ENTRY, SHARPEN_ENCODED_ENTRY, SHARPEN_ENTRY,
    SHARPEN_RESAMPLED_DIRECT_ENTRY, SHARPEN_RESAMPLED_ENTRY, UPSCALE_DIRECT_ENTRY, UPSCALE_ENTRY,
};
use crate::shading::gbuffer::COLOR as HDR;
use crate::stages::post::{Output, inputs::pipeline};
use crate::view::compile::{Compiled, Compiler, Creator, SharedModule};
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Target {
    Linear,
    Output,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Pass {
    ToneMap(Target),
    /// Tone mapping into the `fsr1::ENCODED` target RCAS reads.
    ToneMapEncoded,
    Copy,
    Resample(Target),
    Upscale(Target),
    Sharpen {
        target: Target,
        input: RcasInput,
    },
}

pub(super) struct Pipelines {
    pub look_layout: wgpu::BindGroupLayout,
    pub sharpening_layout: wgpu::BindGroupLayout,
    pub inputs_layout: wgpu::BindGroupLayout,
    pub shader: SharedModule,
    pub output: Output,
    /// Each pass's pipeline, a compile job a pass.
    pub cached: HashMap<Pass, Compiled<wgpu::RenderPipeline>>,
}

impl Pipelines {
    /// `pass`'s pipeline, made where a frame first draws with it or by its
    /// compile job; none in a planning pass while it is missing, where
    /// the caller leaves the pass out.
    pub fn get(&mut self, compiler: &Compiler, pass: Pass) -> Option<wgpu::RenderPipeline> {
        use Target::{Linear, Output};
        // The target's format: RGBA16F, the encoded target's, or the output's.
        let (entry, layout, target) = match pass {
            Pass::ToneMap(Linear) => (PRESENT_ENTRY, Some(&self.look_layout), Some(Linear)),
            Pass::ToneMap(Output) => (PRESENT_DIRECT_ENTRY, Some(&self.look_layout), Some(Output)),
            Pass::ToneMapEncoded => (PRESENT_ENCODED_ENTRY, Some(&self.look_layout), None),
            Pass::Copy => (COPY_PIXEL_ENTRY, None, Some(Output)),
            Pass::Resample(Linear) => (RESAMPLE_ENTRY, None, Some(Linear)),
            Pass::Resample(Output) => (RESAMPLE_DIRECT_ENTRY, None, Some(Output)),
            Pass::Upscale(Linear) => (UPSCALE_ENTRY, None, Some(Linear)),
            Pass::Upscale(Output) => (UPSCALE_DIRECT_ENTRY, None, Some(Output)),
            Pass::Sharpen { target, input } => {
                let entry = match (input, target) {
                    (RcasInput::Display, Linear) => SHARPEN_ENTRY,
                    (RcasInput::Display, Output) => SHARPEN_DIRECT_ENTRY,
                    (RcasInput::Resampled, Linear) => SHARPEN_RESAMPLED_ENTRY,
                    (RcasInput::Resampled, Output) => SHARPEN_RESAMPLED_DIRECT_ENTRY,
                    (RcasInput::Encoded, Linear) => SHARPEN_ENCODED_ENTRY,
                    (RcasInput::Encoded, Output) => SHARPEN_ENCODED_DIRECT_ENTRY,
                };
                (entry, Some(&self.sharpening_layout), Some(target))
            }
        };
        let (inputs, shader, output) = (&self.inputs_layout, &self.shader, self.output);
        self.cached
            .entry(pass)
            .or_default()
            .get(compiler, "presentation", || {
                let (inputs, extra, shader) = (inputs.clone(), layout.cloned(), shader.clone());
                move |creator: &Creator<'_>| {
                    let layouts: &[_] = match &extra {
                        Some(extra) => &[Some(&inputs), Some(extra)],
                        None => &[Some(&inputs)],
                    };
                    let encodes = [("OUTPUT_ENCODES_SRGB", f64::from(output.encodes_srgb))];
                    let (format, constants): (_, &[_]) = match target {
                        Some(Linear) => (HDR, &[]),
                        Some(Output) => (output.format, &encodes),
                        None => (crate::stages::post::fsr1::ENCODED, &[]),
                    };
                    pipeline(
                        creator,
                        layouts,
                        shader.get(creator.device()),
                        entry,
                        &[format],
                        (None, constants),
                    )
                }
            })
            .map(|pipeline| pipeline.clone())
    }
}
