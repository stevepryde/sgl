//! Bloom: Bevy 9d12036's energy-conserving bloom (`bloom.wgsl`; the
//! orchestration of `crates/bevy_post_process/src/bloom/mod.rs`). The
//! completed scene is downsampled into a mip chain whose first level is 512
//! texels high (Bevy's `max_mip_dimension`; `chain_size` narrows it where
//! that would be wider than the device allows), each level by a 13-tap filter,
//! the first with a Karis average in the frame's exposed light (D-113); the
//! chain is upsampled back by a 3×3 tent, each level blended into the next
//! finer one by Bevy's blend factor for it. The last upsample, of mip 0
//! into the completed scene, is not a pass: the tone map takes it as it
//! reads the scene (`tone_map.wgsl` `hdr_scene`), and local exposure's
//! build alike, by `BloomSettings::composite_blend`, so the scene with
//! bloom is never a target of its own (D-175). Every pass is in the
//! `bloom` timing group; the composite's share is the tone map's.
use super::inputs::{Inputs, pipeline, sampled};
use crate::BloomParameters;
use crate::shading::gbuffer::COLOR as HDR;
use crate::view::compile::{Compiled, Compiler, Creation, Creator};

/// The upsample filter the chain, the tone map's composite and local
/// exposure's build share.
pub(crate) static BLOOM_TENT: crate::shading::Module = crate::shading::Module {
    name: "bloom_tent",
    source: sgl_post_fx::embed_wgsl!("bloom_tent.wgsl"),
    deps: &[],
};
/// The downsamples and upsamples.
pub(crate) static BLOOM: crate::shading::Module = crate::shading::Module {
    name: "bloom",
    source: sgl_post_fx::embed_wgsl!("bloom.wgsl"),
    deps: &[
        &super::inputs::INPUTS,
        &crate::shading::LUMINANCE,
        &BLOOM_TENT,
    ],
};
/// The entry points bloom's pipelines are created with, beside
/// `inputs::VS_ENTRY`.
pub(crate) const DOWNSAMPLE_FIRST_ENTRY: &str = "downsample_first";
pub(crate) const DOWNSAMPLE_ENTRY: &str = "downsample";
pub(crate) const UPSAMPLE_ENTRY: &str = "upsample";

/// Bevy's default `max_mip_dimension`: mip 0's height.
const MAX_MIP_DIMENSION: u32 = 512;
/// Bevy's mip count for it, `ilog2(max_mip_dimension).max(2) - 1`.
const MIP_COUNT: u32 = MAX_MIP_DIMENSION.ilog2() - 1;
/// Bevy's `Bloom::NATURAL` shape of the halo
/// (`crates/bevy_post_process/src/bloom/settings.rs`): how much more the
/// widest scattering contributes, how far that boost reaches toward
/// narrower scattering, and the widest scattering angle, 1 being 90°.
const LOW_FREQUENCY_BOOST: f32 = 0.7;
const LOW_FREQUENCY_BOOST_CURVATURE: f32 = 0.95;
const HIGH_PASS_FREQUENCY: f32 = 1.;

/// `BloomSettings` in `inputs.wgsl`: what the tone map's composite and
/// local exposure's build read. The default is a frame without bloom.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct BloomSettings {
    /// Bevy's blend factor of the last upsample: the share of the completed
    /// scene the bloom replaces, 0 in a frame without bloom, which reads
    /// no bloom.
    composite_blend: f32,
}

/// The settings uniform for the frame's `bloom`.
pub(crate) fn settings(bloom: &BloomParameters) -> BloomSettings {
    BloomSettings {
        composite_blend: blend_factor(bloom, 0, MIP_COUNT - 1),
    }
}

/// The layouts bloom mirrors.
#[cfg(test)]
pub(crate) fn mirrors() -> Vec<crate::shading::layout_tests::Mirror> {
    use crate::shading::layout_tests::mirror;
    vec![
        mirror!("bloom", "BloomSettings", BloomSettings, [composite_blend]),
        mirror!(
            "tone_map",
            "BloomSettings",
            BloomSettings,
            [composite_blend]
        ),
        mirror!(
            "local_exposure_passes",
            "LocalExposureBloom",
            BloomSettings,
            [composite_blend]
        ),
    ]
}

/// Bevy's `compute_blend_factor` for its energy-conserving composite: the
/// blend of mip `mip` into the next finer level (the scene for mip 0), of
/// `max_mip`. A nonfinite intensity blends nothing.
fn blend_factor(bloom: &BloomParameters, mip: u32, max_mip: u32) -> f32 {
    let mip = mip as f32 / max_mip as f32;
    let mut lf_boost =
        (1. - (1. - mip).powf(1. / (1. - LOW_FREQUENCY_BOOST_CURVATURE))) * LOW_FREQUENCY_BOOST;
    let high_pass_lq = 1. - ((mip - HIGH_PASS_FREQUENCY) / HIGH_PASS_FREQUENCY).clamp(0., 1.);
    lf_boost *= 1. - bloom.intensity;
    let blend = (bloom.intensity + lf_boost) * high_pass_lq;
    if blend.is_finite() {
        blend.clamp(0., 1.)
    } else {
        0.
    }
}

/// Mip 0's size for a `scene_size` scene on a device whose largest 2D
/// texture side is `largest`: the scene scaled to `MAX_MIP_DIMENSION` texels
/// high (Bevy's `prepare_bloom_textures`), or, where that is wider than the
/// device allows, scaled to the device's largest width instead. Bevy's
/// sizing alone fails for a scene more than `largest / MAX_MIP_DIMENSION`
/// times as wide as it is high (32 at 16384; Bevy's issue 16182); the
/// fallback, which Filament c0d63e8 also takes (`PostProcessManager::bloom`,
/// its #9784), keeps the scene's aspect and every size Bevy's sizing fits.
/// Either way the longer side is at least 512 texels (WebGPU guarantees
/// 8192), so `MIP_COUNT` levels fit.
fn chain_size(scene_size: [u32; 2], largest: u32) -> [u32; 2] {
    let [width, height] = scene_size.map(|x| x.max(1) as f32);
    let ratio = (MAX_MIP_DIMENSION as f32 / height).min(largest as f32 / width);
    scene_size.map(|x| ((x as f32 * ratio).round() as u32).clamp(1, largest))
}

/// Tests read the mip chain back.
#[cfg(test)]
const CHAIN_READBACK: wgpu::TextureUsages = wgpu::TextureUsages::COPY_SRC;
#[cfg(not(test))]
const CHAIN_READBACK: wgpu::TextureUsages = wgpu::TextureUsages::empty();

/// Bloom's targets, or 1×1 stand-ins while it does not run.
struct Targets {
    /// One view per mip of the chain.
    mips: Vec<wgpu::TextureView>,
    /// Made for bloom that runs.
    enabled: bool,
}

impl Targets {
    fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        scene_size: [u32; 2],
        enabled: bool,
    ) -> Self {
        let (size, mip_count) = if enabled {
            let largest = device.limits().max_texture_dimension_2d;
            (chain_size(scene_size, largest), MIP_COUNT)
        } else {
            ([1, 1], 1)
        };
        let chain = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bloom mip chain"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | CHAIN_READBACK,
            view_formats: &[],
        });
        Self {
            mips: (0..mip_count)
                .map(|mip| {
                    chain.create_view(&wgpu::TextureViewDescriptor {
                        base_mip_level: mip,
                        mip_level_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect(),
            enabled,
        }
    }
}

pub(super) struct Bloom {
    pipelines: Compiled<Pipelines>,
    /// The mip chain's format: Bevy's `Rg11b10Ufloat` where the device
    /// renders to it, else RGBA16F.
    format: wgpu::TextureFormat,
    targets: Targets,
    scene_size: [u32; 2],
    /// Group 1 of the first downsample: the frame's exposure.
    exposure_layout: wgpu::BindGroupLayout,
    /// The group of the exposure view it was made for.
    exposure: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

struct Pipelines {
    downsample_first: wgpu::RenderPipeline,
    downsample: wgpu::RenderPipeline,
    upsample: wgpu::RenderPipeline,
}

impl Pipelines {
    fn new(
        creator: &Creator<'_>,
        inputs: &wgpu::BindGroupLayout,
        exposure: &wgpu::BindGroupLayout,
        format: wgpu::TextureFormat,
    ) -> Creation<Self> {
        let shader = creator
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("HDR bloom"),
                source: wgpu::ShaderSource::Wgsl(crate::shading::compose(&[&BLOOM]).into()),
            });
        let input = [Some(inputs)];
        let exposed = [Some(inputs), Some(exposure)];
        // Bevy's energy-conserving upsample blend: the constant's share of
        // the coarser level over the finer one.
        let blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Constant,
                dst_factor: wgpu::BlendFactor::OneMinusConstant,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let pipeline = |layouts, entry, format, blend| {
            pipeline(creator, layouts, &shader, entry, &[format], (blend, &[]))
        };
        Creation::array([
            pipeline(&exposed[..], DOWNSAMPLE_FIRST_ENTRY, format, None),
            pipeline(&input, DOWNSAMPLE_ENTRY, format, None),
            pipeline(&input, UPSAMPLE_ENTRY, format, Some(blend)),
        ])
        .map(|[downsample_first, downsample, upsample]| Self {
            downsample_first,
            downsample,
            upsample,
        })
    }
}

impl Bloom {
    /// Bloom of a `scene_size` scene; its targets are full size when
    /// `enabled`, and 1×1 otherwise.
    pub fn new(device: &wgpu::Device, scene_size: [u32; 2], enabled: bool) -> Self {
        let format = if device
            .features()
            .contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE)
        {
            wgpu::TextureFormat::Rg11b10Ufloat
        } else {
            HDR
        };
        Self {
            pipelines: Compiled::default(),
            format,
            targets: Targets::new(device, format, scene_size, enabled),
            scene_size,
            exposure_layout: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("bloom exposure"),
                entries: &[sampled(0, false)],
            }),
            exposure: None,
        }
    }

    /// New targets for `scene_size`, full size when `enabled`.
    pub fn resize(&mut self, device: &wgpu::Device, scene_size: [u32; 2], enabled: bool) {
        self.scene_size = scene_size;
        self.targets = Targets::new(device, self.format, scene_size, enabled);
    }

    /// Mip 0, which every post group binds as its bloom view: the bloom
    /// the tone map's composite upsamples into the completed scene.
    pub fn halo(&self) -> &wgpu::TextureView {
        &self.targets.mips[0]
    }

    /// Sizes the targets for whether bloom runs this frame. True when the
    /// targets were replaced: groups binding the old ones are stale.
    pub fn prepare(&mut self, device: &wgpu::Device, enabled: bool) -> bool {
        let replaced = self.targets.enabled != enabled;
        if replaced {
            self.targets = Targets::new(device, self.format, self.scene_size, enabled);
        }
        replaced
    }

    /// The group binding `exposure`, made once per view.
    fn exposure(&mut self, device: &wgpu::Device, exposure: &wgpu::TextureView) -> wgpu::BindGroup {
        if let Some((held, group)) = &self.exposure
            && held == exposure
        {
            return group.clone();
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom exposure"),
            layout: &self.exposure_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(exposure),
            }],
        });
        self.exposure = Some((exposure.clone(), group.clone()));
        group
    }

    /// After `prepare` with bloom on: `completed`, which the tone map will
    /// expose by `exposure`, down the mip chain and back up as `bloom`
    /// blends it, into mip 0 (`halo`), which the tone map's composite then
    /// mixes into the scene by `settings(bloom)` in the inputs' uniform.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        (device, compiler): (&wgpu::Device, &Compiler),
        encoder: &mut wgpu::CommandEncoder,
        inputs: &Inputs,
        completed: &wgpu::TextureView,
        exposure: &wgpu::TextureView,
        bloom: &BloomParameters,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let exposure = self.exposure(device, exposure);
        let t = &self.targets;
        let format = self.format;
        // A planning pass that lacks the pipelines leaves the passes out.
        let Some(pipelines) = self.pipelines.get(compiler, "bloom", || {
            let layout = inputs.layout().clone();
            let exposure = self.exposure_layout.clone();
            move |creator: &Creator<'_>| Pipelines::new(creator, &layout, &exposure, format)
        }) else {
            return;
        };
        let mut draw = |label, pipeline, groups: &[&wgpu::BindGroup], target, blend| {
            pass(encoder, timing, label, pipeline, groups, target, blend);
        };
        // A mip pass reads no bloom: its group binds the level it reads as
        // the bloom view too, which the pass does not write.
        let group = inputs.group(device, completed, completed);
        draw(
            "bloom first downsample",
            &pipelines.downsample_first,
            &[&group, &exposure],
            &t.mips[0],
            None,
        );
        for mip in 1..t.mips.len() {
            let group = inputs.group(device, &t.mips[mip - 1], &t.mips[mip - 1]);
            draw(
                "bloom downsample",
                &pipelines.downsample,
                &[&group],
                &t.mips[mip],
                None,
            );
        }
        let max_mip = t.mips.len() as u32 - 1;
        for mip in (1..t.mips.len()).rev() {
            let group = inputs.group(device, &t.mips[mip], &t.mips[mip]);
            draw(
                "bloom upsample",
                &pipelines.upsample,
                &[&group],
                &t.mips[mip - 1],
                Some(blend_factor(bloom, mip as u32, max_mip)),
            );
        }
    }
}

/// One full-screen pass of `pipeline` into `target` with `groups`, over what
/// the target holds by the blend constant `blend` where one is given, in the
/// `bloom` timing group.
fn pass(
    encoder: &mut wgpu::CommandEncoder,
    timing: Option<&crate::timing::GpuTiming>,
    label: &str,
    pipeline: &wgpu::RenderPipeline,
    groups: &[&wgpu::BindGroup],
    target: &wgpu::TextureView,
    blend: Option<f32>,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        timestamp_writes: timing.and_then(|t| t.render_pass("bloom")),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: if blend.is_some() {
                    wgpu::LoadOp::Load
                } else {
                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                },
                store: wgpu::StoreOp::Store,
            },
        })],
        ..Default::default()
    });
    pass.set_pipeline(pipeline);
    for (index, group) in groups.iter().enumerate() {
        pass.set_bind_group(index as u32, *group, &[]);
    }
    if let Some(blend) = blend {
        let blend = f64::from(blend);
        pass.set_blend_constant(wgpu::Color {
            r: blend,
            g: blend,
            b: blend,
            a: blend,
        });
    }
    pass.draw(0..3, 0..1);
}

#[cfg(test)]
mod sizing_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(super) mod tests;
