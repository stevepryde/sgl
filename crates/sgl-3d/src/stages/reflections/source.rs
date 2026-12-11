//! Source completion: ambient occlusion of opaque receivers' ambient light,
//! the deferred dynamic GI light of those whose lit pass left it to
//! completion (D-169, D-178), and their environment and probe specular
//! from the probes that tiled culling finds for each screen tile; and the
//! composition that blends a screen-space method's reflections over it.
use super::probe_culling::ProbeCulling;
use crate::shading;
use crate::view::bindings::FogVolume;
use crate::view::cached_group::CachedGroup;
use crate::view::compile::{Compiled, Compiler, Creation, Creator, SharedModule};
use crate::view::reflection_camera;

/// Source completion (`main`) and screen-space composition
/// (`fullscreen_vs`, `compose_screen_space`), which a program composes with
/// one provider of the deferred dynamic GI light (`program`).
pub(crate) static COMPLETION: shading::Module = shading::Module {
    name: "reflection_source",
    source: sgl_post_fx::embed_wgsl!("source.wgsl"),
    deps: &[
        &shading::GBUFFER,
        &shading::PROBE_SAMPLING,
        &shading::SPECULAR_LOBES,
        &shading::OCCLUSION,
        &shading::PROBE_COLLECTION,
        &shading::FULLSCREEN_VS,
        &shading::FOG,
        &shading::SCENE_COLOR,
        &shading::AMBIENT_VISIBILITY,
    ],
};
/// Completion's deferred dynamic GI light where the view defers the sample
/// (`Effective::deferred_gi`): the cascades' sample at each deferred pixel,
/// over its own group 1.
pub(crate) static DEFERRED_GI: shading::Module = shading::Module {
    name: "reflection_source_gi",
    source: sgl_post_fx::embed_wgsl!("source_gi.wgsl"),
    deps: &[
        &shading::UNIFORMS,
        &shading::DYNAMIC_GI_SAMPLE,
        &shading::IRRADIANCE_VOLUME,
        &shading::ENVIRONMENT,
        &shading::GBUFFER,
        &shading::SPECULAR_LOBES,
        &shading::OCCLUSION,
        &shading::PBR,
    ],
};
/// Completion's provider where the view defers no sample: no light.
pub(crate) static DEFERRED_GI_NONE: shading::Module = shading::Module {
    name: "reflection_source_gi_none",
    source: sgl_post_fx::embed_wgsl!("source_gi_none.wgsl"),
    deps: &[&shading::GBUFFER],
};
/// Completion's and composition's program, with the deferred dynamic GI
/// light where `deferred_gi`.
pub(crate) fn program(deferred_gi: bool) -> String {
    let provider = if deferred_gi {
        &DEFERRED_GI
    } else {
        &DEFERRED_GI_NONE
    };
    shading::compose(&[&COMPLETION, provider])
}
/// The deferred dynamic GI light's format where completion keeps it
/// (`DiagnosticTarget::DynamicGiLight`): irradiance / PI in rgb and the sky
/// visibility in alpha, as completion computed them.
pub(crate) const DEFERRED_LIGHT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
/// The deferred pixels' sky visibility's format, which composition reads.
const DEFERRED_SKY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
/// The entry points the program's pipelines are created with:
/// completion's `main`, and composition's beside
/// `shading::FULLSCREEN_VS_ENTRY`.
pub(crate) const MAIN_ENTRY: &str = "main";
pub(crate) const COMPOSE_SCREEN_SPACE_ENTRY: &str = "compose_screen_space";

/// Completion's and composition's reflection environment; matches
/// `ReflectionEnvironment` in source.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ReflectionEnvironment {
    /// The prefiltered sky's yaw.
    pub yaw: f32,
    /// The prefiltered sky's intensity.
    pub intensity: f32,
    /// The width of the screen-space method's fade below its cutoff, in
    /// perceptual roughness.
    pub fade: f32,
    /// The alpha roughness below which the screen-space method traces a
    /// lobe; 0 traces none.
    pub traced: f32,
}

/// A reflection environment of `rotation` and `strength` with no lobe traced.
pub(crate) fn environment_uniform(
    device: &wgpu::Device,
    rotation: f32,
    strength: f32,
) -> wgpu::Buffer {
    crate::counters::buffer_init(
        device,
        &wgpu::util::BufferInitDescriptor {
            label: Some("application reflection environment intensity"),
            contents: bytemuck::bytes_of(&ReflectionEnvironment {
                yaw: rotation,
                intensity: strength,
                fade: 0.,
                traced: 0.,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        },
    )
}

pub(crate) struct Environment<'a> {
    pub sky: &'a wgpu::TextureView,
    pub sampler: &'a wgpu::Sampler,
    pub parameters: &'a wgpu::Buffer,
    pub material: &'a wgpu::TextureView,
    pub probes: &'a crate::scene::probes::UploadedProbes,
}
pub(crate) struct Inputs<'a> {
    /// The frame's fog volume and its sampler.
    pub fog: FogVolume<'a>,
    /// How completion and composition fog, while the frame has fog.
    pub frame_fog: Option<SourceFog>,
    pub camera: reflection_camera::Camera,
    pub scene: &'a wgpu::TextureView,
    /// The ambient light within `scene` before occlusion, whose multiple
    /// scattering's share `scene`'s alpha holds.
    pub ambient: &'a wgpu::TextureView,
    /// Complete opaque beauty.
    pub output: &'a wgpu::TextureView,
    pub normal: &'a wgpu::TextureView,
    pub anisotropy: &'a wgpu::TextureView,
    pub f0: &'a wgpu::TextureView,
    pub depth: &'a wgpu::TextureView,
    /// Lit group 0's lookup tables, for the DFG table.
    pub lookup_tables: &'a wgpu::TextureView,
    /// Ambient visibility that, with each receiver's material occlusion,
    /// occludes its ambient light and environment and probe specular.
    pub ambient_occlusion: &'a wgpu::TextureView,
    /// The half of its history pair that holds it
    /// (`AmbientVisibility::half`), 0 for one that has none.
    pub ambient_occlusion_half: usize,
    /// What the cascades' sample reads, where the variant defers it.
    pub deferred_gi: Option<DeferredGi<'a>>,
    pub environment: Environment<'a>,
}

/// What completion's deferred dynamic GI light reads beside its own group:
/// lit group 0's frame uniform, dynamic GI probes, irradiance volume and baked
/// sampler.
#[derive(Clone, Copy)]
pub(crate) struct DeferredGi<'a> {
    pub frame: &'a wgpu::Buffer,
    pub probes: &'a wgpu::TextureView,
    pub sampler: &'a wgpu::Sampler,
    pub irradiance_volume: &'a wgpu::TextureView,
}

/// Source completion's camera; matches `SourceCamera` in source.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SourceCamera {
    inverse: [[f32; 4]; 4],
    eye: [f32; 4],
    forward: [f32; 3],
    flags: u32,
    sky_affect: f32,
    /// WGSL aligns `fog` to 16 bytes.
    padding: [f32; 3],
    fog: crate::shading::fog::FogLayout,
}
/// `SourceCamera::flags`: completion and composition apply the fog.
const SOURCE_FOG: u32 = 1;
/// `SourceCamera::flags`: the projection is orthographic, keeping clip w at
/// 1, so every receiver's view vector is the camera's backward axis
/// (`pbr_view`); the Rust twin of uniforms.wgsl's `projection_perspective`
/// test.
const SOURCE_ORTHOGRAPHIC: u32 = 2;

/// The frame's fog volume as completion and composition apply it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SourceFog {
    /// The volume's slices (the frame's `FogLayout`).
    pub layout: crate::shading::fog::FogLayout,
    /// The share of its fog the sky takes, 0..=1 (`Fog::sky_affect`).
    pub sky_affect: f32,
}

impl SourceCamera {
    /// `camera`, fogged by `fog`.
    fn new(camera: reflection_camera::Camera, fog: Option<SourceFog>) -> Self {
        let forward = -glam::Mat4::from_cols_array_2d(&camera.view)
            .row(2)
            .truncate();
        Self {
            inverse: camera.inverse_view_proj,
            eye: camera.camera_position,
            forward: forward.to_array(),
            sky_affect: fog.map_or(0., |fog| fog.sky_affect),
            padding: [0.; 3],
            fog: fog.map_or_else(
                || crate::shading::fog::FogLayout::new(None, false),
                |fog| fog.layout,
            ),
            flags: if fog.is_some() { SOURCE_FOG } else { 0 }
                | if camera.proj[2][3] == 0. {
                    SOURCE_ORTHOGRAPHIC
                } else {
                    0
                },
        }
    }
}

/// What completion and composition are compiled for.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Variant {
    /// They add environment and probe specular (off only as a diagnostics
    /// layer).
    pub environment: bool,
    /// Completion writes the incident radiance, which only a screen-space
    /// method reads.
    pub incident: bool,
    /// A method's result is composed: a screen-space method's, a planar
    /// reflector's picture, or both.
    pub composition: bool,
    /// The view defers its dynamic GI sample to completion
    /// (`Effective::deferred_gi`).
    pub deferred_gi: bool,
    /// Completion keeps the deferred light for diagnostics
    /// (`Effective::capture_dynamic_gi_light`), where it defers it.
    pub capture_light: bool,
    /// Whether baked lighting (including the baseline irradiance volume) is
    /// enabled in deferred GI (`DisabledLayers::baked_lighting` clear).
    pub baked_lighting: bool,
}

/// Source completion compiled for one variant, with its groups.
struct Completion {
    pipeline: wgpu::ComputePipeline,
    groups: HalfGroups,
    /// Its group 1 where the variant defers the dynamic GI sample.
    deferred_gi: Option<CachedGroup>,
}

struct Composition {
    pipeline: wgpu::RenderPipeline,
    groups: HalfGroups,
}

impl Completion {
    /// Lets go of the pass's groups and the targets they bind.
    fn forget(&mut self) {
        self.groups.forget();
        if let Some(group) = &mut self.deferred_gi {
            group.forget();
        }
    }
}

impl Composition {
    fn forget(&mut self) {
        self.groups.forget();
    }
}

/// A pass's group for each half of the ambient visibility's history pair
/// (`Inputs::ambient_occlusion_half`), so the frames that alternate the
/// halves make no group. A half read twice running is not alternating
/// (ambient occlusion is off, or a frame was rendered again), and the other
/// half's group then lets go of what it binds.
struct HalfGroups {
    groups: [CachedGroup; 2],
    last: Option<usize>,
}

impl HalfGroups {
    fn new(layout: &wgpu::BindGroupLayout) -> Self {
        Self {
            groups: [0, 1].map(|_| CachedGroup::new(layout.clone())),
            last: None,
        }
    }

    fn forget(&mut self) {
        self.groups.iter_mut().for_each(CachedGroup::forget);
        self.last = None;
    }

    fn get(
        &mut self,
        half: usize,
        device: &wgpu::Device,
        label: &str,
        entries: &[(u32, wgpu::BindingResource<'_>)],
    ) -> &wgpu::BindGroup {
        if self.last.replace(half) == Some(half) {
            self.groups[1 - half].forget();
        }
        self.groups[half].get(device, label, entries)
    }
}

fn variant_constants(variant: Variant) -> Vec<(&'static str, f64)> {
    let flag = |on: bool| f64::from(u8::from(on));
    let mut constants = vec![
        ("application_environment_enabled", flag(variant.environment)),
        ("incident_radiance_enabled", flag(variant.incident)),
    ];
    // The deferred light's provider alone declares these.
    if variant.deferred_gi {
        constants.extend([
            ("source_gi_light_enabled", flag(variant.capture_light)),
            ("source_gi_sky_enabled", flag(variant.composition)),
            ("baked_lighting_enabled", flag(variant.baked_lighting)),
        ]);
    }
    constants
}

/// Source completion for `variant`.
fn completion(
    creator: &Creator<'_>,
    shader: &wgpu::ShaderModule,
    variant: Variant,
) -> Creation<Completion> {
    let constants = variant_constants(variant);
    let pipeline = creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("reflection source completion"),
        layout: None,
        module: shader,
        entry_point: Some(MAIN_ENTRY),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &constants,
            ..Default::default()
        },
        cache: None,
    });
    // Its group's layout is the pipeline's, so it is made once that is.
    pipeline.map(move |pipeline| Completion {
        groups: HalfGroups::new(&pipeline.get_bind_group_layout(0)),
        deferred_gi: variant
            .deferred_gi
            .then(|| CachedGroup::new(pipeline.get_bind_group_layout(1))),
        pipeline,
    })
}

fn composition(
    creator: &Creator<'_>,
    shader: &wgpu::ShaderModule,
    variant: Variant,
) -> Creation<Composition> {
    let constants = variant_constants(variant);
    let options = wgpu::PipelineCompilationOptions {
        constants: &constants,
        ..Default::default()
    };
    let pipeline = creator.render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("screen-space reflection composition"),
        layout: None,
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(shading::FULLSCREEN_VS_ENTRY),
            compilation_options: options.clone(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(COMPOSE_SCREEN_SPACE_ENTRY),
            compilation_options: options,
            targets: &[Some(wgpu::ColorTargetState {
                format: crate::shading::gbuffer::COLOR,
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::One,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent::REPLACE,
                }),
                write_mask: wgpu::ColorWrites::COLOR,
            })],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    pipeline.map(|pipeline| Composition {
        groups: HalfGroups::new(&pipeline.get_bind_group_layout(0)),
        pipeline,
    })
}

/// Completes the forward pass by adding each receiver's environment specular.
pub(crate) struct ReflectionSource {
    /// Culls the probe collection per screen tile before completion.
    culling: ProbeCulling,
    /// The program without and with the deferred dynamic GI light.
    shaders: [SharedModule; 2],
    /// Each variant's compute completion pass, a compile job per variant.
    completions: std::collections::HashMap<Variant, Compiled<Completion>>,
    /// Each composing variant's render composition pass, compiled independently
    /// of the compute pass so both compile concurrently.
    compositions: std::collections::HashMap<Variant, Compiled<Composition>>,
    /// The variant used for this frame.
    variant: Variant,
    camera: wgpu::Buffer,
    /// The render size completion covers.
    size: [u32; 2],
    /// Incident radiance for SSR, including source environment/probe
    /// specular: at the render size while completion writes it, else a 1x1
    /// stand-in that completion binds and does not write.
    pub(super) incident: wgpu::TextureView,
    /// Bound as world-space reflections while none are traced.
    no_world: wgpu::TextureView,
    /// The deferred light completion keeps for diagnostics: at the render
    /// size while its variant keeps it, else a 1×1 stand-in it binds and
    /// does not write.
    deferred_light: wgpu::TextureView,
    /// Whether the last `encode` wrote `deferred_light`.
    light_kept: bool,
    /// The deferred pixels' sky visibility, which composition reads: at the
    /// render size while the variant defers the sample and composes a
    /// method's result, else a 1×1 stand-in.
    deferred_sky: wgpu::TextureView,
}
impl ReflectionSource {
    /// Culling, and completion and composition for `variant`, at `size`.
    pub fn new(device: &wgpu::Device, size: [u32; 2], variant: Variant) -> Self {
        let mut source = Self {
            culling: ProbeCulling::new(device, size),
            completions: Default::default(),
            compositions: Default::default(),
            shaders: [false, true].map(|deferred_gi| {
                SharedModule::new("reflection source completion", move || program(deferred_gi))
            }),
            variant,
            camera: crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("reflection source camera"),
                    size: std::mem::size_of::<SourceCamera>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            ),
            size,
            incident: Self::target(device, [1, 1], "incident radiance"),
            no_world: Self::target(device, [1, 1], "no world-space reflections"),
            deferred_light: deferred_target(device, [1, 1], DEFERRED_LIGHT_FORMAT),
            light_kept: false,
            deferred_sky: deferred_target(device, [1, 1], DEFERRED_SKY_FORMAT),
        };
        source.fit_incident(device);
        source
    }
    fn target(device: &wgpu::Device, size: [u32; 2], label: &str) -> wgpu::TextureView {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::shading::gbuffer::COLOR,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
            .create_view(&Default::default())
    }
    /// Selects a variant, releases its predecessor's input groups, and
    /// sizes the incident radiance and the deferred light's targets for it.
    pub fn use_variant(&mut self, device: &wgpu::Device, variant: Variant) {
        if self.variant != variant {
            if let Some(old) = self
                .completions
                .get_mut(&self.variant)
                .and_then(Compiled::ready_mut)
            {
                old.forget();
            }
            if let Some(old) = self
                .compositions
                .get_mut(&self.variant)
                .and_then(Compiled::ready_mut)
            {
                old.forget();
            }
            self.variant = variant;
        }
        self.fit_incident(device);
    }

    fn passes(&mut self, compiler: &Compiler, variant: Variant) -> bool {
        let shader = &self.shaders[usize::from(variant.deferred_gi)];
        let completion_ready = self
            .completions
            .entry(variant)
            .or_default()
            .get(compiler, "reflection source completion", || {
                let shader = shader.clone();
                move |creator: &Creator<'_>| {
                    completion(creator, shader.get(creator.device()), variant)
                }
            })
            .is_some();
        let composition_ready = if variant.composition {
            self.compositions
                .entry(variant)
                .or_default()
                .get(compiler, "screen-space reflection composition", || {
                    let shader = shader.clone();
                    move |creator: &Creator<'_>| {
                        composition(creator, shader.get(creator.device()), variant)
                    }
                })
                .is_some()
        } else {
            true
        };
        completion_ready && composition_ready
    }

    fn completion(&mut self, compiler: &Compiler) -> bool {
        self.passes(compiler, self.variant)
    }

    /// `variant`'s passes without selecting it, for a variant the view
    /// takes in a later frame: made in place by a frame, queued by a
    /// planning pass.
    pub fn ask_variant(&mut self, compiler: &Compiler, variant: Variant) {
        self.passes(compiler, variant);
    }
    /// Sizes culling and the incident radiance for `size`, and lets go of
    /// every variant's groups, which bind the targets the view's resize
    /// replaced: a view resized and not rendered (a planar reflector's
    /// kept reflected view) would otherwise keep them (#1007).
    pub fn resize(&mut self, device: &wgpu::Device, size: [u32; 2]) {
        self.size = size;
        self.culling.resize(device, size);
        self.forget_inputs();
        self.fit_incident(device);
    }

    /// Lets go of every variant's groups when a bound G-buffer target view is
    /// replaced.
    pub fn forget_inputs(&mut self) {
        self.completions
            .values_mut()
            .filter_map(Compiled::ready_mut)
            .for_each(Completion::forget);
        self.compositions
            .values_mut()
            .filter_map(Compiled::ready_mut)
            .for_each(Composition::forget);
    }
    /// The incident radiance completion wrote; `None` when its variant
    /// writes none.
    pub fn incident(&self) -> Option<&wgpu::TextureView> {
        self.variant.incident.then_some(&self.incident)
    }
    /// The deferred light completion kept for diagnostics in the last
    /// frame it encoded, where its variant keeps it.
    #[cfg(any(test, feature = "diagnostics"))]
    pub fn deferred_light(&self) -> Option<&wgpu::TextureView> {
        self.light_kept.then_some(&self.deferred_light)
    }
    /// Reallocates the incident radiance and the deferred light's targets
    /// when their sizes differ from the variant's: the render size while
    /// completion writes them, else 1x1.
    fn fit_incident(&mut self, device: &wgpu::Device) {
        let variant = self.variant;
        let size = |written: bool| if written { self.size } else { [1, 1] };
        let sized = |view: &wgpu::TextureView, size: [u32; 2]| {
            let texture = view.texture();
            [texture.width(), texture.height()] == size
        };
        let incident = size(variant.incident);
        if !sized(&self.incident, incident) {
            self.incident = Self::target(device, incident, "incident radiance");
        }
        let light = size(variant.deferred_gi && variant.capture_light);
        if !sized(&self.deferred_light, light) {
            self.deferred_light = deferred_target(device, light, DEFERRED_LIGHT_FORMAT);
        }
        let sky = size(variant.deferred_gi && variant.composition);
        if !sized(&self.deferred_sky, sky) {
            self.deferred_sky = deferred_target(device, sky, DEFERRED_SKY_FORMAT);
        }
    }
    pub fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        (device, compiler): (&wgpu::Device, &Compiler),
        queue: &wgpu::Queue,
        input: Inputs<'_>,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        crate::counters::write_buffer(
            queue,
            &self.camera,
            0,
            bytemuck::bytes_of(&SourceCamera::new(input.camera, input.frame_fog)),
        );
        // With no probes, collection_buckets() is zero in both completion
        // and composition, even if a previous frame populated the tiles.
        if self.variant.environment && !input.environment.probes.is_empty() {
            self.culling.encode(
                encoder,
                (device, compiler),
                queue,
                input.depth,
                input.camera,
                &input.environment.probes.metadata,
                timing,
            );
        } else {
            self.culling.forget_inputs();
        }
        if !self.completion(compiler) {
            return;
        }
        let texture = wgpu::BindingResource::TextureView;
        let fog = input.fog;
        let resources = [
            (0, texture(input.scene)),
            (2, texture(input.output)),
            (3, texture(input.normal)),
            (4, texture(input.f0)),
            (5, texture(input.depth)),
            (6, self.camera.as_entire_binding()),
            (7, texture(input.lookup_tables)),
            (8, texture(input.environment.sky)),
            (
                10,
                wgpu::BindingResource::Sampler(input.environment.sampler),
            ),
            (12, input.environment.parameters.as_entire_binding()),
            (13, texture(input.environment.material)),
            (14, texture(&self.incident)),
            (17, texture(input.anisotropy)),
            (18, texture(&input.environment.probes.view)),
            (19, input.environment.probes.metadata.as_entire_binding()),
            (21, self.culling.tiles.as_entire_binding()),
            (22, texture(input.ambient_occlusion)),
            (24, texture(input.ambient)),
            (25, texture(fog.view)),
            (26, wgpu::BindingResource::Sampler(fog.sampler)),
        ];
        self.light_kept = false;
        let Some(completion) = self
            .completions
            .get_mut(&self.variant)
            .and_then(Compiled::ready_mut)
        else {
            return;
        };
        let group = completion.groups.get(
            input.ambient_occlusion_half,
            device,
            "reflection source inputs",
            &resources,
        );
        let deferred_gi = completion.deferred_gi.as_mut().map(|cached| {
            let gi = input
                .deferred_gi
                .expect("a variant that defers the sample has its inputs");
            cached.get(
                device,
                "reflection source deferred dynamic GI",
                &[
                    (0, gi.frame.as_entire_binding()),
                    (1, texture(gi.probes)),
                    (2, wgpu::BindingResource::Sampler(gi.sampler)),
                    (3, texture(&self.deferred_light)),
                    (4, texture(&self.deferred_sky)),
                    (5, texture(gi.irradiance_volume)),
                ],
            )
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("reflection source completion"),
            timestamp_writes: timing.and_then(|t| t.compute_pass("reflection source completion")),
        });
        pass.set_pipeline(&completion.pipeline);
        pass.set_bind_group(0, group, &[]);
        if let Some(group) = deferred_gi {
            pass.set_bind_group(1, group, &[]);
        }
        let [width, height] = self.size;
        pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        self.light_kept = self.variant.deferred_gi && self.variant.capture_light;
    }

    /// Adds each traced lobe's specular into `input.output`: its split-sum
    /// response times `screen_space` (rgb radiance, a confidence) blended over
    /// the receiver's environment and probe specular, fogged as completion
    /// fogs, with `world_space` filling its misses when world-space rays ran;
    /// where `surface_depth` is nearer than the opaque depth (under a blended
    /// receiver, whose `screen_space` is), the environment and probe
    /// specular alone. `encode` must have run this frame with the same
    /// inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn compose(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        device: &wgpu::Device,
        input: Inputs<'_>,
        surface_depth: &wgpu::TextureView,
        screen_space: &wgpu::TextureView,
        world_space: Option<&wgpu::TextureView>,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let world_space = world_space.unwrap_or(&self.no_world);
        let texture = wgpu::BindingResource::TextureView;
        let fog = input.fog;
        let resources = [
            (0, texture(input.scene)),
            (3, texture(input.normal)),
            (4, texture(input.f0)),
            (5, texture(input.depth)),
            (6, self.camera.as_entire_binding()),
            (7, texture(input.lookup_tables)),
            (8, texture(input.environment.sky)),
            (
                10,
                wgpu::BindingResource::Sampler(input.environment.sampler),
            ),
            (12, input.environment.parameters.as_entire_binding()),
            (13, texture(input.environment.material)),
            (17, texture(input.anisotropy)),
            (18, texture(&input.environment.probes.view)),
            (19, input.environment.probes.metadata.as_entire_binding()),
            (20, texture(screen_space)),
            (21, self.culling.tiles.as_entire_binding()),
            (22, texture(input.ambient_occlusion)),
            (23, texture(world_space)),
            (25, texture(fog.view)),
            (26, wgpu::BindingResource::Sampler(fog.sampler)),
            (27, texture(surface_depth)),
            (28, texture(&self.deferred_sky)),
        ];
        // Not in a planning pass whose composition is still compiling.
        let Some(composition) = self
            .compositions
            .get_mut(&self.variant)
            .and_then(Compiled::ready_mut)
        else {
            return;
        };
        let group = composition.groups.get(
            input.ambient_occlusion_half,
            device,
            "screen-space reflection composition",
            &resources,
        );
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("screen-space reflection composition"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: input.output,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            timestamp_writes: timing.and_then(|t| t.render_pass("reflection composition")),
            ..Default::default()
        });
        pass.set_pipeline(&composition.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// A target completion's deferred light provider writes, of `format`.
fn deferred_target(
    device: &wgpu::Device,
    size: [u32; 2],
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    crate::view::targets::target_with_usage(
        device,
        "reflection source deferred dynamic GI",
        size,
        format,
        wgpu::TextureUsages::STORAGE_BINDING,
    )
}

#[cfg(test)]
pub(crate) fn mirrors() -> [crate::shading::layout_tests::Mirror; 2] {
    use crate::shading::layout_tests::mirror;
    [
        mirror!(
            "reflection_source",
            "SourceCamera",
            SourceCamera,
            [inverse, eye, forward, flags, sky_affect, fog]
        ),
        mirror!(
            "reflection_source",
            "ReflectionEnvironment",
            ReflectionEnvironment,
            [yaw, intensity, fade, traced]
        ),
    ]
}

/// The constants with WGSL twins.
#[cfg(test)]
pub(crate) fn constants() -> [crate::shading::layout_tests::Constant; 3] {
    use crate::shading::layout_tests::Constant;
    [
        Constant::new(
            "reflection_source",
            "AMBIENT_VISIBILITY_OPEN",
            naga::Literal::U32(crate::view::targets::AMBIENT_VISIBILITY_OPEN),
        ),
        Constant::new(
            "reflection_source",
            "SOURCE_FOG",
            naga::Literal::U32(SOURCE_FOG),
        ),
        Constant::new(
            "reflection_source",
            "SOURCE_ORTHOGRAPHIC",
            naga::Literal::U32(SOURCE_ORTHOGRAPHIC),
        ),
    ]
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod incident_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod receiver_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod infinity_tests;
