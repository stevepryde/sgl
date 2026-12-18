//! Dynamic GI: the scene's dynamic GI volumes of probes, its cascades, each
//! kept up by rays through the scene's ray source each frame, within a
//! budget of rays they share, as Wicked Engine's DDGI keeps its own
//! (`wiRenderer::DDGI`, df44c3d wiRenderer.cpp 12412–12618): each probe's
//! rays allocated on its turns from its irradiance estimator, traced with
//! each hit shaded as the probe-hit receiver kind, then blended into its
//! irradiance and depth maps, the probe moving away from surfaces it nears.
//! The shaders are in `dynamic_gi/`, with their pipelines in `pipelines`
//! and the buffers they share in `buffers`; the probe texture's layout and
//! the sample are `shading::dynamic_gi`'s.
//!
//! Placement: first after prepare, as Wicked updates DDGI in its scene
//! update before any camera pass (wiRenderPath3D.cpp 905–940): its hits take
//! their light's visibility from rays, so it needs nothing of the shadows,
//! no depth and no camera pass, and every view that shades reads it.
//!
//! Reads: the volume's lit group 0 (its lights and decals, the frame's
//! directional lights, environment and hemisphere fill, and every cascade's
//! probes from the last frame for the bounce), the scene's group 1 (the ray
//! source), the camera (its frustum) and its own state.
//! Writes: the probe texture, a layer to each cascade, which lit group 0
//! lends every view that shades, and its state.
//! Honours: `Settings::dynamic_gi` (the most rays a probe traces), while
//! the scene holds a volume.
//! Timing groups: `dynamic GI allocation`, `dynamic GI rays`, `dynamic GI
//! blend`, each over every cascade: a pass each in a timed frame, one pass
//! for the three otherwise.
//!
//! Cascades: every cascade's rays are allocated, then every cascade's
//! traced, then every cascade's blended, a timing group each, so each ray's
//! hit takes every cascade's light as the last frame left it and no pass
//! reads a layer another writes. The allocation runs from the coarsest
//! cascade to the finest, each taking its own part of the frame's budget
//! and what the coarser ones left of theirs, which the stack's ledger
//! carries from one to the next (`buffers::budget_part`). The trace and the
//! blends read the counts the allocation left in its own buffer, so no copy
//! divides the passes. A paused cascade's trace and blends dispatch no
//! workgroups. A cascade pauses only while every other had settled too,
//! since its hits take their light.
//!
//! History: the probes' state, world-space about each probe's centre. It
//! takes no renderer reset: it is keyed on the scene's identity and the
//! lattices its cascades lie on, each cascade's on its own lattice, and a
//! cascade starts afresh when its lattice is another, as all do for another
//! scene or after a submitted frame that did not run the stage. A scroll
//! keeps it: probes are stored at their lattice coordinate plus the volume's
//! scroll, wrapping, as RTXGI's infinite scrolling volume stores its probes
//! (its probe scroll offsets; practice only), so the probes that stay keep
//! their texels, and a frame that scrolls clears the planes that enter,
//! which start as probes not yet blended. State that must agree with a
//! submitted frame is on the GPU; the key and the placements are committed
//! at `finish_frame`, so an abandoned frame leaves both as they were.
use crate::Scene;
use crate::content::dynamic_gi::{Cascades, DYNAMIC_GI_MAX_CASCADES};
use crate::scene::dynamic_gi::{InstalledVolume, ProbePlacement};
use crate::view::compile::{Compiled, Creator};
use crate::view::compute_groups::ComputeGroups;
use crate::view::effective::Effective;
use crate::view::frame::FrameContext;
use crate::view::pipelines::LitConstants;
use buffers::{
    ALLOCATION_BLEND_GROUPS, ALLOCATION_SETTLED, CLAIM_THREADS, CONVERGENCE_SUMS, UNIFORM_SETTLED,
    VolumeUniform, budget_part, dispatch,
};
use frame::{MovingBounds, frustum, moving_bounds};
use glam::{I64Vec3, IVec3};
#[cfg(feature = "diagnostics")]
pub use inputs::DynamicGiChanges;
use inputs::Inputs;
use pipelines::{Pipelines, Trace};
use volume::{Layouts, Volume, ledger, probe_texture};

mod buffers;
mod emitters;
mod frame;
mod inputs;
#[cfg(feature = "diagnostics")]
pub(crate) mod observe;
pub(crate) mod pipelines;
mod volume;

/// The longest distance a ray's depth counts, in spacings along the
/// volume's longest: Wicked's max_distance (wiScene.cpp 1037).
const MAX_DISTANCE_SPACINGS: f32 = 1.5;

/// What the probes' state is kept for: a scene and the lattices its
/// cascades lie on, in their order, which a scroll and a move of the render
/// origin keep.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Key {
    scene: u64,
    lattices: Cascades<u64>,
}

impl Key {
    /// `scene`'s installed cascades', or none where it holds no volume.
    fn of(scene: &Scene) -> Option<Self> {
        scene.dynamic_gi[0]?;
        Some(Self {
            scene: scene.id,
            lattices: scene
                .dynamic_gi
                .map(|volume| volume.map(|volume| volume.lattice)),
        })
    }
}

/// A scene's cascades' probes: the probe texture every view samples and
/// each cascade's volume, whose blends write its layer.
struct Stack {
    key: Key,
    /// Every cascade's probes, a layer to each, as lit group 0 binds them.
    probes: wgpu::TextureView,
    volumes: Cascades<Volume>,
    /// What the last frame that ran the probes followed (`Inputs`).
    inputs: Option<Inputs>,
}

impl Stack {
    /// Layer `layer` of its probe texture, as a copy names it.
    fn layer(&self, layer: u32) -> wgpu::TexelCopyTextureInfo<'_> {
        wgpu::TexelCopyTextureInfo {
            texture: self.probes.texture(),
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: 0,
                y: 0,
                z: layer,
            },
            aspect: wgpu::TextureAspect::All,
        }
    }

    /// The probes for `key`'s cascades, placed as `installed`, in a probe
    /// texture of their own: each cascade's are `committed`'s on the same
    /// lattice, while `committed` is the same scene's, and else fresh ones.
    /// Returns with it the layer of `committed`'s texture each cascade's
    /// probes continue from, which the frame copies into this one's.
    fn new(
        device: &wgpu::Device,
        layouts: &Layouts,
        (key, installed): (Key, &Cascades<InstalledVolume>),
        committed: Option<&Stack>,
        max_rays: u32,
    ) -> (Self, Cascades<u32>) {
        let committed = committed.filter(|committed| committed.key.scene == key.scene);
        let layers = installed.iter().flatten().count() as u32;
        let ledger = ledger(device);
        let probes = probe_texture(
            device,
            "dynamic GI probes",
            installed.iter().flatten().map(|volume| volume.probes),
            layers,
        );
        let mut continued = [None; DYNAMIC_GI_MAX_CASCADES];
        let volumes = std::array::from_fn(|cascade| {
            let installed = installed[cascade]?;
            let layer = (&probes, &ledger, cascade as u32);
            let from = committed.and_then(|committed| {
                let from = committed
                    .key
                    .lattices
                    .iter()
                    .position(|&lattice| lattice == Some(installed.lattice))?;
                Some((from, committed.volumes[from].as_ref()?))
            });
            Some(match from {
                Some((from, volume)) => {
                    continued[cascade] = Some(from as u32);
                    volume.continued(device, layouts, layer, max_rays)
                }
                None => Volume::new(device, layouts, layer, installed, max_rays),
            })
        });
        (
            Self {
                key,
                probes,
                volumes,
                inputs: None,
            },
            continued,
        )
    }
}

/// The dynamic GI stage. Owns its pipelines, the cascades' probes and their
/// state, and a stand-in lit group 0 binds while no volume runs.
pub(crate) struct DynamicGi {
    layouts: Layouts,
    pipelines: Compiled<Pipelines>,
    /// The trace's programs, laid out on the first frame that traces.
    trace: Option<Trace>,
    /// The bounds a frame writes to each cascade's moving bounds.
    moving: MovingBounds,
    sources: emitters::Cache,
    stand_in: wgpu::TextureView,
    /// The probes of the last submitted frame that ran the stage.
    committed: Option<Stack>,
    /// What the frame being rendered does with them, which `finish_frame`
    /// commits; an abandoned frame's is dropped by the next.
    rendered: Option<Rendered>,
    /// The placements of the cascades the rendered frame runs, which
    /// `finish_frame` commits with them.
    rendered_installed: Cascades<InstalledVolume>,
    /// What the rendered frame's probes followed, which `finish_frame`
    /// commits with them.
    rendered_inputs: Option<Inputs>,
    /// The observation, from the first observed frame on.
    #[cfg(feature = "diagnostics")]
    observer: Option<observe::Observer>,
    /// The frames the renderer has finished: the number of the frame being
    /// rendered, which its reports carry.
    #[cfg(feature = "diagnostics")]
    finished: u64,
}

/// What a rendered frame does with the probes.
enum Rendered {
    /// It does not run the stage.
    Off,
    /// It runs the scene's cascades (`DynamicGi::rendered_installed`).
    On {
        /// The probes it runs where the committed ones are not for these
        /// cascades, which it leaves as they were until it is submitted,
        /// and the layer of the committed probe texture each cascade's
        /// continue from. Without them it continues the committed probes.
        fresh: Option<Box<(Stack, Cascades<u32>)>>,
    },
}

impl DynamicGi {
    /// Set up the neutral probe binding. The first actual dispatch prepares
    /// the pipelines, which stay available across disabled frames.
    pub fn new(device: &wgpu::Device) -> Self {
        let layouts = Layouts::new(device);
        Self {
            pipelines: Compiled::default(),
            trace: None,
            moving: MovingBounds::default(),
            sources: Default::default(),
            stand_in: probe_texture(device, "no dynamic GI probes", std::iter::empty(), 1),
            layouts,
            committed: None,
            rendered: None,
            rendered_installed: [None; DYNAMIC_GI_MAX_CASCADES],
            rendered_inputs: None,
            #[cfg(feature = "diagnostics")]
            observer: None,
            #[cfg(feature = "diagnostics")]
            finished: 0,
        }
    }

    /// The probes the frame being rendered runs, with their placements, or
    /// none where it runs none or none is being rendered.
    fn running(&self) -> Option<(&Stack, &Cascades<InstalledVolume>)> {
        match &self.rendered {
            Some(Rendered::On { fresh }) => Some((
                match fresh {
                    Some(fresh) => &fresh.0,
                    None => self.committed.as_ref()?,
                },
                &self.rendered_installed,
            )),
            _ => None,
        }
    }

    /// The probes lit group 0 binds: the rendered frame's, else the
    /// committed ones, else a stand-in.
    pub fn probes(&self) -> &wgpu::TextureView {
        match &self.rendered {
            Some(Rendered::Off) => &self.stand_in,
            Some(Rendered::On { .. }) => self
                .running()
                .map_or(&self.stand_in, |(stack, _)| &stack.probes),
            None => self
                .committed
                .as_ref()
                .map_or(&self.stand_in, |stack| &stack.probes),
        }
    }

    /// The committed probes, those of the last submitted frame that ran
    /// the stage, with the placements that frame gave them, while they are
    /// for `scene`'s installed cascades' lattices: what a probe capture
    /// between frames is lit by. A frame rendered since and abandoned, and a
    /// scroll no frame has run, do not change them.
    pub fn lights(&self, scene: &Scene) -> Option<(Cascades<ProbePlacement>, &wgpu::TextureView)> {
        let stack = self.committed.as_ref()?;
        (Some(stack.key) == Key::of(scene)).then(|| {
            let placements = std::array::from_fn(|cascade| {
                let volume = stack.volumes[cascade].as_ref()?;
                Some(volume.installed.placement(scene.origin()))
            });
            (placements, &stack.probes)
        })
    }

    /// What lit group 0 binds where no probes light the view.
    pub fn stand_in(&self) -> &wgpu::TextureView {
        &self.stand_in
    }

    /// Chooses the frame's probes: the committed ones where they are for
    /// the scene and its cascades' lattices, else a stack of each cascade's
    /// committed probes or fresh ones, and none while the stage does not
    /// run.
    pub fn prepare(&mut self, device: &wgpu::Device, scene: &Scene, effective: &Effective) {
        #[cfg(feature = "diagnostics")]
        if let Some(observer) = &mut self.observer {
            observer.queue.begin();
        }
        let (Some(max_rays), Some(key)) = (effective.dynamic_gi, Key::of(scene)) else {
            if let Some(trace) = &mut self.trace {
                trace.paths.forget_inputs();
            }
            self.rendered = Some(Rendered::Off);
            return;
        };
        let installed = *scene.dynamic_gi;
        let fresh = match &mut self.committed {
            Some(stack) if stack.key == key => {
                for volume in stack.volumes.iter_mut().flatten() {
                    if volume.max_rays != max_rays {
                        volume.set_max_rays(device, &self.layouts, max_rays);
                    }
                }
                None
            }
            committed => Some(Box::new(Stack::new(
                device,
                &self.layouts,
                (key, &installed),
                committed.as_ref(),
                max_rays,
            ))),
        };
        self.rendered_installed = installed;
        self.rendered = Some(Rendered::On { fresh });
    }

    /// Intermediate offline submissions can write through the committed
    /// stack, including cascades shared with a resized stack. Discard both
    /// sides together on abort. A planning pass alone never comes here.
    pub fn abandon_capture(&mut self) {
        if matches!(self.rendered.take(), Some(Rendered::On { .. })) {
            self.committed = None;
            self.rendered_inputs = None;
        }
    }

    /// After the caller submitted the rendered frame: its probes become the
    /// committed ones.
    pub fn finish_frame(&mut self) {
        #[cfg(feature = "diagnostics")]
        {
            if let Some(observer) = &mut self.observer {
                observer.queue.submitted();
            }
            self.finished += 1;
        }
        let inputs = self.rendered_inputs.take();
        match self.rendered.take() {
            None => {}
            Some(Rendered::Off) => self.committed = None,
            Some(Rendered::On { fresh }) => {
                if let Some(fresh) = fresh {
                    self.committed = Some(fresh.0);
                }
                if let Some(stack) = &mut self.committed {
                    stack.inputs = inputs;
                    let installed = self.rendered_installed;
                    for (volume, installed) in stack.volumes.iter_mut().zip(installed) {
                        if let (Some(volume), Some(installed)) = (volume, installed) {
                            volume.installed = installed;
                            volume.frame = volume.frame.wrapping_add(1);
                        }
                    }
                }
            }
        }
    }

    /// Allocates, traces and blends the frame's rays.
    pub fn encode(&mut self, ctx: &mut FrameContext<'_>) {
        let Some(max_rays) = ctx.effective.dynamic_gi else {
            return;
        };
        let Self {
            layouts,
            pipelines,
            trace,
            moving,
            committed,
            rendered,
            rendered_installed: installed,
            rendered_inputs,
            ..
        } = self;
        let Some(Rendered::On { fresh }) = &*rendered else {
            return;
        };
        let Some(stack) = fresh
            .as_deref()
            .map(|fresh| &fresh.0)
            .or(committed.as_ref())
        else {
            return;
        };
        let lit = LitConstants {
            ray_hdr: ctx.scene.ray_emission.gi(),
            ..LitConstants::of(ctx.scene)
        };
        // Both sets are asked for before a planning pass that lacks one
        // leaves the update out.
        let pipelines = pipelines.get(ctx.compiler, "dynamic GI", || {
            let layouts = layouts.clone();
            move |creator: &Creator<'_>| Pipelines::new(creator, &layouts)
        });
        let trace = trace
            .get_or_insert_with(|| Trace::new(layouts, &ctx.bindings.lit, &ctx.bindings.scene));
        #[cfg(feature = "diagnostics")]
        let observer = observe::Observer::for_frame(&mut self.observer, ctx);
        #[cfg(feature = "diagnostics")]
        trace
            .paths
            .observe(ctx.effective.dynamic_gi_observation, observer.is_some());
        let form = trace.pipeline((ctx.device, ctx.compiler), lit, ctx.hardware_rays);
        let (Some(pipelines), Some(form)) = (pipelines, form) else {
            return;
        };
        let sources = self.sources.sources(ctx.scene, ctx.input.visibility_mask);
        let mut inputs = Inputs::of(ctx, max_rays, sources);
        // A stack made for this frame restarts every cascade's convergence:
        // one that starts or leaves changes the light the others' hits take.
        // A replacement stack may keep a subset of the old lattices.
        // Preserve the submitted cursor when any of its probes survive.
        let last = match fresh {
            None => stack.inputs.as_ref(),
            Some(fresh) if fresh.1.iter().any(Option::is_some) => {
                committed.as_ref().and_then(|stack| stack.inputs.as_ref())
            }
            Some(_) => None,
        };
        let mut changes = inputs.advance(last);
        changes.restarted |= fresh.is_some();
        let revision = last.map_or(inputs.local_revision, |old| old.local_revision);
        // Distinguish a local event from a full content/lighting change.
        let changed = if inputs.global_change(last, changes) {
            1
        } else if changes.scene_edits {
            2
        } else {
            0
        };
        *rendered_inputs = Some(inputs);
        let camera = ctx.input.camera;

        let count = installed.iter().flatten().count();
        // Each cascade the frame runs: its volume, its uniform and its
        // trace's group 3.
        let cascades: Cascades<(&Volume, VolumeUniform, wgpu::BindGroup)> =
            std::array::from_fn(|cascade| {
                let (volume, installed) = (stack.volumes[cascade].as_ref()?, installed[cascade]?);
                let ProbePlacement {
                    volume: placement,
                    scroll,
                    ..
                } = installed.placement(ctx.scene.origin());
                // The whole spacings the volume has moved since the last
                // frame that ran it; a move of a whole lattice or more
                // clears every probe.
                let probes = I64Vec3::from_array(placement.probes.map(i64::from));
                let scrolled = (installed.scroll - volume.installed.scroll)
                    .clamp(-probes, probes)
                    .as_ivec3();
                moving_bounds(ctx.scene, &placement, camera.eye, moving);
                let mut uniform = VolumeUniform {
                    origin: placement.origin.to_array(),
                    max_distance: placement.spacing.max_element() * MAX_DISTANCE_SPACINGS,
                    spacing: placement.spacing.to_array(),
                    max_rays,
                    probes: placement.probes,
                    probe_count: volume::probe_count(placement.probes) as u32,
                    frustum: frustum(camera.projection * camera.view),
                    eye: camera.eye.to_array(),
                    frame: volume.frame,
                    budget: budget_part(max_rays, cascade, count),
                    moving_count: moving.bounds.len() as u32,
                    changed,
                    edit_frames: inputs.edit_frames,
                    scroll,
                    cascade: cascade as u32,
                    scrolled: scrolled.to_array(),
                    geometry_frames: inputs.geometry_frames,
                    edit_count: 0,
                    padding_edit_count: 0,
                    padding_edits: [0; 2],
                    settled: [1; DYNAMIC_GI_MAX_CASCADES],
                    // Keep the unwrapped lattice cell when the render origin
                    // moves or a cascade changes layers. Only a full 2^32
                    // cells repeat the hash input along a given axis.
                    emitter_info: sources.info,
                    emitters: sources.triangles,
                    sampling_origin: [
                        installed.scroll.x as u32,
                        installed.scroll.y as u32,
                        installed.scroll.z as u32,
                        placement.spacing.x.to_bits()
                            ^ placement.spacing.y.to_bits().rotate_left(11)
                            ^ placement.spacing.z.to_bits().rotate_left(22),
                    ],
                };
                frame::local_edits(
                    ctx.scene,
                    &sources,
                    &ctx.values.frame.directional_lights,
                    revision,
                    &mut uniform,
                    &mut moving.bounds,
                );
                let buffers = &volume.buffers;
                if !moving.bounds.is_empty() {
                    crate::counters::write_buffer(
                        ctx.queue,
                        &buffers.moving_bounds,
                        0,
                        bytemuck::cast_slice(&moving.bounds),
                    );
                }
                crate::counters::write_buffer(
                    ctx.queue,
                    &buffers.uniform,
                    0,
                    bytemuck::bytes_of(&uniform),
                );
                let entries = [
                    (0, buffers.uniform.as_entire_binding()),
                    (1, wgpu::BindingResource::TextureView(&volume.rays.list)),
                    (2, wgpu::BindingResource::TextureView(&volume.rays.results)),
                    (
                        3,
                        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &buffers.allocation,
                            offset: 0,
                            size: std::num::NonZeroU64::new(16),
                        }),
                    ),
                ];
                #[cfg(feature = "diagnostics")]
                if let Some(observer) = observer.as_deref() {
                    observer.prepare(ctx.device, &mut trace.paths, cascade, &volume.rays);
                }
                let trace_group =
                    trace
                        .paths
                        .group_at(ctx.device, ctx.hardware_rays, cascade, &entries);
                Some((volume, uniform, trace_group))
            });
        let timing = ctx.timing;
        let encoder = &mut *ctx.encoder;
        // A stack made for this frame takes the probes that continue from
        // the committed one's layers.
        if let (Some(fresh), Some(committed)) = (fresh, committed.as_ref()) {
            for (cascade, (from, volume)) in fresh.1.iter().zip(&stack.volumes).enumerate() {
                let (Some(from), Some(volume)) = (from, volume) else {
                    continue;
                };
                encoder.copy_texture_to_texture(
                    committed.layer(*from),
                    stack.layer(cascade as u32),
                    volume.extent(),
                );
            }
        }
        // Whether each other cascade had settled in the last frame, before
        // this frame's allocations are cleared.
        for (cascade, (volume, ..)) in cascades.iter().flatten().enumerate() {
            for (other, (settled, ..)) in cascades.iter().flatten().enumerate() {
                if other != cascade {
                    encoder.copy_buffer_to_buffer(
                        &settled.buffers.allocation,
                        ALLOCATION_SETTLED,
                        &volume.buffers.uniform,
                        UNIFORM_SETTLED + 4 * other as u64,
                        4,
                    );
                }
            }
        }
        for (volume, ..) in cascades.iter().flatten() {
            encoder.clear_buffer(&volume.buffers.allocation, 0, None);
            encoder.clear_buffer(&volume.buffers.convergence, 0, Some(CONVERGENCE_SUMS));
        }
        // The allocations, the rays and the blend, with no encoder command
        // between them.
        let mut passes = ComputeGroups::new(encoder, timing, "dynamic GI");
        // The allocations, from the coarsest cascade, each taking what the
        // coarser ones left of the frame's budget (the ledger).
        {
            let pass = passes.group("dynamic GI allocation");
            for (volume, uniform, _) in cascades.iter().rev().flatten() {
                let rays = &volume.rays;
                if IVec3::from_array(uniform.scrolled) != IVec3::ZERO {
                    pass.set_bind_group(0, &rays.update, &[]);
                    pass.set_pipeline(&pipelines.scroll);
                    pass.dispatch_workgroups(uniform.probe_count.div_ceil(64), 1, 1);
                }
                pass.set_bind_group(0, &rays.allocate, &[]);
                pass.set_pipeline(&pipelines.rank);
                pass.dispatch_workgroups(uniform.probe_count.div_ceil(64), 1, 1);
                pass.set_pipeline(&pipelines.threshold);
                pass.dispatch_workgroups(1, 1, 1);
                let blocks = dispatch(uniform.probe_count.div_ceil(CLAIM_THREADS));
                for pipeline in [&pipelines.claim_sums, &pipelines.claim, &pipelines.list] {
                    pass.set_pipeline(pipeline);
                    pass.dispatch_workgroups(blocks[0], blocks[1], 1);
                }
                pass.set_pipeline(&pipelines.prepare_trace);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_bind_group(0, &rays.list_rays, &[]);
                pass.set_pipeline(&pipelines.list_rays);
                pass.dispatch_workgroups_indirect(
                    &volume.buffers.allocation,
                    ALLOCATION_BLEND_GROUPS,
                );
            }
        }
        {
            let pass = passes.group("dynamic GI rays");
            pass.set_pipeline(
                trace.pipelines[&(lit, form)]
                    .ready()
                    .expect("the trace's pipeline was made above"),
            );
            pass.set_bind_group(0, ctx.bindings.volume_lit(), &[]);
            pass.set_bind_group(1, &ctx.scene.scene_group, &[]);
            if let Some(maps) = ctx.scene.materials.ray_maps() {
                pass.set_bind_group(2, maps, &[]);
            }
            for (volume, _, trace_group) in cascades.iter().flatten() {
                pass.set_bind_group(3, trace_group, &[]);
                pass.dispatch_workgroups_indirect(&volume.buffers.allocation, 0);
            }
        }
        {
            let pass = passes.group("dynamic GI blend");
            for (volume, ..) in cascades.iter().flatten() {
                let allocation = &volume.buffers.allocation;
                pass.set_bind_group(0, &volume.rays.update, &[]);
                pass.set_pipeline(&pipelines.update_irradiance);
                pass.dispatch_workgroups_indirect(allocation, ALLOCATION_BLEND_GROUPS);
                pass.set_pipeline(&pipelines.update_depth);
                pass.dispatch_workgroups_indirect(allocation, ALLOCATION_BLEND_GROUPS);
                pass.set_pipeline(&pipelines.settle);
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
        drop(passes);
        #[cfg(feature = "diagnostics")]
        if let Some(observer) = observer {
            observer.observe(
                ctx.device,
                encoder,
                &mut trace.paths,
                cascades.each_ref().map(|cascade| {
                    cascade.as_ref().map(|(volume, uniform, _)| {
                        (
                            *volume,
                            observe::Frame {
                                number: self.finished,
                                cascade: uniform.cascade,
                                probes: uniform.probe_count,
                                changes,
                                scrolled: uniform.scrolled,
                                moving_bounds: uniform.moving_count,
                            },
                        )
                    })
                }),
            );
        }
    }

    /// The observed frames read back since the last call, oldest first,
    /// each frame's cascades finest first.
    #[cfg(feature = "diagnostics")]
    pub fn take_reports(
        &mut self,
        device: &wgpu::Device,
    ) -> Vec<crate::diagnostics::DynamicGiReport> {
        self.observer
            .as_mut()
            .map_or_else(Vec::new, |observer| observer.take_reports(device))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
impl DynamicGi {
    /// Cascade `cascade`'s volume in the last frame that ran the stage.
    fn test_volume(&self, cascade: usize) -> Option<&Volume> {
        let stack = match &self.rendered {
            Some(Rendered::On {
                fresh: Some(fresh), ..
            }) => &fresh.0,
            _ => self.committed.as_ref()?,
        };
        stack.volumes[cascade].as_ref()
    }

    /// The rays the last frame that ran the stage traced for `cascade`.
    pub fn test_traced_rays(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cascade: usize,
    ) -> u32 {
        let Some(volume) = self.test_volume(cascade) else {
            return 0;
        };
        crate::test_support::read_words(device, queue, &volume.buffers.allocation)
            [(buffers::ALLOCATION_RAYS / 4) as usize]
    }

    /// Whether the last frame that ran the stage paused `cascade`.
    pub fn test_paused(&self, device: &wgpu::Device, queue: &wgpu::Queue, cascade: usize) -> bool {
        let Some(volume) = self.test_volume(cascade) else {
            return false;
        };
        crate::test_support::read_words(device, queue, &volume.buffers.allocation)
            [std::mem::offset_of!(buffers::Allocation, paused) / 4]
            != 0
    }

    /// The rays each probe of `cascade` traced beside its fixed rays in the
    /// last frame that ran the stage, by its stored index: none off its
    /// turn.
    pub fn test_probe_rays(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cascade: usize,
    ) -> Vec<u32> {
        let Some(volume) = self.test_volume(cascade) else {
            return Vec::new();
        };
        let count = volume::probe_count(volume.installed.probes) as usize;
        crate::test_support::read_words(device, queue, &volume.buffers.ray_counts)[..count].to_vec()
    }

    /// What `cascade`'s probes hold after the last frame that ran the
    /// stage, each resource's words by its name: its layer of the probe
    /// texture every view samples, the blends' history, the probes' states,
    /// the rays each traced and their results.
    pub fn test_state(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cascade: usize,
    ) -> Vec<(&'static str, Vec<u32>)> {
        let Some(volume) = self.test_volume(cascade) else {
            return Vec::new();
        };
        let words = |buffer| crate::test_support::read_words(device, queue, buffer);
        // The texture's layers follow one another.
        let texture = volume.probes.texture();
        let layers = crate::test_support::read(device, queue, texture, 8);
        let layer = layers.len() / texture.size().depth_or_array_layers as usize;
        let probes = &layers[cascade * layer..][..layer];
        let buffers = &volume.buffers;
        let results = crate::test_support::read(device, queue, volume.rays.results.texture(), 16);
        vec![
            ("probe texture", bytemuck::pod_collect_to_vec(probes)),
            ("irradiance estimators", words(&buffers.variance)),
            ("depth history", words(&buffers.depth_history)),
            ("probe states", words(&buffers.probe_states)),
            ("ray counts", words(&buffers.ray_counts)),
            ("ray results", bytemuck::pod_collect_to_vec(&results)),
        ]
    }

    /// Each probe of `cascade`'s share of back faces
    /// (`DdgiProbe::backfaces`), by its stored index, after the last frame
    /// that ran the stage.
    pub fn test_backface_shares(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cascade: usize,
    ) -> Vec<f32> {
        let Some(volume) = self.test_volume(cascade) else {
            return Vec::new();
        };
        crate::test_support::read_words(device, queue, &volume.buffers.probe_states)
            .chunks_exact(4)
            .map(|state| (state[1] >> 20) as f32 / 1024.)
            .collect()
    }

    /// Each probe of `cascade`'s relocated offset from its rest position
    /// (`DdgiProbe::offset`), in half spacings, by its stored index, after
    /// the last frame that ran the stage.
    pub fn test_offsets(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cascade: usize,
    ) -> Vec<[f32; 3]> {
        let Some(volume) = self.test_volume(cascade) else {
            return Vec::new();
        };
        crate::test_support::read_words(device, queue, &volume.buffers.probe_states)
            .chunks_exact(4)
            .map(|state| {
                let bytes: &[u8] = bytemuck::cast_slice(&state[..2]);
                [0, 2, 4].map(|at| crate::test_support::half(&bytes[at..]))
            })
            .collect()
    }
}

/// The layouts this stage mirrors.
#[cfg(test)]
pub(crate) fn mirrors() -> Vec<crate::shading::layout_tests::Mirror> {
    let mut mirrors = buffers::mirrors();
    #[cfg(feature = "diagnostics")]
    mirrors.extend(observe::mirrors());
    mirrors
}

/// The constants this stage shares with its shaders.
#[cfg(test)]
pub(crate) fn constants() -> Vec<crate::shading::layout_tests::Constant> {
    let mut constants = buffers::constants();
    #[cfg(feature = "diagnostics")]
    constants.extend(observe::constants());
    constants
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod allocation_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod cascade_sample_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod cascade_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod sample_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) mod tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod update_tests;
