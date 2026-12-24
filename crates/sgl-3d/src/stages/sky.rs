//! Sky: the procedural sky's tables (`FrameEnvironment::Sky`), Hillaire
//! 2020's as Bevy 9d12036 ports them (`bevy_pbr/src/atmosphere`): the
//! transmittance table (256×128), the multiple-scattering table (32×32) and
//! the sky-view table (400×200), RGBA16F, over `shading/sky.wgsl`'s model
//! (the architecture's Sky). One per view; a probe capture runs one of its
//! own for its position.
//!
//! Each table is computed only when what it depends on differs from what it
//! holds: transmittance and multiple scattering from the sky's medium
//! (`Sky::rayleigh`, `mie`, `ozone` and `ground_albedo`); the sky view from
//! the medium, the frame's directional lights as given (above the air) and
//! the camera's distance from the planet's centre. Bevy computes every table
//! every frame (`atmosphere/node.rs`). What a table holds is recorded when
//! the frame that computed it is finished (S3D-4, D-58); a table a frame
//! that is not finished computed holds what no frame recorded, so the next
//! frame computes it again, whatever its inputs (X-4 in
//! `specs/sgl3d-history.md`).
//!
//! Then its environment atlas (`environment`): Three r185's PMREM atlas in
//! the format a map supplies, refreshed in place one step a frame over a
//! 16-step cycle that starts when the sky-view table or the resolved layer
//! has changed since capture, and whole on a new atlas or where the game
//! cuts the camera to a sky the atlas does not hold (X-5).
//!
//! The pipelines are compiled and the tables and atlas made on the first
//! frame whose environment is a sky; they are dropped on a rendered frame
//! whose environment is not. They are the world's sky, not screen-sized
//! and not the view's picture: a resize, and any other restart of the
//! view's history, neither remakes them nor restarts the atlas's cycle
//! (D-179).
//!
//! Reads: `FrameInput::environment`'s `Sky`, the frame's directional lights,
//! the camera's eye and whether the game cuts the camera.
//! Writes: its three tables and the atlas; the sky-view table is what the
//! opaque stage's backdrop draw shows (unlit group 0's backdrop binding),
//! and the atlas what group 0 binds as the frame's environment.
//! Honours: `FrameEnvironment::Sky` (its only control: no setting).
//! While aerial perspective is in effect (`Sky::aerial_perspective` above 0
//! under a perspective camera), it also computes the view's aerial volume
//! (`aerial`) every frame, which the renderer lends the fog's integration.
//!
//! Timing groups: `sky transmittance`, `sky multiscattering`, `sky view`,
//! `aerial perspective`, `sky environment`.
//! History: the atlas's cycle (X-5); the tables keep none (X-4), nor does
//! the aerial volume, computed whole each frame it is in effect.
pub(crate) mod aerial;
pub(crate) mod environment;
mod layer;
pub(crate) mod map;
mod tables;

use crate::FrameInput;
use crate::content::lighting::{DirectionalLight, FrameEnvironment, Sky as SkyLook};
use crate::scene::sky_layers::{Key, Module};
use crate::shading::sky::SkyAtmosphereUniform;
use crate::view::compile::{Compiled, Compiler};
use crate::view::frame::FrameContext;
use aerial::{AerialPipeline, AerialVolume, SkyAerialUniform};
use environment::AtlasCycle;
use glam::Vec3;
use layer::Layer;
use std::ops::Range;
use tables::{Pipelines, Tables};

/// The stage's bindings and shared marches.
pub(crate) use crate::shading::sky_layer::SKY_COMMON;
/// The transmittance table's pass.
pub(crate) static TRANSMITTANCE: crate::shading::Module = crate::shading::Module {
    name: "sky_transmittance",
    source: sgl_post_fx::embed_wgsl!("sky/transmittance_lut.wgsl"),
    deps: &[&SKY_COMMON],
};
/// The multiple-scattering table's pass.
pub(crate) static MULTISCATTERING: crate::shading::Module = crate::shading::Module {
    name: "sky_multiscattering",
    source: sgl_post_fx::embed_wgsl!("sky/multiscattering_lut.wgsl"),
    deps: &[&SKY_COMMON],
};
/// The sky-view table's pass.
pub(crate) static SKY_VIEW: crate::shading::Module = crate::shading::Module {
    name: "sky_view",
    source: sgl_post_fx::embed_wgsl!("sky/sky_view_lut.wgsl"),
    deps: &[&SKY_COMMON],
};
/// The entry points the stage's pipelines are created with.
pub(crate) const TRANSMITTANCE_ENTRY: &str = "transmittance_lut_main";
pub(crate) const MULTISCATTERING_ENTRY: &str = "multiscattering_lut_main";
pub(crate) const SKY_VIEW_ENTRY: &str = "sky_view_lut_main";

/// The tables' sizes (twins of `shading/sky.wgsl`'s).
pub(crate) const TRANSMITTANCE_SIZE: [u32; 2] = [256, 128];
pub(crate) const MULTISCATTERING_SIZE: u32 = 32;
pub(crate) const SKY_VIEW_SIZE: [u32; 2] = [400, 200];
/// The transmittance and sky-view passes' workgroups' side.
const WORKGROUP: u32 = 16;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// `SkyLight` in `shading/sky/common.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SkyLightUniform {
    pub direction_to_light: [f32; 3],
    pub padding_direction: f32,
    /// Colour times illuminance, above the air.
    pub color: [f32; 3],
    /// WGSL rounds `SkyLight` up to its 16-byte alignment.
    pub padding_color: f32,
}

/// `SkyUniform` in `shading/sky/common.wgsl`: everything the tables are computed
/// from.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SkyUniform {
    pub atmosphere: SkyAtmosphereUniform,
    pub lights: [SkyLightUniform; 2],
    pub camera_radius: f32,
    /// WGSL rounds `SkyUniform` up to its 16-byte alignment.
    pub padding: [f32; 3],
}

impl SkyUniform {
    /// The tables' inputs for `sky`, `input`'s directional lights as given
    /// (an absent or off one black) and a camera at `eye`.
    fn of(sky: &SkyLook, input: &FrameInput, eye: Vec3) -> Self {
        let lights = input.directional_lights.map(|light| {
            light
                .filter(DirectionalLight::is_on)
                .map_or(SkyLightUniform::zeroed_up(), |light| SkyLightUniform {
                    direction_to_light: (-light.direction.normalize()).to_array(),
                    padding_direction: 0.,
                    color: light.color.map(|channel| channel * light.illuminance),
                    padding_color: 0.,
                })
        });
        Self {
            atmosphere: SkyAtmosphereUniform::of(sky),
            lights,
            camera_radius: crate::shading::sky::camera_radius(sky, eye),
            padding: [0.; 3],
        }
    }
}

impl SkyLightUniform {
    /// No light, shining from straight up.
    fn zeroed_up() -> Self {
        Self {
            direction_to_light: [0., 1., 0.],
            ..bytemuck::Zeroable::zeroed()
        }
    }
}

/// Which tables a frame's encode computed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Computed {
    pub transmittance: bool,
    pub multiscattering: bool,
    pub sky_view: bool,
}

/// What the tables hold, as the last finished frame left them, and what the
/// frame being rendered computes, until it is settled (X-4). The tables are
/// single copies, so a render that computes one overwrites it whether or
/// not its frame is finished: an unfinished render that computed a table
/// leaves its contents unknown, and the next frame computes it again.
#[derive(Default)]
struct Held {
    /// The medium the transmittance and multiple-scattering tables hold;
    /// none where unknown.
    medium: Option<SkyAtmosphereUniform>,
    /// The inputs the sky-view table holds; none where unknown.
    view: Option<SkyUniform>,
    /// The frame being rendered: its inputs and the tables it computed.
    rendered: Option<(SkyUniform, Computed)>,
}

impl Held {
    /// The tables a frame of `inputs` computes: those whose inputs differ
    /// from what they hold or whose contents are unknown; the sky view also
    /// whenever the tables it reads are computed.
    fn computes(&self, inputs: &SkyUniform) -> Computed {
        let medium = self.medium != Some(inputs.atmosphere);
        Computed {
            transmittance: medium,
            multiscattering: medium,
            sky_view: medium || self.view.as_ref() != Some(inputs),
        }
    }

    /// The frame being rendered computes `computed` from `inputs`.
    fn leave(&mut self, inputs: SkyUniform, computed: Computed) {
        self.rendered = Some((inputs, computed));
    }

    /// Settles the last render: a finished one's inputs become what the
    /// tables hold; an unfinished one leaves the tables it computed unknown.
    fn settle(&mut self, finished: bool) {
        let Some((inputs, computed)) = self.rendered.take() else {
            return;
        };
        if finished {
            self.medium = Some(inputs.atmosphere);
            self.view = Some(inputs);
            return;
        }
        if computed.transmittance || computed.multiscattering {
            self.medium = None;
        }
        if computed.sky_view {
            self.view = None;
        }
    }
}

/// What a frame computes: the inputs, the tables, the atlas's steps and,
/// while aerial perspective is in effect, the aerial volume's camera.
#[derive(Clone)]
struct Plan {
    inputs: SkyUniform,
    layer: Option<Key>,
    computed: Computed,
    steps: Range<usize>,
    aerial: Option<SkyAerialUniform>,
    project_axes: bool,
}

/// The stage of one view (or one probe capture).
#[derive(Default)]
pub(crate) struct Sky {
    pipelines: Compiled<Pipelines>,
    map: Compiled<map::Projection>,
    tables: Option<Tables>,
    layer: Option<Box<Layer>>,
    committed_layer: Option<Key>,
    /// An abandoned capture may have overwritten the single sharp level.
    retry_capture: bool,
    /// Procedural diffuse axes need projection before diffuse sky consumers read them.
    axes_stale: bool,
    /// What the tables hold.
    held: Held,
    /// The environment atlas's cycle.
    cycle: AtlasCycle,
    /// Sky requested but its pipelines or a changed sky-view table have
    /// yet to reach a finished frame. The atlas cycle owns filtering.
    waiting_for_sky: bool,
    /// The aerial volume's pipeline, compiled on its first frame.
    aerial_pipeline: Compiled<AerialPipeline>,
    /// The aerial volume, while aerial perspective is in effect.
    aerial: Option<AerialVolume>,
    /// What the frame being rendered computes, as `prepare` planned it.
    plan: Option<Plan>,
}

impl Sky {
    pub fn layer_bindings(&self) -> Option<&crate::view::sky_layer::LayerBindings> {
        self.layer.as_ref().map(|l| &l.bindings)
    }

    pub fn environment_pending(&self) -> bool {
        self.waiting_for_sky || (self.tables.is_some() && self.cycle.pending())
    }

    /// Readies the stage for a frame of `input` seen from `eye`, and plans
    /// it: with a sky, its pipelines and tables, made once, the tables whose
    /// inputs differ from what they hold, the atlas's steps, all of them on
    /// a new atlas or where the game cuts the camera
    /// (`FrameInput::camera_cut`) to a sky the atlas does not hold, and,
    /// where aerial perspective is in effect (`aerial`), the aerial volume,
    /// made on its first frame and dropped on a frame it is not; without a
    /// sky, the tables, atlas and volume are dropped. Nothing here follows
    /// the view's history: the tables and the atlas hold the world's sky,
    /// whatever the view's size or its history's restarts (X-5).
    pub fn prepare(
        &mut self,
        (device, compiler): (&wgpu::Device, &Compiler),
        input: &FrameInput,
        eye: Vec3,
        aerial: bool,
        layer: Option<(Key, &Module)>,
    ) {
        self.plan = None;
        let FrameEnvironment::Sky(sky) = &input.environment else {
            self.layer = None;
            self.committed_layer = None;
            self.retry_capture = false;
            self.axes_stale = false;
            self.waiting_for_sky = false;
            self.aerial = None;
            if self.tables.take().is_some() {
                self.held = Held::default();
                self.cycle.forget();
            }
            return;
        };
        // Opaque plans its backdrop even when Sky still needs jobs.
        Layer::select(&mut self.layer, device, layer);
        self.waiting_for_sky = true;
        let pipelines = self.pipelines.get(compiler, "sky", || Pipelines::new);
        let aerial_pipeline = match aerial {
            true => {
                let pipeline = self
                    .aerial_pipeline
                    .get(compiler, "aerial perspective", || AerialPipeline::new);
                if pipeline.is_none() {
                    return;
                }
                pipeline
            }
            false => None,
        };
        let Some(pipelines) = pipelines else {
            return;
        };
        if let (Some(active), Some((_, module))) = (&mut self.layer, layer)
            && !active.prepare_capture(compiler, &pipelines.environment.capture_layout, module)
        {
            return;
        }
        let layer = layer.map(|(key, _)| key);
        if self.tables.is_none() {
            self.tables = Some(Tables::new(device, pipelines));
            self.held = Held::default();
            self.cycle.forget();
            self.aerial = None;
            self.axes_stale = true;
        }
        let tables = self.tables.as_ref().unwrap();
        let aerial = aerial_pipeline.map(|pipeline| {
            if self.aerial.is_none() {
                let [transmittance, multiscattering] = &tables.table_views;
                self.aerial = Some(AerialVolume::new(
                    device,
                    pipeline,
                    (
                        &tables.uniform,
                        [transmittance, multiscattering],
                        &pipelines.sampler,
                    ),
                ));
            }
            let camera = input.camera;
            SkyAerialUniform::new(
                camera.view,
                camera.projection,
                sky.resolved().aerial_perspective,
            )
        });
        if aerial.is_none() {
            self.aerial = None;
        }
        let inputs = SkyUniform::of(sky, input, eye);
        let computed = self.held.computes(&inputs);
        self.waiting_for_sky =
            computed.sky_view || layer != self.committed_layer || self.retry_capture;
        self.held.leave(inputs, computed);
        let steps = self.cycle.plan(self.waiting_for_sky, input.camera_cut);
        self.plan = Some(Plan {
            inputs,
            layer,
            computed,
            steps,
            aerial,
            project_axes: input.diffuse_environment.intensity > 0.,
        });
    }

    /// The aerial volume, while aerial perspective is in effect, which the
    /// renderer lends the fog's integration.
    pub fn aerial_volume(&self) -> Option<&wgpu::TextureView> {
        self.aerial.as_ref().map(|aerial| &aerial.view)
    }

    /// The backdrop and the environment atlas group 0 binds for the sky:
    /// the sky-view table and the atlas, while the stage holds them.
    pub fn views(&self) -> Option<[&wgpu::TextureView; 2]> {
        self.tables
            .as_ref()
            .map(|tables| [&tables.sky_view_view, &tables.environment.view])
    }

    pub(crate) fn capture_sky(&self) -> Option<([wgpu::TextureView; 2], wgpu::Buffer)> {
        Some((
            self.views()?.map(Clone::clone),
            self.tables.as_ref()?.environment.axes.clone(),
        ))
    }

    /// The revision of the sharp sky captured for environment misses
    /// as this frame leaves it, or zero without a procedural sky.
    #[cfg(test)]
    pub fn environment_revision(&self) -> u64 {
        self.tables.as_ref().map_or(0, |_| self.cycle.revision())
    }

    /// The frame's tables and atlas steps as `prepare` planned them: in the
    /// frame's Sky item, first after prepare.
    pub fn encode(&mut self, ctx: &mut FrameContext<'_>) {
        self.encode_planned((ctx.queue, ctx.encoder), ctx.timing);
        let axes = match ctx.input.environment {
            FrameEnvironment::Map(_) => {
                if ctx.effective.dynamic_gi.is_none() {
                    return;
                }
                let Some(map) = self
                    .map
                    .get(ctx.compiler, "map diffuse axes", || map::Projection::new)
                else {
                    return;
                };
                map.encode(ctx);
                &map.axes
            }
            FrameEnvironment::Sky(_) => {
                if ctx.input.diffuse_environment.intensity <= 0. {
                    return;
                }
                let Some(tables) = &self.tables else { return };
                &tables.environment.axes
            }
            FrameEnvironment::None => return,
        };
        ctx.encoder.copy_buffer_to_buffer(
            axes,
            0,
            &ctx.bindings.frame,
            std::mem::offset_of!(crate::shading::uniforms::FrameUniform, diffuse_sky) as u64,
            96,
        );
    }

    /// Encodes what `prepare` planned: the tables whose inputs differ from
    /// what the last finished frame left them holding or an unfinished
    /// render left unknown, then the atlas's steps. Nothing without a sky.
    pub fn encode_planned(
        &mut self,
        (queue, encoder): (&wgpu::Queue, &mut wgpu::CommandEncoder),
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let (Some(pipelines), Some(tables), Some(plan)) =
            (self.pipelines.ready(), &self.tables, self.plan.clone())
        else {
            return;
        };
        let Plan {
            inputs,
            layer,
            computed,
            steps,
            aerial,
            project_axes,
        } = plan;
        if let (Some(layer), Some(key)) = (&mut self.layer, layer) {
            layer.upload(queue, key, inputs.lights[0].direction_to_light);
        }
        if computed != Computed::default() {
            crate::counters::write_buffer(queue, &tables.uniform, 0, bytemuck::bytes_of(&inputs));
        }
        let mut pass = |name, pipeline, group, [x, y]: [u32; 2]| {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(name),
                timestamp_writes: timing.and_then(|timing| timing.compute_pass(name)),
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        };
        let workgroups = |size: [u32; 2]| size.map(|side| side.div_ceil(WORKGROUP));
        if computed.transmittance {
            pass(
                "sky transmittance",
                &pipelines.transmittance,
                &tables.groups[0],
                workgroups(TRANSMITTANCE_SIZE),
            );
        }
        if computed.multiscattering {
            // One workgroup a texel, its depth the directions.
            pass(
                "sky multiscattering",
                &pipelines.multiscattering,
                &tables.groups[1],
                [MULTISCATTERING_SIZE; 2],
            );
        }
        if computed.sky_view {
            pass(
                "sky view",
                &pipelines.sky_view,
                &tables.groups[2],
                workgroups(SKY_VIEW_SIZE),
            );
        }
        if let (Some(uniform), Some(volume), Some(pipeline)) =
            (aerial, &self.aerial, self.aerial_pipeline.ready())
        {
            volume.encode(pipeline, (queue, encoder), &uniform, timing);
        }
        let axes_changed = computed.sky_view || layer != self.committed_layer || self.retry_capture;
        if axes_changed {
            self.axes_stale = true;
        }
        if project_axes && self.axes_stale {
            tables
                .environment
                .project(encoder, &pipelines.environment, self.layer.as_deref());
        }
        tables.environment.encode(
            &pipelines.environment,
            encoder,
            steps,
            self.layer.as_deref(),
            timing,
        );
    }

    /// Settles the last render (`Held::settle`, `AtlasCycle::settle`): a
    /// finished frame's inputs become what the tables hold and its cycle the
    /// atlas's; an unfinished one's computed tables are unknown and its
    /// atlas step runs again.
    pub fn settle(&mut self, finished: bool) {
        self.held.settle(finished);
        self.cycle.settle(finished);
        if let Some(plan) = &self.plan {
            if finished {
                self.committed_layer = plan.layer;
                self.retry_capture = false;
                self.waiting_for_sky = false;
                if plan.project_axes {
                    self.axes_stale = false;
                }
            } else if plan.steps.contains(&0) || plan.layer != self.committed_layer {
                self.retry_capture = true;
                self.axes_stale = true;
            }
        }
    }

    /// The tables the last frame computed.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn computed(&self) -> Computed {
        self.plan
            .as_ref()
            .map_or_else(Computed::default, |plan| plan.computed)
    }

    /// The environment atlas's steps the last frame ran.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn atlas_steps(&self) -> Range<usize> {
        self.plan.as_ref().map_or(0..0, |plan| plan.steps.clone())
    }

    /// The aerial volume's texture, while the stage holds it.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn aerial_texture(&self) -> Option<&wgpu::Texture> {
        self.aerial.as_ref().map(AerialVolume::texture)
    }

    /// The environment atlas, while the stage holds it.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn atlas(&self) -> Option<&wgpu::Texture> {
        self.tables
            .as_ref()
            .map(|tables| tables.environment.texture())
    }

    /// The transmittance, multiple-scattering and sky-view tables, while the
    /// stage holds them.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn tables(&self) -> Option<[&wgpu::Texture; 3]> {
        self.tables.as_ref().map(|tables| {
            [
                &tables.transmittance,
                &tables.multiscattering,
                &tables.sky_view,
            ]
        })
    }
}

/// The layouts this stage mirrors.
#[cfg(test)]
pub(crate) fn mirrors() -> Vec<crate::shading::layout_tests::Mirror> {
    use crate::shading::layout_tests::mirror;
    vec![
        mirror!(
            "sky_view",
            "SkyLight",
            SkyLightUniform,
            [direction_to_light, color]
        ),
        mirror!(
            "sky_view",
            "SkyUniform",
            SkyUniform,
            [atmosphere, lights, camera_radius]
        ),
    ]
}

/// The constants this stage shares with its shaders.
#[cfg(test)]
pub(crate) fn constants() -> Vec<crate::shading::layout_tests::Constant> {
    use crate::shading::layout_tests::Constant;
    let u = |program, name, value| Constant::new(program, name, naga::Literal::U32(value));
    vec![
        u(
            "sky_transmittance",
            "SKY_TRANSMITTANCE_WIDTH",
            TRANSMITTANCE_SIZE[0],
        ),
        u(
            "sky_transmittance",
            "SKY_TRANSMITTANCE_HEIGHT",
            TRANSMITTANCE_SIZE[1],
        ),
        u(
            "sky_multiscattering",
            "SKY_MULTISCATTERING_SIZE",
            MULTISCATTERING_SIZE,
        ),
        u("sky_view", "SKY_VIEW_WIDTH", SKY_VIEW_SIZE[0]),
        u("sky_view", "SKY_VIEW_HEIGHT", SKY_VIEW_SIZE[1]),
    ]
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
