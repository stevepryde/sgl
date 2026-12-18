//! What the probes' light follows, which a converged volume pauses while it
//! holds still (#163's convergence gate).
use crate::view::frame::FrameContext;

/// What the probes' light follows: the scene's content edits, its deforming
/// instances' while the hardware path traces them (the portable path's rays
/// see no deforming instance), the frame's lights and environment as the
/// frame's data carries them (but for what the camera and the clock
/// change), the environment it binds, the rays a probe may trace, and
/// whether the probe hits' light list takes the scene's lights, as prepare
/// builds it. While they hold still, a converged volume pauses.
#[derive(Clone, Copy)]
pub(super) struct Inputs {
    edits: u64,
    sources: super::emitters::Emitters,
    pub local_revision: u64,
    deformation_edits: Option<(u64, u64)>,
    frame: crate::shading::uniforms::FrameUniform,
    /// The frame's environment and its sharp capture revision.
    environment: (crate::FrameEnvironment, u64),
    max_rays: u32,
    local_lights: bool,
    /// Remaining frames of faster updates, committed with the probes.
    pub edit_frames: u32,
    /// Remaining frames of a change to potential occluders.
    pub geometry_frames: u32,
}

/// Which of what the probes' light follows changed since the last frame
/// that ran them (`diagnostics::DynamicGiReport::changes`): any keeps the
/// volume from pausing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DynamicGiChanges {
    /// The volume restarted, or its last frame recorded nothing.
    pub restarted: bool,
    /// An edit to content the rays see or that lights them: an instance's
    /// pose, a light, a material, a model and the like, and while the
    /// hardware path traces them, a deforming instance's deformation.
    pub scene_edits: bool,
    /// The frame's lights, environment, fog or other data the hits take,
    /// but for the camera's cascades and the clock, whose animation phase
    /// counts while an opaque or masked material's surface moves
    /// (`SurfaceMaterial::normal_layers`).
    pub frame: bool,
    pub environment: bool,
    /// The most rays a probe traces (`Settings::dynamic_gi`).
    pub quality: bool,
    /// Whether the probe hits take the scene's lights (a diagnostics layer).
    pub local_lights: bool,
}

impl DynamicGiChanges {
    pub fn any(&self) -> bool {
        self.restarted
            || self.scene_edits
            || self.frame
            || self.environment
            || self.quality
            || self.local_lights
    }
}

impl Inputs {
    pub fn of(ctx: &FrameContext<'_>, max_rays: u32, sources: super::emitters::Emitters) -> Self {
        let mut frame = ctx.values.frame;
        // Probe hits ignore camera cascades and the clock except for
        // animated ray records, including blends with a ray alpha cutoff.
        frame.shadow_cascades = bytemuck::Zeroable::zeroed();
        // Grid changes are local radiance edits in the scene journal.
        // A render-origin shift translates the grid without changing its light.
        frame.grid_origin = [0.; 3];
        frame.grid_cell_size = [0.; 3];
        frame.grid_step = 0.;
        frame.elapsed_seconds = 0.;
        frame.previous_elapsed_seconds = 0.;
        frame.frame_count = 0;
        if !ctx.scene.materials.counts.holds_moving_records() {
            frame.animation_phase = 0.;
        }
        frame.previous_animation_phase = frame.animation_phase;
        // The procedural sky's backdrop values, which only the backdrop draw
        // reads and which change with the camera's height; the lights'
        // colour through the air, which also does, is the hits' light.
        frame.sky_camera_radius = 0.;
        frame.sky_discs = [[0.; 4]; 2];
        // The cascades' fades, which follow a volume that follows the
        // camera between its scrolls and move only where two cascades that
        // have settled hand over; a scroll moves a cascade's origin, which
        // counts.
        for cascade in &mut frame.dynamic_gi_cascades {
            cascade.fade = [0.; 3];
        }
        // Layer changes reach misses only on a new sharp atlas capture.
        let mut environment = ctx.input.environment;
        if let crate::FrameEnvironment::Sky(sky) = &mut environment {
            sky.layer = None;
        }
        Self {
            edits: ctx.scene.edits,
            sources,
            local_revision: ctx.scene.gi_edits.revision(),
            deformation_edits: ctx.hardware_rays.map(|_| {
                (
                    ctx.scene.deformation_edits,
                    ctx.scene.deformed_ray_revision(),
                )
            }),
            frame,
            environment: (environment, ctx.environment_revision),
            max_rays,
            local_lights: ctx.effective.local_lights,
            edit_frames: 0,
            geometry_frames: 0,
        }
    }

    pub fn global_change(&self, committed: Option<&Self>, changes: DynamicGiChanges) -> bool {
        let global = committed.is_none_or(|old| {
            self.edits != old.edits || self.deformation_edits != old.deformation_edits
        });
        DynamicGiChanges {
            scene_edits: global,
            ..changes
        }
        .any()
    }

    /// Compare against the last submitted frame and advance the edit
    /// window. Fresh volumes already seed directly from the current scene.
    pub fn advance(&mut self, committed: Option<&Self>) -> DynamicGiChanges {
        let Some(committed) = committed else {
            return DynamicGiChanges {
                restarted: true,
                ..DynamicGiChanges::default()
            };
        };
        let geometry =
            self.edits != committed.edits || self.deformation_edits != committed.deformation_edits;
        self.geometry_frames = if geometry {
            super::buffers::FIXED_CYCLE
        } else {
            committed.geometry_frames.saturating_sub(1)
        };
        let changes = DynamicGiChanges {
            restarted: false,
            scene_edits: geometry || self.local_revision != committed.local_revision,
            frame: bytemuck::bytes_of(&self.frame) != bytemuck::bytes_of(&committed.frame),
            environment: self.environment != committed.environment,
            quality: self.max_rays != committed.max_rays,
            local_lights: self.local_lights != committed.local_lights,
        };
        // A scroll wakes convergence but retains the lighting of shared cells.
        let edited_frame = changes.frame && {
            let mut previous = committed.frame;
            previous.dynamic_gi_cascades = self.frame.dynamic_gi_cascades;
            previous.dynamic_gi_cascade_count = self.frame.dynamic_gi_cascade_count;
            bytemuck::bytes_of(&self.frame) != bytemuck::bytes_of(&previous)
        };
        // A registered source can illuminate a wall beyond the probe depth range.
        let lighting_edit = self.sources != committed.sources
            || changes.environment
            || changes.local_lights
            || edited_frame;
        self.edit_frames = if geometry || lighting_edit {
            super::buffers::FIXED_CYCLE
        } else {
            committed.edit_frames.saturating_sub(1)
        };
        changes
    }
}
