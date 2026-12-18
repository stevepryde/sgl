//! Offline camera sampling. As in three.js r187 (7e89746, MIT),
//! examples/jsm/postprocessing/SSAARenderPass.js, move the viewport by
//! subpixel offsets. Extend the finite table to a scrambled Sobol sequence
//! and stratify time and the lens independently of the raster.
use crate::settings::{Antialiasing, DepthOfField, MotionBlur, SceneResolution, Settings};
use crate::{Camera, FrameInput};
use glam::{Mat4, Vec2, Vec3};
use std::num::NonZeroU16;
use std::time::Duration;

/// Circular thin lens for a right-handed perspective camera. Distances in metres.
#[derive(Clone, Copy, Debug)]
pub struct Aperture {
    /// Radius of the entrance pupil in the camera's XY plane.
    pub radius: f32,
    /// Positive axial distance from the camera to the plane of sharp focus.
    pub focus_distance: f32,
}

/// One game-clock output frame. A still can also integrate a lens.
#[derive(Clone, Copy, Debug)]
pub struct CaptureRequest {
    pub frame: u64,
    pub samples: NonZeroU16,
    /// Time at shutter open, or the fixed instant for a still.
    pub seconds: f64,
    /// Uniform exposure starting at `seconds`. None holds time fixed.
    pub shutter: Option<Duration>,
    pub aperture: Option<Aperture>,
}

impl CaptureRequest {
    pub fn still(frame: u64, seconds: f64, samples: NonZeroU16) -> Self {
        Self {
            frame,
            seconds,
            samples,
            shutter: None,
            aperture: None,
        }
    }

    pub(crate) fn settings(aperture: Option<Aperture>, settings: Settings) -> Settings {
        Settings {
            antialiasing: Antialiasing::Off,
            scene_resolution: SceneResolution::Full,
            occlusion_culling: false,
            motion_blur: MotionBlur::Off,
            depth_of_field: if aperture.is_some() {
                DepthOfField::Off
            } else {
                settings.depth_of_field
            },
            ..settings
        }
    }

    pub(crate) fn sample(self, index: u32) -> CaptureSample {
        let count = f64::from(self.samples.get());
        let fraction = (f64::from(index) + 0.5) / count;
        let seconds = self.seconds + self.shutter.unwrap_or_default().as_secs_f64() * fraction;
        CaptureSample {
            index,
            seconds,
            count: self.samples,
        }
    }

    pub(crate) fn prepare(
        self,
        sample: CaptureSample,
        mut input: FrameInput,
        size: [u32; 2],
    ) -> (FrameInput, Phase) {
        let index = sample.index;
        let count = sample.count();
        let scramble = mix(self.frame as u32 ^ mix((self.frame >> 32) as u32));
        // Digital shifts preserve Sobol strata. Center the strata for dyadic
        // budgets, including the pinhole pixel centre for one sample.
        let sites = count.next_power_of_two();
        let point = super::sequence::sobol2(index);
        let axis = |bits: u32| {
            (((bits >> 8) as f32 * (sites as f32 / 16777216.)).floor() + 0.5) / sites as f32 - 0.5
        };
        let pixel = Vec2::new(axis(point[0] ^ scramble), axis(point[1] ^ mix(scramble)));
        let mut shift = pixel * 2. / Vec2::new(size[0] as f32, size[1] as f32);
        if let Some(lens) = self.aperture {
            assert!(
                lens.radius.is_finite()
                    && lens.radius >= 0.
                    && lens.focus_distance.is_finite()
                    && lens.focus_distance > 0.
            );
            let camera = &mut input.camera;
            assert!(
                crate::frame_input::is_perspective(camera.projection),
                "aperture requires perspective"
            );
            // Uniform area on the pupil. Halton bases 3 and 5 keep both
            // coordinates independent of the binary raster strata. Rotate
            // the unit square by frame before mapping it to the disk.
            let radius = halton(index + 1, 3, mix(!scramble)).sqrt() * lens.radius;
            let angle = std::f32::consts::TAU * halton(index + 1, 5, mix(scramble.rotate_left(16)));
            let offset = Vec2::from_angle(angle) * radius;
            shift += shift_eye(camera, offset, lens.focus_distance);
        }
        input.camera.projection =
            Mat4::from_translation(shift.extend(0.)) * input.camera.projection;
        input.elapsed_seconds = sample.seconds;
        input.camera_cut = true;
        (
            input,
            Phase {
                index,
                last: sample.is_last(),
                seed: scramble.wrapping_add(index),
            },
        )
    }
}

/// Translating the eye by d subtracts d from every point's camera-space
/// position. At focus, add P*d/focus back in NDC so all those rays agree.
fn shift_eye(camera: &mut Camera, offset: Vec2, focus: f32) -> Vec2 {
    let offset: Vec3 = offset.extend(0.);
    camera.eye += camera.view.inverse().transform_vector3(offset);
    camera.view = Mat4::from_translation(-offset) * camera.view;
    (camera.projection * offset.extend(0.))
        .truncate()
        .truncate()
        / focus
}

fn halton(mut index: u32, base: u32, rotation: u32) -> f32 {
    let mut value = f64::from(rotation) / 4294967296.;
    let mut place = 1.;
    while index > 0 {
        place /= f64::from(base);
        value += f64::from(index % base) * place;
        index /= base;
    }
    value.fract() as f32
}

// MurmurHash3's 32-bit finalizer (Austin Appleby, public domain).
fn mix(mut v: u32) -> u32 {
    v = (v ^ (v >> 16)).wrapping_mul(0x85ebca6b);
    v = (v ^ (v >> 13)).wrapping_mul(0xc2b2ae35);
    v ^ (v >> 16)
}

/// One evaluation within an output frame. Advance per-frame simulation only
/// on [Self::is_first], or evaluate directly at [Self::seconds]. SGL commits
/// persistent water, particle and dynamic GI state once on [Self::is_last].
#[derive(Clone, Copy, Debug)]
pub struct CaptureSample {
    /// Zero-based sample index.
    pub index: u32,
    /// Game time at the sample, in seconds.
    pub seconds: f64,
    count: NonZeroU16,
}

impl CaptureSample {
    /// Total evaluations requested for this frame.
    pub fn count(&self) -> u32 {
        u32::from(self.count.get())
    }

    /// True for the first evaluation, including a single-sample frame.
    pub fn is_first(&self) -> bool {
        self.index == 0
    }

    /// True for the evaluation whose submission finishes the frame.
    pub fn is_last(&self) -> bool {
        self.index == self.count() - 1
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Phase {
    pub index: u32,
    pub last: bool,
    pub seed: u32,
}
