//! The frame's camera used by reflections, with TAA's jitter when it runs,
//! and what their temporal accumulation takes of it and the last finished
//! frame's.
use super::history::HistoryFrame;
use glam::{DMat4, DVec3, Mat4};

/// Hybrid ray range and sky reprojection distance in metres (Wicked
/// Engine 4323a33, Postprocess_RTReflection, wiRenderer.h).
pub(crate) const RANGE: f32 = 1000.;

/// The cameras of the reflections' shared temporal reprojection
/// (`temporal_reprojection.wgsl`, `TemporalView`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Reprojection {
    /// Takes this frame's clip position (a pixel's centre and a device
    /// depth) to the previous frame's.
    pub clip: [[f32; 4]; 4],
    /// The near plane of this frame's reversed-Z infinite projection, which
    /// wrote its depth, and of the previous frame's, which wrote the depth
    /// history.
    pub near: f32,
    pub previous_near: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct Camera {
    pub inverse_view_proj: [[f32; 4]; 4],
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub camera_position: [f32; 4],
    /// The projection without its near plane's clip, where `proj` is
    /// clipped at an oblique plane (a planar reflector's reflected view,
    /// `reflected_camera::oblique`): what gives the frustum's shape and a
    /// view depth its device depth independently of x and y, which `proj`
    /// then does not.
    pub unclipped: Option<[[f32; 4]; 4]>,
}
impl Camera {
    /// `projection` carries the frame's jitter, as the depth buffer does.
    pub fn new(view: glam::Mat4, projection: glam::Mat4) -> Self {
        let matrix = projection * view;
        Self {
            inverse_view_proj: matrix.inverse().to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            proj: projection.to_cols_array_2d(),
            camera_position: view.inverse().w_axis.to_array(),
            unclipped: None,
        }
    }

    /// As `new`, of a view whose `projection` is `unclipped` clipped at an
    /// oblique plane.
    pub fn clipped(view: glam::Mat4, projection: glam::Mat4, unclipped: glam::Mat4) -> Self {
        Self {
            unclipped: Some(unclipped.to_cols_array_2d()),
            ..Self::new(view, projection)
        }
    }

    /// This camera's reprojection onto the last finished frame's, which
    /// `frame` holds, where the stage's history `continues` from it; else
    /// onto itself.
    ///
    /// Neither camera keeps its jitter (D-115). A stage's history is one
    /// pixel grid: a pixel accumulates what each frame's jittered sample
    /// found for it, and the G-buffer's motion addresses that grid without
    /// jitter (M-20). So the pixel's centre is unprojected as the unjittered
    /// camera would have seen it, through this frame's projection less its
    /// jitter (the device depth is the depth buffer's either way: jitter
    /// moves clip x and y alone), and projected through the previous camera
    /// without its own, as Crystal's reprojection does (R-8). A camera at
    /// rest then takes every pixel to itself, whatever the two frames'
    /// jitters. Composed in double precision and rounded once.
    pub fn reprojection(&self, frame: &HistoryFrame, continues: bool) -> Reprojection {
        let near = self.proj[3][2];
        let Some(previous) = frame.previous_camera.filter(|_| continues) else {
            return Reprojection {
                clip: Mat4::IDENTITY.to_cols_array_2d(),
                near,
                previous_near: near,
            };
        };
        let [x, y] = frame.camera.jitter.map(f64::from);
        let stable = DMat4::from_translation(DVec3::new(-x, -y, 0.))
            * Mat4::from_cols_array_2d(&self.proj).as_dmat4()
            * Mat4::from_cols_array_2d(&self.view).as_dmat4();
        let previous_stable = previous.projection.as_dmat4() * previous.view.as_dmat4();
        Reprojection {
            clip: (previous_stable * stable.inverse())
                .as_mat4()
                .to_cols_array_2d(),
            near,
            previous_near: previous.projection.w_axis.z,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::history::{CameraFrame, CameraHistory};
    use glam::{Vec2, Vec3, Vec4};
    use wasm_bindgen_test::wasm_bindgen_test;

    /// Half a pixel of a 64-pixel target in NDC: the most a frame's jitter
    /// moves its raster.
    const HALF_PIXEL: f32 = 1. / 64.;

    /// The frame `camera` renders after `previous` was finished: the
    /// reflection camera prepare gives it, which rasterizes with its
    /// jitter, and its view of the camera history.
    fn frame_after(previous: CameraFrame, camera: CameraFrame) -> (Camera, HistoryFrame) {
        let mut history = CameraHistory::default();
        let first = history.begin(previous, false, DVec3::ZERO, 0., 0);
        history.finish(first);
        let frame = history.begin(camera, false, DVec3::ZERO, 0., 0);
        (
            Camera::new(camera.view, camera.jittered_projection()),
            frame,
        )
    }

    /// Where `reprojection` puts this frame's clip position `(ndc, depth)`
    /// on the previous frame's screen, in NDC.
    fn previous_ndc(reprojection: &Reprojection, ndc: Vec2, depth: f32) -> Vec2 {
        let clip =
            Mat4::from_cols_array_2d(&reprojection.clip) * Vec4::new(ndc.x, ndc.y, depth, 1.);
        assert!(clip.w > 0., "{ndc} at depth {depth} went behind the camera");
        Vec2::new(clip.x, clip.y) / clip.w
    }

    // Plausible defect: the reprojection goes through each frame's camera
    // as it rasterized, so a camera at rest moves every pixel by the change
    // of jitter between the two frames (here up to a whole pixel, 0.031 in
    // NDC), while the motion vector, which is unjittered (M-20), moves it by
    // nothing: the two history candidates of one pixel then lie apart, and
    // the history is resampled between pixels every frame. Oracle: a camera
    // at rest sees every point where it saw it, at any depth; a hundredth of
    // an 8K pixel (2.6e-4 in NDC) bounds the rounding.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_camera_at_rest_takes_every_pixel_to_itself_whatever_the_jitters() {
        let eye = Vec3::new(3., 1.7, -8.);
        let camera = |jitter| CameraFrame {
            view: glam::camera::rh::view::look_at_mat4(
                eye,
                eye + Vec3::new(0.4, -0.3, -1.),
                Vec3::Y,
            ),
            projection: crate::perspective(1.1, 1.6, 0.1),
            jitter,
        };
        let jitters = [
            [0.; 2],
            [HALF_PIXEL, -HALF_PIXEL / 2.],
            [-HALF_PIXEL, HALF_PIXEL / 3.],
        ];
        for previous in jitters {
            for current in jitters {
                let (reflection, frame) = frame_after(camera(previous), camera(current));
                let reprojection = reflection.reprojection(&frame, true);
                // From the near plane to 1 km away (device depth near / distance).
                for depth in [1., 0.5, 0.01, 1e-4] {
                    for x in [-0.95, -0.3, 0., 0.6, 0.95] {
                        for y in [-0.95, 0.2, 0.95] {
                            let ndc = Vec2::new(x, y);
                            let moved = previous_ndc(&reprojection, ndc, depth) - ndc;
                            assert!(
                                moved.abs().max_element() < 2.6e-6,
                                "jitter {previous:?} then {current:?} moved {ndc} at depth {depth} by {moved}"
                            );
                        }
                    }
                }
            }
        }
    }

    // Plausible defects: either frame's jitter left in the reprojection of
    // a moving camera, the cameras composed in the wrong order, the depth
    // history's near plane taken from this frame. Oracle: the world. A
    // point's position on each frame's screen is its projection through that
    // frame's unjittered camera, which is where the G-buffer's motion and
    // each stage's history hold it; the reprojection must take one to the
    // other. A tenth of an 8K pixel bounds the single-precision projections
    // the oracle makes; the jitters are 60 times that.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_point_goes_where_the_previous_unjittered_camera_saw_it() {
        let look = |eye: Vec3, toward: Vec3| {
            glam::camera::rh::view::look_at_mat4(eye, eye + toward, Vec3::Y)
        };
        let previous = CameraFrame {
            view: look(Vec3::new(0., 1.5, 4.), Vec3::new(0.1, -0.2, -1.)),
            projection: crate::perspective(1.2, 1.5, 0.3),
            jitter: [HALF_PIXEL, -HALF_PIXEL / 2.],
        };
        let camera = CameraFrame {
            view: look(Vec3::new(0.6, 1.4, 3.2), Vec3::new(-0.15, -0.25, -1.)),
            projection: crate::perspective(1.2, 1.5, 0.1),
            jitter: [-HALF_PIXEL / 2., HALF_PIXEL],
        };
        let (reflection, frame) = frame_after(previous, camera);
        let reprojection = reflection.reprojection(&frame, true);
        assert_eq!((reprojection.near, reprojection.previous_near), (0.1, 0.3));
        for point in [
            Vec3::new(0., 0., 0.),
            Vec3::new(-1.5, 0.5, 1.),
            Vec3::new(2., 3., -6.),
            Vec3::new(-30., 10., -80.),
            Vec3::new(0.7, 1.2, 2.5),
        ] {
            let now = (camera.projection * camera.view).project_point3(point);
            let then = (previous.projection * previous.view).project_point3(point);
            let got = previous_ndc(&reprojection, Vec2::new(now.x, now.y), now.z);
            assert!(
                (got - Vec2::new(then.x, then.y)).abs().max_element() < 2.6e-5,
                "{point} at {now} reprojects to {got}, seen at {then}"
            );
        }
    }

    // Plausible defect: a view clipped at a planar reflector's plane
    // unprojects its depth through the camera's own projection, whose z row
    // is not the one that wrote the depth buffer. Oracle: the world, as
    // above, with the point's device depth taken from the clipped raster
    // projection.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_clipped_view_reprojects_the_depth_its_clipped_projection_wrote() {
        let look = |eye: Vec3| {
            glam::camera::rh::view::look_at_mat4(eye, eye + Vec3::new(0., -0.5, -1.), Vec3::Y)
        };
        let projection = crate::perspective(1.2, 1., 0.1);
        let previous = CameraFrame {
            view: look(Vec3::new(0., 3., 6.)),
            projection,
            jitter: [HALF_PIXEL, HALF_PIXEL],
        };
        let camera = CameraFrame {
            view: look(Vec3::new(0.5, 3., 5.5)),
            projection,
            jitter: [-HALF_PIXEL, -HALF_PIXEL / 2.],
        };
        let mut history = CameraHistory::default();
        let first = history.begin(previous, false, DVec3::ZERO, 0., 0);
        history.finish(first);
        let frame = history.begin(camera, false, DVec3::ZERO, 0., 0);
        // Everything above the ground is kept.
        let raster = camera.jittered_projection();
        let clipped = crate::view::reflected_camera::oblique(raster, camera.view, Vec4::Y)
            .expect("the frustum reaches above the ground");
        let reflection = Camera::clipped(camera.view, clipped, raster);
        let reprojection = reflection.reprojection(&frame, true);
        for point in [
            Vec3::new(0., 0.5, 0.),
            Vec3::new(-2., 2., -3.),
            Vec3::new(3., 0.1, -10.),
        ] {
            let now = (camera.projection * camera.view).project_point3(point);
            let depth = (clipped * camera.view).project_point3(point).z;
            let then = (previous.projection * previous.view).project_point3(point);
            let got = previous_ndc(&reprojection, Vec2::new(now.x, now.y), depth);
            assert!(
                (got - Vec2::new(then.x, then.y)).abs().max_element() < 2.6e-5,
                "{point} at {now}, depth {depth}, reprojects to {got}, seen at {then}"
            );
        }
    }
}
