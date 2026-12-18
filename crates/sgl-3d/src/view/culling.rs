//! Conservative clipping of retained triangle ranges, without changing primitive order.
use crate::scene::mesh_ranges::MeshRanges;
use crate::scene::static_edits::grown;
use glam::{DMat4, DVec4, Mat4, Vec3, Vec4};
use std::ops::Range;

/// Conservative test of world-space AABB `bounds` against the 5 cascade
/// frustum planes (no near plane), matching `culling.wgsl::cull_reaches`.
#[inline]
pub(crate) fn world_reaches(bounds: [Vec3; 2], planes: &[Vec4; 5], errors: &[Vec4; 5]) -> bool {
    let [lo, hi] = bounds;
    if !lo.is_finite() || !hi.is_finite() {
        return true;
    }
    let center = (lo + hi) * 0.5;
    let extent = (hi - lo) * 0.5;
    let largest = lo.abs().max(hi.abs());
    for i in 0..5 {
        let p = planes[i];
        let e = errors[i];
        let tolerance = e.x * largest.x + e.y * largest.y + e.z * largest.z + e.w;
        let max_dist = p.x * center.x
            + p.y * center.y
            + p.z * center.z
            + p.w
            + p.x.abs() * extent.x
            + p.y.abs() * extent.y
            + p.z.abs() * extent.z;
        if max_dist < -tolerance {
            return false;
        }
    }
    true
}

/// Conservative test of model-space AABB `bounds` at `pose` against the 5
/// cascade frustum planes (no near plane), matching `culling.wgsl::cull_reaches`.
#[inline]
pub(crate) fn posed_reaches(
    bounds: [Vec3; 2],
    pose: Mat4,
    planes: &[Vec4; 5],
    errors: &[Vec4; 5],
) -> bool {
    let [lo, hi] = bounds;
    if !lo.is_finite() || !hi.is_finite() || !pose.is_finite() {
        return true;
    }
    let center = ((lo + hi) * 0.5).extend(1.0);
    let extent = ((hi - lo) * 0.5).extend(0.0);
    let largest = lo.abs().max(hi.abs()).extend(1.0);
    let abs_pose = Mat4::from_cols(
        pose.x_axis.abs(),
        pose.y_axis.abs(),
        pose.z_axis.abs(),
        pose.w_axis.abs(),
    );
    let in_model = |plane: Vec4, m: Mat4| {
        Vec4::new(
            plane.dot(m.x_axis),
            plane.dot(m.y_axis),
            plane.dot(m.z_axis),
            plane.dot(m.w_axis),
        )
    };
    for i in 0..5 {
        let local = in_model(planes[i], pose);
        let tolerance = in_model(errors[i], abs_pose).dot(largest);
        if local.dot(center) + local.abs().dot(extent) < -tolerance {
            return false;
        }
    }
    true
}

/// The scale that widens a projection's image, of `render` pixels, by a
/// render pixel on each side, more than antialiasing's jitter moves it:
/// what the frame's CPU tests of what a view shows (a screen, a planar
/// reflector's surface) take the view's frustum with, so a surface the
/// jitter brings into view is counted.
pub(crate) fn widening(render: [u32; 2]) -> glam::Vec2 {
    let size = glam::Vec2::new(render[0] as f32, render[1] as f32);
    size / (size + 2.)
}

pub(crate) struct Frustum {
    planes: [DVec4; 6],
    error: [DVec4; 6],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Relation {
    Outside,
    Crossing,
    Inside,
}

impl Frustum {
    pub fn new(view: Mat4, projection: Mat4, pose: Mat4, jitter: [f32; 2]) -> Self {
        let view = view.as_dmat4();
        let pose = pose.as_dmat4();
        let projection = projection.as_dmat4();
        let mut shift = DMat4::IDENTITY;
        shift.w_axis.x = 2. * f64::from(jitter[0]);
        shift.w_axis.y = 2. * f64::from(jitter[1]);
        let rows = (shift * projection * view * pose).transpose();
        // Bound cancellation in the shader's separate model/view/projection
        // operations. Double precision on the CPU alone would not cover that
        // f32 error, particularly in large worlds or at the far clip plane.
        let magnitude =
            (absolute(shift) * absolute(projection) * absolute(view) * absolute(pose)).transpose();
        let planes = |m: DMat4| {
            [
                m.w_axis + m.x_axis,
                m.w_axis - m.x_axis,
                m.w_axis + m.y_axis,
                m.w_axis - m.y_axis,
                m.z_axis,
                m.w_axis - m.z_axis,
            ]
        };
        let mut error = planes(magnitude);
        error[1] = error[0];
        error[3] = error[2];
        error[5] = magnitude.w_axis + magnitude.z_axis;
        Self {
            planes: planes(rows),
            error: error.map(|row| row * (32. * f64::from(f32::EPSILON))),
        }
    }

    /// The clip volume of `projection` (jittered by `jitter`) times `view`
    /// for the GPU draw lists' cull (`shading::culling::CullView`): its
    /// planes in world space and their tolerance rows, built here in double
    /// precision without a pose. The cull applies each candidate's pose in
    /// `f32` and scales the rows by its absolute values, as `new` composes
    /// them with a pose; the rows allow twice what raster's own rounding
    /// needs, which covers the cull's rounding of the pose's product, so its
    /// test stays conservative.
    pub fn planes(
        view: Mat4,
        projection: Mat4,
        jitter: [f32; 2],
    ) -> ([[f32; 4]; 6], [[f32; 4]; 6]) {
        let frustum = Self::new(view, projection, Mat4::IDENTITY, jitter);
        (
            frustum.planes.map(|plane| plane.as_vec4().to_array()),
            frustum.error.map(|row| (row * 2.).as_vec4().to_array()),
        )
    }

    /// Whether any part of `bounds` may lie inside it.
    pub fn reaches(&self, bounds: [Vec3; 2]) -> bool {
        self.classify(bounds) != Relation::Outside
    }

    /// Reversed Z puts the near clip last. Optical paths start at the eye.
    pub fn reaches_from_eye(mut self, view: Mat4, bounds: [Vec3; 2]) -> bool {
        self.planes[5] = -view.row(2).as_dvec4();
        self.error[5] = self.planes[5].abs() * (32. * f64::from(f32::EPSILON));
        self.reaches(bounds)
    }

    fn classify(&self, bounds: [Vec3; 2]) -> Relation {
        // Empty or nonfinite input must not produce a false visibility rejection.
        if !bounds[0].is_finite() || !bounds[1].is_finite() {
            return Relation::Crossing;
        }
        let lo = bounds[0].as_dvec3();
        let hi = bounds[1].as_dvec3();
        let center = ((lo + hi) * 0.5).extend(1.);
        let extent = ((hi - lo) * 0.5).extend(0.);
        let largest = lo.abs().max(hi.abs()).extend(1.);
        let mut inside = true;
        for (plane, error) in self.planes.iter().zip(&self.error) {
            let distance = plane.dot(center);
            let radius = plane.abs().dot(extent);
            let tolerance = error.dot(largest);
            if distance + radius < -tolerance {
                return Relation::Outside;
            }
            inside &= distance - radius > tolerance;
        }
        if inside {
            Relation::Inside
        } else {
            Relation::Crossing
        }
    }
}

/// Whether any part of `bounds` may lie inside the clip volume of
/// `transform`: false only when all eight corners are outside one clip plane.
/// Local-light shadow faces' test for their casters and the static edits
/// that reach them; deliberately not `Frustum`'s, whose conservative
/// tolerance would draw another set.
pub(crate) fn clip_intersects(bounds: [Vec3; 2], transform: Mat4) -> bool {
    let mut outside = [true; 6];
    for corner in 0..8 {
        let p = Vec3::new(
            bounds[corner & 1].x,
            bounds[(corner >> 1) & 1].y,
            bounds[(corner >> 2) & 1].z,
        );
        let c = transform * p.extend(1.);
        for (out, plane) in
            outside
                .iter_mut()
                .zip([c.x + c.w, c.w - c.x, c.y + c.w, c.w - c.y, c.z, c.w - c.z])
        {
            *out &= plane < 0.;
        }
    }
    !outside.into_iter().any(|out| out)
}

fn absolute(matrix: DMat4) -> DMat4 {
    DMat4::from_cols_array(&matrix.to_cols_array().map(f64::abs))
}

impl MeshRanges {
    /// Visit visible ranges in original order, coalescing adjacent accepted
    /// nodes, each node's bounds `grow`n (`static_edits::grown`) by what its
    /// material's shader may move its vertices.
    pub fn visible(&self, frustum: Option<&Frustum>, grow: f32, mut draw: impl FnMut(Range<u32>)) {
        let Some(root) = self.nodes.first() else {
            return;
        };
        let Some(frustum) = frustum else {
            draw(root.indices.clone());
            return;
        };
        let mut at = 0;
        let mut pending: Option<Range<u32>> = None;
        while let Some(node) = self.nodes.get(at) {
            match frustum.classify(grown(node.bounds, grow)) {
                Relation::Outside => at = node.end,
                Relation::Crossing if node.end > at + 1 => at += 1,
                _ => {
                    if let Some(range) = &mut pending {
                        if range.end == node.indices.start {
                            range.end = node.indices.end;
                        } else {
                            draw(range.clone());
                            *range = node.indices.clone();
                        }
                    } else {
                        pending = Some(node.indices.clone());
                    }
                    at = node.end;
                }
            }
        }
        if let Some(range) = pending {
            draw(range);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;
