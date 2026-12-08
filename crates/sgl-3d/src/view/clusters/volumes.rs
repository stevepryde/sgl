//! Culling a light or decal by its range: a sphere against a view's clip
//! volume without a far plane, as the camera's cluster assignment culls
//! them, or against a box, a decal's own box exactly. Bevy 9d12036's
//! `HalfSpace`, `ViewFrustum::from_clip_from_world_no_far` and
//! `Frustum::intersects_sphere`, which `assign` ports with its assignment,
//! MIT OR Apache-2.0 (`src/LICENSE-bevy.txt`). The decal's box against a box
//! is the separating axis test of two boxes (Gottschalk, Lin and Manocha,
//! "OBBTree", SIGGRAPH 1996; Ericson, Real-Time Collision Detection, 4.4.1).
use crate::content::decal::Decal;
use crate::content::light::Light;
use glam::{Mat3, Mat4, Vec3, Vec4, Vec4Swizzles};

/// The sphere that bounds `decal`'s box.
pub(super) fn decal_sphere(decal: &Decal) -> Sphere {
    Sphere {
        center: decal.position,
        radius: 0.5 * decal.size.length(),
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Sphere {
    pub center: Vec3,
    pub radius: f32,
}

/// Bevy's `HalfSpace`: a plane through `normal_d`, normalised; a point `p`
/// is inside where `normal · p + d > 0`.
#[derive(Clone, Copy)]
pub(super) struct HalfSpace(pub Vec4);

impl HalfSpace {
    pub fn new(normal_d: Vec4) -> Self {
        Self(normal_d * normal_d.xyz().length_recip())
    }
    pub fn normal(&self) -> Vec3 {
        self.0.xyz()
    }
    pub fn d(&self) -> f32 {
        self.0.w
    }
}

/// The view's clip volume without a far plane (Bevy's
/// `ViewFrustum::from_clip_from_world_no_far`): left, right, bottom, top and
/// the reversed-Z near plane.
pub(super) fn frustum(clip_from_world: Mat4) -> [HalfSpace; 5] {
    let row = |i| clip_from_world.row(i);
    let row3 = row(3);
    [
        HalfSpace::new(row3 + row(0)),
        HalfSpace::new(row3 - row(0)),
        HalfSpace::new(row3 + row(1)),
        HalfSpace::new(row3 - row(1)),
        HalfSpace::new(row3 - row(2)),
    ]
}

/// `Frustum::intersects_sphere`.
pub(super) fn intersects_sphere(frustum: &[HalfSpace; 5], sphere: &Sphere) -> bool {
    let center = sphere.center.extend(1.);
    frustum
        .iter()
        .all(|half_space| half_space.0.dot(center) + sphere.radius > 0.)
}

/// A view's clip volume without a far plane, for culling lights by their
/// range, as the camera's assignment culls them and Wicked Engine culls the
/// frame's light list.
pub(crate) struct ViewVolume([HalfSpace; 5]);

impl ViewVolume {
    pub fn new(clip_from_world: Mat4) -> Self {
        Self(frustum(clip_from_world))
    }

    /// Whether `light`'s range reaches into the volume.
    pub fn reaches(&self, light: &Light) -> bool {
        intersects_sphere(
            &self.0,
            &Sphere {
                center: light.position,
                radius: light.range,
            },
        )
    }

    /// Whether the sphere about `decal`'s box reaches into the volume.
    pub fn reaches_decal(&self, decal: &Decal) -> bool {
        intersects_sphere(&self.0, &decal_sphere(decal))
    }
}

/// A box, for culling lights by their range as the dynamic GI volume's
/// grid culls them against its cells: a sphere reaches it where its centre
/// lies within its radius of the box's nearest point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BoxVolume {
    pub min: Vec3,
    pub max: Vec3,
}

impl BoxVolume {
    /// The box grown by `margin` on every side.
    pub fn grown(&self, margin: f32) -> Self {
        Self {
            min: self.min - margin,
            max: self.max + margin,
        }
    }

    /// The box about `decal`'s box.
    pub fn about_decal(decal: &Decal) -> Self {
        let half = Mat3::from_quat(decal.rotation).abs() * (decal.size * 0.5);
        Self {
            min: decal.position - half,
            max: decal.position + half,
        }
    }

    /// Whether `decal`'s box overlaps this one: no axis of either box, nor
    /// any cross product of an axis of each, separates them.
    pub fn overlaps_decal(&self, decal: &Decal) -> bool {
        let center = (self.min + self.max) * 0.5;
        let half = (self.max - self.min) * 0.5;
        let axes = Mat3::from_quat(decal.rotation);
        let decal_half = decal.size * 0.5;
        let offset = decal.position - center;
        // The decal's axes in the box's frame, the world's.
        let columns = [axes.x_axis, axes.y_axis, axes.z_axis];
        let separates = |axis: Vec3| {
            let reach = half.dot(axis.abs())
                + columns
                    .iter()
                    .zip(decal_half.to_array())
                    .map(|(column, extent)| extent * column.dot(axis).abs())
                    .sum::<f32>();
            offset.dot(axis).abs() > reach
        };
        let world = [Vec3::X, Vec3::Y, Vec3::Z];
        if world.iter().chain(&columns).any(|&axis| separates(axis)) {
            return false;
        }
        // Edge pairs; a parallel pair's zero cross product separates
        // nothing.
        !world.iter().any(|&a| {
            columns.iter().any(|&b| {
                let axis = a.cross(b);
                axis.length_squared() > 1e-12 && separates(axis)
            })
        })
    }

    /// Whether `light`'s range reaches into the box.
    pub fn reaches(&self, light: &Light) -> bool {
        let nearest = light.position.clamp(self.min, self.max);
        nearest.distance_squared(light.position) <= light.range * light.range
    }
}
