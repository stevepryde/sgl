//! Culling a light or decal by its bounds: a sphere about a light's reach,
//! tightened about a spot's cone as Wicked Engine 4323a33 bounds a spot
//! for its tiled culling (`wiRenderer.cpp`, "a tight fitting sphere around
//! the spotlight cone", MIT, `src/LICENSE-wicked.txt`), or a decal's own
//! box, against a view's clip volume without a far plane (Bevy 9d12036's
//! `HalfSpace`, `ViewFrustum::from_clip_from_world_no_far` and
//! `Frustum::intersects_sphere`, MIT OR Apache-2.0, `src/LICENSE-bevy.txt`)
//! or a box; and the tiles of a camera's screen a light's or decal's bounds
//! reach, which size its tiles' lists. A box against a plane is Ericson's
//! (Real-Time Collision Detection, 5.2.3), and against a box the separating
//! axis test of two boxes (Gottschalk, Lin and Manocha, "OBBTree", SIGGRAPH
//! 1996; Ericson, 4.4.1).
use crate::content::decal::Decal;
use crate::content::light::{Light, LightShape};
use crate::shading::clusters::CLUSTER_TILE_SIZE;
use glam::{Mat3, Mat4, Vec2, Vec3, Vec4, Vec4Swizzles};

#[derive(Clone, Copy, Debug)]
pub(super) struct Sphere {
    pub center: Vec3,
    pub radius: f32,
}

/// The sphere that bounds what `light` reaches: its range about it, or
/// about a spot narrower than a right angle across, Wicked's sphere through
/// its apex and the rim of its cone at its range, where that is smaller.
/// The light culling stage bounds a light by the same sphere
/// (`light_culling.wgsl`'s `light_sphere`).
pub(super) fn light_sphere(light: &Light) -> Sphere {
    let range = Sphere {
        center: light.position,
        radius: light.range,
    };
    match light.shape {
        LightShape::Spot {
            direction,
            outer_angle,
            ..
        } => {
            let cos = outer_angle.cos();
            let radius = 0.5 * light.range / (cos * cos);
            if radius < light.range {
                Sphere {
                    center: light.position + direction.normalize() * radius,
                    radius,
                }
            } else {
                range
            }
        }
        _ => range,
    }
}

/// `decal`'s box: its centre and its half extents along its axes.
pub(super) fn decal_box(decal: &Decal) -> (Vec3, Mat3) {
    let axes = Mat3::from_quat(decal.rotation.normalize());
    let half = decal.size * 0.5;
    (
        decal.position,
        Mat3::from_cols(
            axes.x_axis * half.x,
            axes.y_axis * half.y,
            axes.z_axis * half.z,
        ),
    )
}

/// Bevy's `HalfSpace`: a plane through `normal_d`, normalised; a point `p`
/// is inside where `normal · p + d > 0`.
#[derive(Clone, Copy)]
pub(super) struct HalfSpace(pub Vec4);

impl HalfSpace {
    pub fn new(normal_d: Vec4) -> Self {
        Self(normal_d * normal_d.xyz().length_recip())
    }

    /// Whether a box about `center` with half extents `half`, a column for
    /// each of its axes, reaches inside: its centre lies no farther outside
    /// than its extent along the normal.
    pub fn reaches_box(&self, center: Vec3, half: Mat3) -> bool {
        let normal = self.0.xyz();
        let extent = (half.transpose() * normal).abs().element_sum();
        normal.dot(center) + self.0.w + extent > 0.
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
/// range, as the camera's candidates are culled and Wicked Engine culls the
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

    /// Whether `decal`'s box reaches into the volume: no plane of it leaves
    /// the box wholly outside.
    pub fn reaches_decal(&self, decal: &Decal) -> bool {
        let (center, half) = decal_box(decal);
        self.0.iter().all(|plane| plane.reaches_box(center, half))
    }
}

/// Pixels a tile's bounds are widened by on each side beyond the screen
/// rectangle a light's or decal's bounds project to: a pixel the light
/// culling stage widens each tile by, and one for the frame's jitter.
const GUARD_PIXELS: f32 = 2.;

/// A camera as its candidates are culled and its tiles' lists sized:
/// its clip volume, and the screen its tiles cover.
pub(super) struct CameraFrame {
    view: Mat4,
    projection: Mat4,
    volume: ViewVolume,
    screen: Vec2,
    tiles: [u32; 2],
}

impl CameraFrame {
    /// The camera of `view` and unjittered, unclipped `projection`,
    /// rendering `screen` pixels in `tiles`. Its side clip planes are widened
    /// by a pixel on each edge so subpixel TAA/FSR jitter cannot bring a
    /// visible pixel outside the unjittered candidate volume while keeping
    /// the candidate list invariant across jitter phases at rest.
    pub fn new(view: Mat4, projection: Mat4, screen: [u32; 2], tiles: [u32; 2]) -> Self {
        let screen = Vec2::new(screen[0].max(1) as f32, screen[1].max(1) as f32);
        let guard = Mat4::from_scale(Vec3::new(
            screen.x / (screen.x + 2.),
            screen.y / (screen.y + 2.),
            1.,
        ));
        Self {
            view,
            projection,
            volume: ViewVolume::new(guard * projection * view),
            screen,
            tiles,
        }
    }

    /// How many tiles the bounds of what `light` reaches cover on screen,
    /// or none where they miss the clip volume.
    pub fn light_tiles(&self, light: &Light) -> Option<u32> {
        let sphere = light_sphere(light);
        if !intersects_sphere(&self.volume.0, &sphere) {
            return None;
        }
        let center = self.view.transform_point3(sphere.center);
        let radius = Vec3::splat(sphere.radius);
        let (low, high) = (center - radius, center + radius);
        Some(self.tiles_about(std::array::from_fn(|corner| {
            Vec3::select(
                glam::BVec3::new(corner & 1 != 0, corner & 2 != 0, corner & 4 != 0),
                high,
                low,
            )
        })))
    }

    /// How many tiles `decal`'s box covers on screen, or none where it
    /// misses the clip volume.
    pub fn decal_tiles(&self, decal: &Decal) -> Option<u32> {
        if !self.volume.reaches_decal(decal) {
            return None;
        }
        let (center, half) = decal_box(decal);
        Some(self.tiles_about(std::array::from_fn(|corner| {
            let sign = |bit: usize| if corner & bit != 0 { 1. } else { -1. };
            self.view
                .transform_point3(center + half * Vec3::new(sign(1), sign(2), sign(4)))
        })))
    }

    /// The tiles about the screen rectangle that view-space `corners`
    /// project to, widened by `GUARD_PIXELS` and a tile: every tile, where
    /// a corner lies at or behind the eye's plane.
    fn tiles_about(&self, corners: [Vec3; 8]) -> u32 {
        let [width, height] = self.tiles;
        let mut low = Vec2::splat(f32::INFINITY);
        let mut high = Vec2::splat(f32::NEG_INFINITY);
        for corner in corners {
            let clip = self.projection * corner.extend(1.);
            // A corner at or behind the eye's plane, or not a number.
            if clip.w.is_nan() || clip.w <= 1e-6 {
                return width * height;
            }
            let ndc = clip.xy() / clip.w;
            let pixel = Vec2::new(ndc.x + 1., 1. - ndc.y) * 0.5 * self.screen;
            low = low.min(pixel);
            high = high.max(pixel);
        }
        let side = CLUSTER_TILE_SIZE as f32;
        let last = Vec2::new(width as f32 - 1., height as f32 - 1.);
        let first = ((low - GUARD_PIXELS) / side - 1.)
            .floor()
            .clamp(Vec2::ZERO, last);
        let end = ((high + GUARD_PIXELS) / side + 1.)
            .floor()
            .clamp(Vec2::ZERO, last);
        let span = end - first + 1.;
        (span.x * span.y) as u32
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
