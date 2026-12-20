// SPDX-License-Identifier: MIT OR Apache-2.0
//! View projections, conservative per-batch frusta and stable shadow origins.

use crate::{
    FrameInput, Instance, Scene, SpotLight,
    gpu::{MAIN, MIRROR, SPOT, Uniform},
    shader::{SHADOW_SIZE, reference},
};
use glam::Vec3;

fn packed(v: Vec3, w: f32) -> [f32; 4] {
    v.extend(w).to_array()
}

fn xyz([x, y, z, _]: [f32; 4]) -> Vec3 {
    Vec3::new(x, y, z)
}

fn flip(v: Vec3, mirror: bool) -> Vec3 {
    if mirror { Vec3::new(v.x, -v.y, v.z) } else { v }
}

pub(super) struct Rig {
    sun: Vec3,
    x: Vec3,
    y: Vec3,
    spot: Option<SpotLight>,
}

impl Rig {
    pub fn new(scene: &Scene<'_>) -> Self {
        let sun = Vec3::from(scene.sun.direction).normalize();
        let x = reference(sun).cross(sun).normalize();
        Self {
            sun,
            x,
            y: sun.cross(x),
            spot: scene.spot,
        }
    }

    /// Snap by a whole number of shadow texels so reuse cannot move a
    /// receiver's samples within a stationary surface.
    #[allow(clippy::cast_precision_loss)]
    pub fn cascades(&self, eye: Vec3) -> [[f32; 4]; SPOT] {
        [9., 26., 68., 168.].map(|radius| {
            let step = radius * (384. / SHADOW_SIZE as f32);
            let snap = |v: f32| (v / step).round() * step;
            packed(
                self.x * snap(eye.dot(self.x))
                    + self.y * snap(eye.dot(self.y))
                    + self.sun * snap(eye.dot(self.sun)),
                radius,
            )
        })
    }

    pub fn culling(&self, pass: usize, data: &Uniform) -> Frustum {
        match pass {
            0..SPOT => {
                let c = data[6 + pass];
                Frustum::Cascade {
                    x: self.x,
                    y: self.y,
                    center: xyz(c),
                    half_extent: c[3],
                }
            }
            SPOT => {
                let light = self.spot.expect("spot pass exists only for a spot light");
                Frustum::Spot {
                    position: light.position.into(),
                    range: light.range,
                }
            }
            _ => Frustum::Camera {
                origin: xyz(data[0]),
                right: xyz(data[1]),
                up: xyz(data[2]),
                forward: xyz(data[3]),
                fx: data[1][3],
                fy: data[2][3],
            },
        }
    }
}

#[allow(clippy::cast_precision_loss)] // Texture dimensions and pass numbers fit in 24 bits.
pub(super) fn uniform(
    input: &FrameInput<'_>,
    width: u32,
    height: u32,
    pass: usize,
    shadows: &[[f32; 4]; SPOT],
) -> Uniform {
    let camera = input.camera;
    let eye = Vec3::from(camera.eye);
    let (w, h) = (width as f32, height as f32);
    let aspect = w / h;
    let fy = 1. / (camera.vertical_fov * 0.5).tan();
    let mirror = (MIRROR..MAIN).contains(&pass);
    let secondary = input.reflection.height;
    let plane = if pass == MIRROR + 1 { secondary } else { 0. };
    let origin = flip(eye, mirror) + Vec3::Y * (2. * plane);
    let mut data = [[0.; 4]; 11];
    data[0] = packed(origin, input.time);
    data[1] = packed(flip(camera.right.into(), mirror), fy / aspect);
    data[2] = packed(flip(camera.up.into(), mirror), fy);
    data[3] = packed(flip(camera.forward.into(), mirror), camera.near);
    data[4] = [w, h, 1. / w, 1. / h];
    data[5] = [
        pass as f32,
        plane,
        secondary,
        f32::from(input.reflection.separate_view),
    ];
    data[6..10].copy_from_slice(shadows);
    data[10] = packed(eye.floor() - Vec3::new(16., 5., 16.), 1.);
    data
}

pub(super) enum Frustum {
    Cascade {
        x: Vec3,
        y: Vec3,
        center: Vec3,
        half_extent: f32,
    },
    Spot {
        position: Vec3,
        range: f32,
    },
    Camera {
        origin: Vec3,
        right: Vec3,
        up: Vec3,
        forward: Vec3,
        fx: f32,
        fy: f32,
    },
}

impl Frustum {
    pub fn visible(
        &self,
        instance: &Instance,
        radius: f32,
        displacement: f32,
        max_distance: Option<f32>,
    ) -> bool {
        let [axis_x, axis_y, axis_z, translation] = instance.transform;
        let position = xyz(translation);
        // Distance LOD follows the asset's standing height, including the
        // original wind margin. Stretching it sideways must not change that
        // threshold. Geometric culling still encloses every scaled axis.
        let height = xyz(axis_y).length();
        let lod_margin = radius * height * 1.45;
        let scale = height.max(xyz(axis_x).length()).max(xyz(axis_z).length());
        let radius = lod_margin.max((radius + displacement) * scale);
        match *self {
            Self::Cascade {
                x,
                y,
                center,
                half_extent,
            } => {
                let v = position - center;
                v.dot(x).abs().max(v.dot(y).abs()) <= half_extent + radius
            }
            Self::Spot {
                position: light,
                range,
            } => position.distance(light) <= range + radius,
            Self::Camera {
                origin,
                right,
                up,
                forward,
                fx,
                fy,
            } => {
                let v = position - origin;
                let depth = v.dot(forward);
                let inside = |axis: Vec3, focal: f32| {
                    v.dot(axis).abs() * focal
                        <= depth + radius * (1. + focal * focal).sqrt().max(3.)
                };
                depth >= -radius
                    && inside(right, fx)
                    && inside(up, fy)
                    && max_distance.is_none_or(|limit| v.length() <= limit + lod_margin)
            }
        }
    }
}
