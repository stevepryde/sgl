// Scene adaptation from sgl-tech Thalassa, MIT, Copyright (c) 2026 Steve Pryde.
// See ../../LICENSE-Thalassa for terms.

use crate::{
    camera::DURATION,
    math::{Vec2, Vec3},
};
use sgl_velox::Sprite;
use std::f32::consts::{PI, TAU};

const MAX_SPRITES: usize = 4800;

const PLUNGES: [Vec3; 4] = [
    Vec3::new(15.9, 0.0, -42.0),
    Vec3::new(-15.9, 0.0, -61.0),
    Vec3::new(16.0, 0.0, -95.6),
    Vec3::new(-16.0, 0.0, -95.6),
];

fn plunge(pos: Vec3) -> (Vec3, f32) {
    if pos.z < -90.0 {
        (Vec3::NEG_Z, if pos.x > 0.0 { 2.21 } else { 2.98 })
    } else {
        (-pos.x.signum() * Vec3::X, 3.91)
    }
}

#[allow(clippy::cast_precision_loss)]
fn push_birds(eye: Vec3, phase: f32, out: &mut Vec<Sprite>) {
    // Separate thermals keep the flock off the flyout and the return
    // turn. Bank and foreshorten the wings as the tangent turns across us.
    for (center, radius, start, count) in [
        (
            Vec3::new(-4.0, 29.0, -107.0),
            Vec2::new(21.0, 14.0),
            -0.28,
            6u32,
        ),
        (
            Vec3::new(30.0, 24.0, -136.0),
            Vec2::new(14.0, 10.0),
            1.1,
            5u32,
        ),
        (
            Vec3::new(-11.0, 21.0, -143.0),
            Vec2::new(14.0, 12.0),
            3.5,
            5u32,
        ),
    ] {
        for idx in 0..count {
            let a = idx as f32 * 2.4 + start;
            let angle = phase + start + 0.38 * (idx as f32 - 2.0) + 0.08 * a.cos();
            let (sin, cos) = angle.sin_cos();
            let height = 2.05 * (a + 0.76).sin() + 0.64 * (3.0 * phase + a).sin();
            let pos = center + Vec3::new(radius.x * cos, height, radius.y * sin);
            let tangent = Vec3::new(-radius.x * sin, 0.0, radius.y * cos).normalize();
            let view = (eye - pos).normalize();
            let span = (1.39 + 0.11 * (a * 3.0).sin()) * (0.84 + 0.16 * tangent.dot(view).abs());
            let rotation = 0.42 * tangent.cross(view).y + 0.11 * (4.0 * phase + a).sin();
            out.push(Sprite {
                position: pos.to_array(),
                kind: 0,
                size: [span, 0.85 + 0.14 * (5.0 * phase + a).cos()],
                rotation,
                color: [1.0; 4],
            });
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn push_pollen(eye: Vec3, seconds: f32, out: &mut Vec<Sprite>) {
    for idx in 0..460u32 {
        let a = idx as f32 * 2.39996;
        let pos = Vec3::new(
            a.cos() * 5.0 + (a + seconds * 0.56).sin(),
            2.0 + 1.63 * (a * 7.1 + seconds * 0.4).cos(),
            -a.sin() * 9.0 - 8.0,
        );
        let alpha =
            (0.44 + 0.34 * (seconds * 1.42 + a).sin()) * (eye.distance(pos) - 0.55).clamp(0.0, 1.0);
        let size = Vec2::splat(0.026 + 0.047 * (a * 31.0).sin().powi(6));
        let color = if idx.is_multiple_of(4) {
            [2.4, 0.65, 4.1, alpha]
        } else {
            [5.1, 2.9, 0.65, alpha]
        };
        out.push(Sprite {
            position: pos.to_array(),
            kind: 1,
            size: size.to_array(),
            rotation: 0.0,
            color,
        });
    }
}

#[allow(clippy::cast_precision_loss)]
fn push_underwater(eye: Vec3, seconds: f32, phase: f32, out: &mut Vec<Sprite>) {
    if eye.y >= 0.24 {
        return;
    }
    // Slow plankton drifts across the same slanted shaft coordinates as
    // the underwater light. Use the radial pollen texture for the halo.
    for idx in 0..870u32 {
        let theta = idx as f32 * 2.39996;
        let z = -44.0 - (theta * 1.67).fract() * 19.0;
        let y = -0.35 - (theta * 3.29).fract() * 3.66 + 0.18 * (theta + seconds * 0.41).sin();
        let x = 10.0
            + 0.27 * (z + 44.0)
            + 11.0 * ((theta * 8.47).fract() - 0.5)
            + 0.36 * (theta * 5.0 + seconds * 0.36).cos();
        let pos = Vec3::new(x, y, z);
        let distance = pos.distance(eye);
        let fade = (distance - 0.46).clamp(0.0, 1.0)
            * (1.0 - distance / 10.0).max(0.0)
            * (0.24 - eye.y).clamp(0.0, 1.0);
        if fade <= 0.0 {
            continue;
        }
        let light = 0.38
            + 0.62
                * (1.74 * (x + y * 0.42) + 0.61 * (z + y * 0.53) + seconds * 0.54)
                    .sin()
                    .powi(4);
        let size = Vec2::splat(0.017 + 0.038 * (theta * 4.1).fract());
        let color = if idx.is_multiple_of(5) {
            [3.9, 2.7, 0.96, fade * light]
        } else {
            [0.68, 2.83, 3.48, fade * light]
        };
        out.push(Sprite {
            position: pos.to_array(),
            kind: 1,
            size: size.to_array(),
            rotation: 0.0,
            color,
        });
    }
    // Small shoals cross the shafts in loose formation. Fade both
    // near the lens and at the waterline like the surrounding motes.
    for idx in 0..54u32 {
        let theta = idx as f32 * 2.39996;
        let shoal = (idx / 18) as f32;
        let swim = 4.0 * phase + 2.4 * shoal + 0.38 * theta.sin();
        let z = -49.0 - 5.7 * shoal + 1.22 * swim.cos() + 0.88 * (theta * 3.0).cos();
        let x = 10.0 + 0.27 * (z + 44.0) + 1.19 * swim.sin() + 0.34 * theta.cos();
        let y = -1.91 + 0.34 * (swim * 2.0).sin() + 0.29 * (theta * 5.0).sin();
        let pos = Vec3::new(x, y, z);
        let dist = pos.distance(eye);
        let fade =
            (dist - 1.1).clamp(0.0, 1.0) * (1.0 - dist / 10.0).max(0.0) * (-eye.y).clamp(0.0, 1.0);
        let glint = 0.33 + 0.67 * (theta + 17.0 * phase).cos().powi(6);
        out.push(Sprite {
            position: pos.to_array(),
            kind: 4,
            size: [0.09 + 0.14 * swim.cos().abs(), 0.067],
            rotation: 0.24 * (2.0 * swim).cos(),
            color: [1.04, 8.2, 7.86, fade * glint],
        });
    }
}

#[allow(clippy::cast_precision_loss)]
fn push_bubbles(eye: Vec3, seconds: f32, cycle: f32, out: &mut Vec<Sprite>) {
    for idx in 0..320u32 {
        let theta = idx as f32 * 2.39996;
        let y = (theta * 6.4 + seconds * (0.48 + 0.15 * theta.cos())).rem_euclid(3.7) - 3.78;
        let z = -53.0 + 8.0 * (theta * 9.0).cos();
        let pos = Vec3::new(
            10.0 + 0.27 * (z + 44.0) + 1.43 * theta.sin() + 0.089 * (4.0 * y + theta).cos(),
            y,
            z,
        );
        let size = Vec2::splat(0.012 + 0.046 * (theta * 7.0).sin().powi(6));
        let alpha = (eye.distance(pos) - 0.17).clamp(0.0, 1.0) * (-eye.y + 0.12).clamp(0.0, 1.0);
        out.push(Sprite {
            position: pos.to_array(),
            kind: 2,
            size: size.to_array(),
            rotation: 0.0,
            color: [1.8, 2.74, 2.95, alpha],
        });
    }
    if eye.y < 0.12 {
        for (z, side) in [
            (-48.0, -1.0),
            (-52.0, 1.0),
            (-55.0, -1.0),
            (-59.0, 1.0),
            (-61.0, -1.0),
        ] {
            for idx in 0..27u32 {
                let theta = idx as f32 * 2.39996;
                let age = (theta + cycle * (6.0 + (idx % 3) as f32)).fract();
                let x = 10.0 + 0.27 * (z + 44.0) + side * 1.68;
                let pos = Vec3::new(
                    x + (0.04 + age * 0.2) * (theta + age * 8.0).sin(),
                    -3.43 + 3.38 * age,
                    z + 0.14 * (theta + age * 6.0).cos(),
                );
                let size = Vec2::splat(0.019 + 0.043 * theta.cos().powi(6));
                let fade =
                    (-eye.y + 0.12).clamp(0.0, 1.0) * (eye.distance(pos) - 0.4).clamp(0.0, 1.0);
                out.push(Sprite {
                    position: pos.to_array(),
                    kind: 2,
                    size: size.to_array(),
                    rotation: 0.0,
                    color: [1.8, 2.74, 2.95, fade * (PI * age).sin()],
                });
            }
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn push_waterfalls(seconds: f32, cycle: f32, out: &mut Vec<Sprite>) {
    for plunge_pos in PLUNGES {
        let outside = plunge_pos.z < -90.0;
        let (outward, width) = plunge(plunge_pos);
        let across = outward.cross(Vec3::Y);
        let shelf = plunge_pos - outward * 5.25
            + Vec3::Y
                * if outside {
                    if plunge_pos.x > 0.0 { 8.62 } else { 10.19 }
                } else {
                    11.2
                };
        // Wind peels a soft veil off either edge of each free-falling arc.
        for idx in 0..160u32 {
            let a = idx as f32 * 2.39996;
            let age = (a * 3.57 + seconds * (0.45 + 0.09 * a.cos())).rem_euclid(1.0);
            let upper = idx % 4 < 2;
            let end = if upper { shelf } else { plunge_pos };
            let rise = if upper { 1.29 } else { 1.0 } * shelf.y;
            let reach = if upper { 7.1 } else { 7.4 };
            let side = if idx.is_multiple_of(2) { 1.0 } else { -1.0 };
            let arc_width = if outside {
                if plunge_pos.x > 0.0 { 1.9 } else { 2.58 }
            } else {
                3.25
            };
            let center = end + Vec3::Y * rise * (1.0 - age * age)
                - outward * (reach * (1.0 - age.powf(0.74)) + 0.37 * a.sin())
                + across * side * (arc_width + 0.52 * (a * 3.0).cos() + 0.56 * age);
            let plume = Vec2::new(1.7, 2.5) * (0.57 + age + 0.23 * a.sin());
            out.push(Sprite {
                position: center.to_array(),
                kind: 3,
                size: plume.to_array(),
                rotation: 0.4 * a.cos(),
                color: [1.31, 1.51, 1.65, 0.19 * (PI * age).sin()],
            });
        }
        // Slower billows roll out beyond the short-lived impact spray.
        // Evaluate age directly so seeking and shutter samples agree.
        if outside {
            for idx in 0..64u32 {
                let a = idx as f32 * 2.39996;
                let age = (a + cycle * (13.0 + (idx % 5) as f32)).fract();
                let center = plunge_pos
                    + across * (width * a.sin() + age * 1.62 * (a + 4.0 * age).cos())
                    + outward * (0.48 + age * (2.6 + 1.4 * a.cos()))
                    + Vec3::Y * (0.32 + age * (2.5 + 1.18 * (a * 3.0).sin()));
                let size = Vec2::new(1.35, 0.91) * (1.9 + 4.7 * age);
                out.push(Sprite {
                    position: center.to_array(),
                    kind: 3,
                    size: size.to_array(),
                    rotation: a + age * 0.86 * a.sin(),
                    color: [1.72, 1.79, 1.83, 0.13 * (PI * age).sin()],
                });
            }
        }
        // The upper shelf has its own narrow, elliptical spindrift.
        let scale = 0.58;
        for idx in 0..76u32 {
            let a = idx as f32 * 2.39996;
            let age = (0.41 * seconds + 0.17 * seconds * a.sin() + 3.57 * a).rem_euclid(1.0);
            // Fill the lip evenly. A sinusoidal offset collects
            // sprites into two dense balls at the turning points.
            let u = 2.0 * (idx as f32 + 0.5) / 76.0 - 1.0;
            let center = shelf
                + across * (width * u + 0.35 * age * a.cos())
                + scale
                    * (outward * (1.2 * a.cos() + age * 2.47)
                        + Vec3::Y * (0.1 + age * (1.21 + 1.12 * (a * 2.7).sin())));
            let factor = scale * (0.81 + 3.32 * age + 0.46 * a.cos());
            let size = Vec2::new(1.25, 0.72) * factor;
            let fade = (1.0 - u * u) * (PI * age).sin();
            out.push(Sprite {
                position: center.to_array(),
                kind: 3,
                size: size.to_array(),
                rotation: 0.45 * a.sin() + 0.28 * age * a.cos(),
                color: [1.55, 1.63, 1.71, 0.235 * scale * fade],
            });
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn push_ballistic(seconds: f32, out: &mut Vec<Sprite>) {
    // Evaluate ballistic spray at absolute film time, including the initial frame.
    for plunge_pos in PLUNGES {
        let (dir, width) = plunge(plunge_pos);
        for idx in 0..464u32 {
            let a = idx as f32 * 2.39996;
            let age = (a * 3.71 + seconds / 0.84).fract();
            let drop = idx >= 148;
            let velocity = Vec3::new(a.sin(), 1.2 + (a * 12.0).cos(), (a * 7.0).cos()) * 2.1;
            let origin = plunge_pos + dir.cross(Vec3::Y) * (width * (a * 31.0).sin() * 0.85);
            let center = origin + (velocity + dir * 1.7) * (age * 0.84)
                - Vec3::Y * (if drop { 1.83 * age * age } else { 0.0 });
            let size = if drop { 0.027 } else { 0.9 + 3.25 * age };
            out.push(Sprite {
                position: center.to_array(),
                kind: if drop { 1 } else { 3 },
                size: [size, size],
                rotation: a,
                color: [
                    1.55,
                    1.77,
                    1.93,
                    (age * PI).sin() * if drop { 0.8 } else { 0.18 },
                ],
            });
        }
    }
}

pub fn fill_sprites(eye: Vec3, seconds: f32, out: &mut Vec<Sprite>) {
    out.clear();
    if out.capacity() < MAX_SPRITES {
        out.reserve(MAX_SPRITES);
    }
    let cycle = seconds.rem_euclid(DURATION) / DURATION;
    let phase = TAU * cycle;
    push_birds(eye, phase, out);
    push_pollen(eye, seconds, out);
    push_underwater(eye, seconds, phase, out);
    push_bubbles(eye, seconds, cycle, out);
    push_waterfalls(seconds, cycle, out);
    push_ballistic(seconds, out);
}
