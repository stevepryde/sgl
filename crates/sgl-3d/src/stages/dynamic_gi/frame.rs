//! What a frame's passes take from the scene and the camera beside the
//! volume's placement: the moving instances' bounds about its probes, and
//! the camera's frustum.
use super::buffers::{BoundsUniform, MOST_MOVING_BOUNDS};
use crate::Scene;
use crate::content::dynamic_gi::DynamicGiVolume;
use crate::content::identity::Identity;
use glam::{Mat4, Vec3, Vec4};

/// A frame's moving bounds (`moving_bounds`), and the instances it chose
/// them from by distance, kept from frame to frame so a frame allocates
/// nothing once they have grown (AR-14).
#[derive(Default)]
pub(super) struct MovingBounds {
    /// Each moving instance near the volume: its squared distance (doubled),
    /// index and world bounds.
    moving: Vec<(f32, usize, [Vec3; 2])>,
    pub bounds: Vec<BoundsUniform>,
}

/// The world bounds of `scene`'s drawn moving instances that reach into the
/// cells of `placement`'s probes, the nearest `eye` first (equal distances
/// by instance index), at most `MOST_MOVING_BOUNDS`: the probes about them
/// trace as active ones do. Into `gathered.bounds`.
pub(super) fn moving_bounds(
    scene: &Scene,
    placement: &DynamicGiVolume,
    eye: Vec3,
    gathered: &mut MovingBounds,
) {
    let MovingBounds { moving, bounds } = gathered;
    let extent = [
        placement.origin - placement.spacing,
        placement.end() + placement.spacing,
    ];
    moving.clear();
    moving.extend(
        scene
            .instances
            .moving
            .iter()
            .map(|&id| (id, scene.instances.get(id).expect("listed moving instance")))
            .filter(|(_, instance)| instance.state.visible)
            .map(|(id, instance)| {
                let model = scene.drawn_model(instance.state.model);
                let posed = crate::scene::static_edits::posed_bounds(
                    instance.ray_edit_bounds(instance.bounds(model)),
                    instance.state.pose,
                );
                (id.index(), posed)
            })
            .filter(|(_, [min, max])| min.cmple(extent[1]).all() && max.cmpge(extent[0]).all())
            .map(|(index, [min, max])| ((min + max).distance_squared(eye * 2.), index, [min, max])),
    );
    moving.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    bounds.clear();
    bounds.extend(
        moving
            .iter()
            .take(MOST_MOVING_BOUNDS as usize)
            .map(|&(_, _, [min, max])| BoundsUniform {
                min: min.to_array(),
                kind: 0,
                max: max.to_array(),
                sky_reach: 0.,
            }),
    );
}

/// Append affected regions after the still-visible receivers. An overflow
/// of either the scene journal or the cascade list conservatively expands
/// that edit to the cascade. A distant edit wakes a paused volume to
/// rediscover long indirect paths, without shortening its filters.
pub(super) fn local_edits(
    scene: &Scene,
    sources: &super::emitters::Emitters,
    suns: &[crate::shading::uniforms::DirectionalLightUniform],
    revision: u64,
    volume: &mut super::buffers::VolumeUniform,
    bounds: &mut Vec<BoundsUniform>,
) {
    let journal = &scene.gi_edits;
    if revision == journal.revision() {
        return;
    }
    let first = bounds.len();
    let overflow = |volume: &mut super::buffers::VolumeUniform, bounds: &mut Vec<BoundsUniform>| {
        // Send a full-coverage region so even probes not scheduled this
        // frame retain the same response window as a normal local edit.
        bounds.truncate(first);
        bounds.push(BoundsUniform {
            min: [f32::MIN; 3],
            max: [f32::MAX; 3],
            kind: if journal.geometry_since(revision) {
                2
            } else {
                1
            },
            sky_reach: 0.,
        });
        volume.changed = 1;
        volume.edit_count = 1;
    };
    let Some(edits) = journal.since(revision) else {
        overflow(volume, bounds);
        return;
    };
    let origin = Vec3::from_array(volume.origin);
    let spacing = Vec3::from_array(volume.spacing);
    let end = origin + (glam::UVec3::from_array(volume.probes).as_vec3() - 1.) * spacing;
    // A probe can relocate by half a spacing. Cover its longest stored
    // depth and all directions used for its in-cell classification.
    let reach = Vec3::splat(volume.max_distance.max(spacing.length())) + spacing * 0.5;
    let mut push = |[min, max]: [Vec3; 2], geometry: bool| {
        // A sphere of radius r at distance d covers at most (r/d)^2
        // of a cosine-weighted hemisphere. Include possible relocation.
        let center = min * 0.5 + max * 0.5;
        let sky_reach = if geometry {
            crate::shading::dynamic_gi::angular_reach(max - min) + 0.5 * spacing.length()
        } else {
            0.
        };
        let min = min - reach;
        let max = max + reach;
        if (min.cmple(end).all() && max.cmpge(origin).all())
            || (geometry && center.clamp(origin, end).distance(center) <= sky_reach)
        {
            if bounds.len() - first >= MOST_MOVING_BOUNDS as usize {
                return false;
            }
            bounds.push(BoundsUniform {
                min: min.to_array(),
                max: max.to_array(),
                kind: if geometry { 2 } else { 1 },
                sky_reach,
            });
        }
        true
    };
    for edit in edits.clone() {
        if !push(edit.bounds, edit.geometry) {
            overflow(volume, bounds);
            return;
        }
    }
    // A visibility ray can leave the back of a transmitting surface.
    // Clip back points against the expanded reach, then bound front hits.
    let offset = if journal.geometry_since(revision) {
        transmission_offset(scene)
    } else {
        0.
    };
    let expand = |bounds| crate::scene::static_edits::grown(bounds, offset);
    // Extrude each moving blocker in the direction the sun shines.
    // Only the segment crossing this cascade's reach contributes.
    for sun in suns.iter().filter(|sun| {
        sun.flags & crate::shading::uniforms::DIRECTIONAL_LIGHT_SHADOW != 0
            && sun.shadow_opacity > 0.
    }) {
        let travel = -Vec3::from_array(sun.direction_to_light).normalize_or_zero();
        for edit in edits.clone().filter(|e| e.geometry) {
            if let Some(shadow) = shadow_bounds(
                edit.bounds,
                expand([origin - reach, end + reach]),
                travel,
                sun.disc_radius,
            ) && !push(expand(shadow), false)
            {
                overflow(volume, bounds);
                return;
            }
        }
    }
    // A door can change a shadow well beyond its own swept bounds.
    if journal.geometry_since(revision) {
        for source in sources.bounds(scene) {
            for edit in edits.clone().filter(|e| e.geometry) {
                if let Some(shadow) =
                    area_shadow(edit.bounds, source, [origin - reach, end + reach])
                    && !push(shadow, false)
                {
                    overflow(volume, bounds);
                    return;
                }
            }
        }
        for (_, light) in scene.lights.on().filter(|(_, l)| l.casts_shadow) {
            let area = crate::scene::gi_edits::light_bounds(light);
            let clip = [area[0].max(origin - reach), area[1].min(end + reach)];
            if clip[0].cmpgt(clip[1]).any() {
                continue;
            }
            let source = light_source(light);
            for edit in edits.clone().filter(|e| e.geometry) {
                // The source can extend outside the attenuation range.
                if let Some(shadow) = area_shadow(edit.bounds, source, expand(clip)) {
                    // Attenuation and probe reach still apply at the front hit.
                    let [lo, hi] = expand(shadow);
                    if !push([lo.max(clip[0]), hi.min(clip[1])], false) {
                        overflow(volume, bounds);
                        return;
                    }
                }
            }
        }
    }
    if bounds.len() > first {
        volume.changed = 1;
        volume.edit_count = (bounds.len() - first) as u32;
    }
}

/// Thickness maps can only attenuate the authored factor. Match
/// transmission_world_thickness in vertex.wgsl for each contributing pose.
fn transmission_offset(scene: &Scene) -> f32 {
    if !scene.materials.counts.holds_diffuse_transmission() {
        return 0.;
    }
    let mut offset = 0.0_f32;
    for (_, material) in scene.materials.slots.iter() {
        let m = &material.values;
        if m.diffuse_transmission == 0. || m.thickness == 0. {
            continue;
        }
        for &model in material.users.keys() {
            for instance in scene.instances.gi_placements(model) {
                let pose = instance.state.pose;
                let scale = pose.x_axis.truncate().length()
                    + pose.y_axis.truncate().length()
                    + pose.z_axis.truncate().length();
                offset = offset.max(m.thickness * scale / 3.);
            }
        }
    }
    offset
}

fn light_source(light: &crate::Light) -> [Vec3; 2] {
    let extent = match light.shape {
        crate::LightShape::Point { radius } | crate::LightShape::Spot { radius, .. } => {
            Vec3::splat(radius)
        }
        crate::LightShape::Rect { .. } => {
            let record = crate::shading::lights::LightRecord::new(light, [0.; 4]);
            let width = Vec3::from_array(record.half_width);
            let height =
                width.cross(Vec3::from_array(record.direction)).normalize() * record.half_height;
            width.abs() + height.abs()
        }
    };
    crate::scene::static_edits::outward(
        light.position.as_dvec3() - extent.as_dvec3(),
        light.position.as_dvec3() + extent.as_dvec3(),
    )
}

/// At distance factor t beyond a blocker b seen from emitter e, the
/// shadow is at b + t (b - e). Intersect the six half spaces with t>=0
/// before taking the swept bounds, including a penumbra for the whole source.
fn area_shadow([lo, hi]: [Vec3; 2], [a, b]: [Vec3; 2], [min, max]: [Vec3; 2]) -> Option<[Vec3; 2]> {
    let [lo, hi, a, b, min, max] = [lo, hi, a, b, min, max].map(|v| v.as_dvec3());
    let low = lo - b;
    let high = hi - a;
    let mut near = 0.0_f64;
    let mut far = f64::INFINITY;
    for axis in 0..3 {
        for (speed, limit) in [
            (low[axis], max[axis] - lo[axis]),
            (-high[axis], hi[axis] - min[axis]),
        ] {
            if speed > 0. {
                far = far.min(limit / speed);
            } else if speed < 0. {
                near = near.max(limit / speed);
            } else if limit < 0. {
                return None;
            }
        }
    }
    if far < near {
        return None;
    }
    // With no exit plane, every expanding direction reaches the boundary.
    let mut lower = lo;
    let mut upper = hi;
    for axis in 0..3 {
        lower[axis] += low[axis] * if low[axis] < 0. { far } else { near };
        upper[axis] += high[axis] * if high[axis] > 0. { far } else { near };
    }
    Some(crate::scene::static_edits::outward(
        lower.max(min),
        upper.min(max),
    ))
}

/// Translate the blocker along an infinite ray and intersect the
/// resulting sweep with the cascade. Expand by the greatest penumbra
/// possible between any two points in these bounds before clipping.
fn shadow_bounds(
    [lo, hi]: [Vec3; 2],
    [min, max]: [Vec3; 2],
    travel: Vec3,
    radius: f32,
) -> Option<[Vec3; 2]> {
    let mut far = (max - lo).abs().max((hi - min).abs()).length();
    let spread = Vec3::splat(far * radius);
    let lo = lo - spread;
    let hi = hi + spread;
    let mut near = 0.0_f32;
    for i in 0..3 {
        if travel[i] == 0. {
            if min[i] > hi[i] || max[i] < lo[i] {
                return None;
            }
        } else {
            let t0 = (min[i] - hi[i]) / travel[i];
            let t1 = (max[i] - lo[i]) / travel[i];
            near = near.max(t0.min(t1));
            far = far.min(t0.max(t1));
        }
    }
    (near <= far).then(|| {
        [
            (lo + (near * travel).min(far * travel)).max(min),
            (hi + (near * travel).max(far * travel)).min(max),
        ]
    })
}

/// The planes of `clip_from_world`'s clip volume, each normalised with the
/// inside where `dot(xyz, p) + w >= 0`; a plane at infinity, such as
/// `perspective`'s far plane, takes everything.
pub(super) fn frustum(clip_from_world: Mat4) -> [[f32; 4]; 6] {
    let row = |index| clip_from_world.row(index);
    [
        row(3) + row(0),
        row(3) - row(0),
        row(3) + row(1),
        row(3) - row(1),
        row(2),
        row(3) - row(2),
    ]
    .map(|plane: Vec4| {
        let length = plane.truncate().length();
        if length > 1e-12 && length.is_finite() {
            (plane / length).to_array()
        } else {
            [0., 0., 0., 1.]
        }
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::{Light, LightShape, test_support};

    // Run the actual edit journal and read the radiance windows passed
    // to allocation. The blocker sits midway along a known light segment.
    fn windows(
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        shape: LightShape,
        source: Vec3,
        receiver: Vec3,
        range: f32,
    ) -> Vec<BoundsUniform> {
        let mut scene = Scene::new(device, queue);
        scene
            .add_light(
                device,
                queue,
                Light {
                    shape,
                    range,
                    casts_shadow: true,
                    ..Default::default()
                },
            )
            .unwrap();
        shadow_windows(
            &mut scene,
            (source + receiver) * 0.5,
            Vec3::splat(-10.),
            [201; 3],
        )
    }

    fn shadow_windows(
        scene: &mut Scene,
        mid: Vec3,
        origin: Vec3,
        probes: [u32; 3],
    ) -> Vec<BoundsUniform> {
        let revision = scene.gi_edits.revision();
        scene.gi_edits.record([mid - 0.01, mid + 0.01], true);
        let mut volume = super::super::buffers::VolumeUniform {
            origin: origin.to_array(),
            spacing: [0.1; 3],
            probes,
            max_distance: 0.15,
            ..bytemuck::Zeroable::zeroed()
        };
        let mut bounds = Vec::new();
        local_edits(
            scene,
            &Default::default(),
            &[],
            revision,
            &mut volume,
            &mut bounds,
        );
        bounds.retain(|b| b.kind == 1);
        bounds
    }
    fn covers(bounds: &[BoundsUniform], p: Vec3) -> bool {
        bounds.iter().any(|b| {
            p.cmpge(Vec3::from_array(b.min)).all() && p.cmple(Vec3::from_array(b.max)).all()
        })
    }

    #[test]
    fn ddgi_local_shadow_bounds_cover_occluded_receivers() {
        let Some((device, queue)) = test_support::device() else {
            return;
        };
        let receiver = Vec3::Z * 8.;
        for (shape, source) in [
            (LightShape::Point { radius: 0. }, Vec3::ZERO),
            (
                LightShape::Spot {
                    direction: Vec3::Z,
                    inner_angle: 0.1,
                    outer_angle: 0.5,
                    radius: 2.,
                },
                Vec3::X * 1.9,
            ),
            (
                LightShape::Rect {
                    direction: Vec3::Z * 2.,
                    width_axis: Vec3::X * 0.1 + Vec3::Z,
                    width: 4.,
                    height: 6.,
                },
                Vec3::new(1.9, 2.9, 0.),
            ),
            // Roll a long thin strip 45 degrees around its normal.
            (
                LightShape::Rect {
                    direction: Vec3::Z,
                    width_axis: Vec3::new(1., 1., 0.).normalize(),
                    width: 8.,
                    height: 0.2,
                },
                Vec3::new(2.8, 2.8, 0.),
            ),
        ] {
            let bounds = windows((&device, &queue), shape, source, receiver, 10.);
            assert!(covers(&bounds, receiver), "{shape:?}: {bounds:?}");
        }
    }

    #[test]
    fn ddgi_shadow_covers_front_hit_of_thick_receiver() {
        let Some((device, queue)) = test_support::device() else {
            return;
        };
        let mut scene = Scene::new(&device, &queue);
        scene
            .add_light(
                &device,
                &queue,
                Light {
                    shape: LightShape::Point { radius: 0. },
                    range: 10.,
                    casts_shadow: true,
                    ..Default::default()
                },
            )
            .unwrap();
        let front = Vec3::Z * 8.;
        let normal = Vec3::new(0.8, 0., 0.6);
        let blocker = Vec3::new(-0.4, 0., 3.7);
        // The blocker is halfway to the back point (-0.8, 0, 7.4).
        // Keep that point outside the cascade, with the front just inside.
        let mut cube = test_support::cube();
        cube.materials[0].diffuse_transmission = 1.;
        cube.materials[0].thickness = 1.;
        let ids = scene.add_asset(&device, &queue, cube).unwrap();
        let mut state = crate::InstanceState::new(ids.model);
        state.pose = Mat4::from_rotation_translation(
            glam::Quat::from_rotation_arc(Vec3::Z, normal),
            front - normal * 0.5,
        );
        scene
            .add_instance(&device, &queue, state, crate::Mobility::Static)
            .unwrap();
        let windows = shadow_windows(&mut scene, blocker, front, [2; 3]);
        assert!(covers(&windows, front), "{windows:?}");
        let wide = shadow_windows(&mut scene, blocker, Vec3::splat(-12.), [241; 3]);
        assert!(!covers(&wide, Vec3::new(-1.2, 0., 11.)), "{wide:?}");
        // The entire cascade is beyond the light's range.
        assert!(shadow_windows(&mut scene, blocker, Vec3::Z * 12., [2; 3]).is_empty());
    }

    #[test]
    fn ddgi_local_shadow_bounds_leave_unrelated_cells_alone() {
        let Some((device, queue)) = test_support::device() else {
            return;
        };
        let bounds = windows(
            (&device, &queue),
            LightShape::Point { radius: 0.1 },
            Vec3::ZERO,
            Vec3::Z * 8.,
            10.,
        );
        assert!(covers(&bounds, Vec3::Z * 8.));
        for p in [Vec3::X * 5., Vec3::NEG_Z * 6., Vec3::Z * 2.] {
            assert!(!covers(&bounds, p), "{p}: {bounds:?}");
        }
    }

    #[test]
    fn ddgi_shadow_projection_handles_parallel_and_oversized_sources() {
        let clip = [Vec3::splat(-2.), Vec3::splat(2.)];
        let flat = [Vec3::ZERO, Vec3::X];
        assert!(area_shadow([Vec3::Z * 3.; 2], [Vec3::ZERO; 2], clip).is_none());
        let [lo, hi] = area_shadow(flat, flat, clip).unwrap();
        assert_eq!([lo, hi], [-2. * Vec3::X, 2. * Vec3::X]);
        let Some((device, queue)) = test_support::device() else {
            return;
        };
        let receiver = Vec3::Z;
        for shape in [
            LightShape::Point { radius: 8. },
            LightShape::Rect {
                direction: Vec3::Z,
                width_axis: Vec3::X,
                width: 16.,
                height: 1.,
            },
        ] {
            let bounds = windows((&device, &queue), shape, 7. * Vec3::X, receiver, 2.);
            assert!(covers(&bounds, receiver), "{shape:?}: {bounds:?}");
        }
    }
}
