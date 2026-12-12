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
                    instance.bounds(model),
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
            0.5 * ((max - min).length() * (super::buffers::FIXED_RAYS as f32).sqrt()
                + spacing.length())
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
                [origin - reach, end + reach],
                travel,
                sun.disc_radius,
            ) && !push(shadow, false)
            {
                overflow(volume, bounds);
                return;
            }
        }
    }
    // A door can change a shadow well beyond its own swept bounds.
    // Append a local light only once even when it sees several movers.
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
            if (area[0] - reach).cmpgt(end).any() || (area[1] + reach).cmplt(origin).any() {
                continue;
            }
            let affected = edits.clone().any(|edit| {
                edit.geometry
                    && light
                        .position
                        .clamp(edit.bounds[0], edit.bounds[1])
                        .distance_squared(light.position)
                        <= light.range * light.range
            });
            if affected && !push(area, false) {
                overflow(volume, bounds);
                return;
            }
        }
    }
    if bounds.len() > first {
        volume.changed = 1;
        volume.edit_count = (bounds.len() - first) as u32;
    }
}

/// At distance factor t beyond a blocker b seen from emitter e, the
/// shadow is at b + t (b - e). Intersect the six half spaces with t>=0
/// before taking the swept bounds, including a penumbra for the whole source.
fn area_shadow([lo, hi]: [Vec3; 2], [a, b]: [Vec3; 2], [min, max]: [Vec3; 2]) -> Option<[Vec3; 2]> {
    let low = lo - b;
    let high = hi - a;
    let mut near = 0.0_f32;
    let mut far = f32::INFINITY;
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
    let lower = Vec3::select(low.cmplt(Vec3::ZERO), low * far, low * near);
    let upper = Vec3::select(high.cmpgt(Vec3::ZERO), high * far, high * near);
    Some([(lo + lower).max(min), (hi + upper).min(max)])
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
