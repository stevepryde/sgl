//! The union of the frame's actual tracing views and local shadow sources.
use super::{
    Effective, FrameInput, HardwareRayTracing, Mat4, Prepare, Scene, Vec3, ViewVolume,
    WorldSpaceReflections, reflection_camera,
};

// Conservative Euclidean bound on `traced_ray_origin`
// (`scene_offset_ray_origin(p, n, 3./65536., 3.*256.)`) for any receiver
// within `range` of `position`. Since the origin offset is applied after
// computing `t_max` toward the light sample, both segment endpoints stay
// within `range.max(radius) + shadow_origin_margin(position, range)`.
pub(crate) fn shadow_origin_margin(position: Vec3, range: f32) -> f32 {
    const ORIGIN: f32 = 1. / 16.;
    const F_SCALE: f32 = 3. / 65536.;
    const I_SCALE: u32 = 3 * 256;
    let bound = position.abs() + Vec3::splat(range.max(0.));
    let axis = |m: f32| {
        if !m.is_finite() {
            return 0.;
        }
        let clamped = m.max(ORIGIN);
        let step = f32::from_bits(clamped.to_bits().saturating_add(I_SCALE)) - clamped;
        step.max(F_SCALE)
    };
    Vec3::new(axis(bound.x), axis(bound.y), axis(bound.z)).length()
}

#[derive(Default)]
pub(crate) struct Reach {
    ray_views: Vec<crate::view::culling::Frustum>,
    ray_lights: Vec<(Vec3, f32)>,
    gi: bool,
    portable_traces: bool,
    portable_unbounded: bool,
    hardware_requested: bool,
    hardware_unbounded: bool,
    sun: bool,
}
impl Reach {
    fn reaches(
        &self,
        bounds: [Vec3; 2],
        caster: bool,
        hardware: bool,
        mobility: crate::Mobility,
    ) -> bool {
        if self.gi && mobility.contributes_to_gi() {
            return true;
        }
        if hardware {
            self.hardware_unbounded
                || (self.sun && caster)
                || self
                    .ray_lights
                    .iter()
                    .any(|&light| crate::view::population::within(bounds, light))
                || self.ray_views.iter().any(|f| {
                    f.reaches(crate::scene::static_edits::grown(
                        bounds,
                        reflection_camera::RANGE,
                    ))
                })
        } else {
            self.portable_traces
                && (self.portable_unbounded
                    || self.ray_views.iter().any(|f| {
                        f.reaches(crate::scene::static_edits::grown(
                            bounds,
                            reflection_camera::RANGE,
                        ))
                    }))
        }
    }

    /// A hybrid ray starts anywhere in a receiver frustum. Direct rays and
    /// visibility to a sun (including from a GI hit) have no finite bound.
    pub fn displacements<'a>(
        &mut self,
        gpu: (&wgpu::Device, &wgpu::Queue),
        scene: &mut Scene,
        primary: &FrameInput,
        traced: bool,
        views: impl Iterator<Item = (Effective, &'a FrameInput, [u32; 2])>,
    ) {
        self.ray_views.clear();
        self.ray_lights.clear();
        self.gi = false;
        self.portable_traces = false;
        self.portable_unbounded = false;
        self.hardware_requested = false;
        self.hardware_unbounded = false;
        self.sun = false;
        if traced {
            for (effective, input, size) in views {
                if !Prepare::traces(scene, &effective) {
                    continue;
                }
                let hw_req = matches!(effective.hardware_ray_tracing, HardwareRayTracing::On(_));
                self.hardware_requested |= hw_req;
                let gi = effective.dynamic_gi.is_some() && scene.dynamic_gi[0].is_some();
                let world = effective.world_space != WorldSpaceReflections::Off;
                self.portable_traces |= gi || world;
                self.gi |= gi;
                let portable_unbounded = effective.world_space == WorldSpaceReflections::All
                    && effective.screen_space.is_none();
                let hardware_direct = hw_req
                    && !effective.receivers
                    && effective.world_space == WorldSpaceReflections::All;
                self.portable_unbounded |= portable_unbounded;
                self.hardware_unbounded |= portable_unbounded || hardware_direct;
                if self.portable_unbounded {
                    break;
                }
                let camera = input.camera;
                if effective.ray_traced_shadows && hw_req {
                    self.sun |= crate::view::directional_shadow(input, camera.eye)
                        .and_then(|(i, _)| input.directional_lights[i])
                        .is_some_and(|l| {
                            l.shadow_opacity.is_finite()
                                && l.shadow_opacity > crate::shading::lights::SHADOW_OPACITY_CUTOFF
                        });
                    if effective.local_lights {
                        let volume = ViewVolume::new(camera.projection * camera.view);
                        for (_, light) in scene.lights.on() {
                            if crate::view::local_shadow_eligible(light) && volume.reaches(light) {
                                // A sampled source can extend beyond its attenuation radius,
                                // and `traced_ray_origin` shifts the ray after `t_max` is computed.
                                let radius = match light.shape {
                                    crate::LightShape::Point { radius }
                                    | crate::LightShape::Spot { radius, .. } => {
                                        radius * crate::view::shadow_softness(input)
                                    }
                                    crate::LightShape::Rect { width, height, .. } => {
                                        width.hypot(height) * 0.5
                                    }
                                };
                                let margin = shadow_origin_margin(light.position, light.range);
                                self.ray_lights
                                    .push((light.position, light.range.max(radius) + margin));
                            }
                        }
                    }
                }
                if !world {
                    continue;
                }
                let widen = crate::view::culling::widening(size);
                let projection = Mat4::from_scale(widen.extend(1.)) * camera.projection;
                self.ray_views.push(crate::view::culling::Frustum::new(
                    camera.view,
                    projection,
                    Mat4::IDENTITY,
                    [0.; 2],
                ));
            }
        }
        let hardware = self.hardware_requested;
        scene.prepare_displacements(
            gpu.0,
            gpu.1,
            primary.visibility_mask,
            primary.elapsed_seconds,
            traced,
            |bounds, caster, mobility| self.reaches(bounds, caster, hardware, mobility),
        );
    }

    /// Narrow reach after a requested hardware TLAS build falls back to portable.
    pub fn narrow_for_portable(&self, scene: &mut Scene) {
        if !self.hardware_requested {
            return;
        }
        scene.narrow_displacements(self.portable_traces, |bounds, caster, mobility| {
            self.reaches(bounds, caster, false, mobility)
        });
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn shadow_origin_margin_includes_offset_blocker() {
        let light = Vec3::new(1100., 0., -3.);
        let range: f32 = 2.;
        let radius: f32 = 1. * 4.;
        let reach = range.max(radius) + shadow_origin_margin(light, range);
        let blocker = Vec3::new(1104.02, 0.02255, -3.01);
        assert!(
            crate::view::population::within([blocker, blocker], (light, reach)),
            "reach {reach} must include offset blocker at distance {}",
            blocker.distance(light)
        );
    }
}
