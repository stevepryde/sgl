//! Views and what they see. The main camera, each directional shadow
//! cascade, each local-light shadow face and each probe-capture face is a
//! `ViewData` with its own `ViewUniform`; its draw list holds its culled,
//! LOD-selected draws: GPU-built for the camera's opaque and masked surfaces
//! and the cascades (`draw_list::gpu`), CPU-built and instanced for the rest
//! (`DrawList`); `Clusters` the scene lights and decals that reach each part
//! of it, and `GeometryPipelines` the pipelines they draw with. `cascades` fits the directional shadow's cascades, and
//! `frame_uniform` builds the frame data every view of a frame shares,
//! including the cascades.
//!
//! The types stages share, which the renderer and its views own and lend
//! them, are
//! here too: the frame's context (`frame`), the effective configuration
//! (`effective`), the sizes and shared targets (`targets`), group 0
//! (`bindings`), DiligentFX's post-effect context (`post_fx`), the bind
//! group cache stages keep for their own passes (`cached_group`), the
//! passes a stage's run of compute dispatches takes (`compute_groups`), a
//! tracing stage's programs for each path its rays take (`trace_paths`),
//! and the slot and compiler of programs compiled ahead of a frame
//! (`compile`).
pub(crate) mod bindings;
pub(crate) mod cached_group;
pub(crate) mod capture;
pub(crate) mod cascades;
pub(crate) mod clusters;
pub(crate) mod compile;
pub(crate) mod compute_groups;
pub(crate) mod culling;
pub(crate) mod draw_list;
pub(crate) mod effective;
pub(crate) mod footprints;
pub(crate) mod frame;
pub(crate) mod history;
pub(crate) mod lod;
pub(crate) mod motion_tiles;
pub(crate) mod pipelines;
pub(crate) mod population;
pub(crate) mod post_fx;
#[cfg(feature = "diagnostics")]
pub(crate) mod ray_observation;
pub(crate) mod reflected_camera;
pub(crate) mod reflection_camera;
pub(crate) mod sequence;
pub(crate) mod sky_layer;
pub(crate) mod sprites;
pub(crate) mod targets;
pub(crate) mod trace_paths;

use crate::FrameInput;
use crate::content::lighting::{Backdrop, DirectionalLight, DirectionalShadow, FrameEnvironment};
use crate::scene::dynamic_gi::ProbePlacement;
use crate::shading::uniforms::{
    DIRECTIONAL_LIGHT_SHADOW, DirectionalLightUniform, FRAME_AMBIENT_FLOOR, FRAME_BACKDROP_COLOR,
    FRAME_BACKDROP_SKY, FRAME_DYNAMIC_GI, FRAME_FOG, FRAME_HARDWARE_SHADOW_FILTER,
    FRAME_SOFT_SHADOW_FILTER, FrameUniform, PrimarySunUniform, ShadowCascadeUniform,
    VIEW_PROBE_CAPTURE, ViewUniform,
};
use bytemuck::Zeroable;
use cascades::{Cascades, MAX_SHADOW_CASCADES};
use effective::ShadowFilter;
use glam::camera;
use glam::{Mat4, Vec3};

/// The near plane of local-light shadow faces, in metres.
pub(crate) const LOCAL_SHADOW_NEAR: f32 = 0.02;

/// Shared by shadow map placement and traced caster reach.
pub(crate) fn local_shadow_eligible(light: &crate::Light) -> bool {
    light.casts_shadow
        && light.shadow_opacity > crate::shading::lights::SHADOW_OPACITY_CUTOFF
        && light.range > LOCAL_SHADOW_NEAR
}
/// Each local-light shadow cube face's direction and up, in face order.
const LOCAL_SHADOW_FACES: [(Vec3, Vec3); 6] = [
    (Vec3::X, Vec3::NEG_Y),
    (Vec3::NEG_X, Vec3::NEG_Y),
    (Vec3::Y, Vec3::Z),
    (Vec3::NEG_Y, Vec3::NEG_Z),
    (Vec3::Z, Vec3::NEG_Y),
    (Vec3::NEG_Z, Vec3::NEG_Y),
];
/// Each probe-capture face's direction and up, in cube-face order.
const PROBE_FACES: [(Vec3, Vec3); 6] = [
    (Vec3::X, Vec3::Y),
    (Vec3::NEG_X, Vec3::Y),
    (Vec3::Y, Vec3::Z),
    (Vec3::NEG_Y, Vec3::NEG_Z),
    (Vec3::NEG_Z, Vec3::Y),
    (Vec3::Z, Vec3::Y),
];

/// All faces share the same projection and sampling footprint.
pub(crate) fn probe_camera(center: Vec3, face: u8) -> crate::Camera {
    let (direction, up) = PROBE_FACES[usize::from(face)];
    let projection = crate::perspective(std::f32::consts::FRAC_PI_2, 1., 0.1);
    let view = camera::rh::view::look_at_mat4(center, center + direction, up);
    crate::Camera {
        view,
        projection,
        eye: center,
    }
}

fn flag(on: bool, flag: u32) -> u32 {
    if on { flag } else { 0 }
}

/// `angular_diameter` clamped to 0..=π/2 (NaN as 0).
fn angular_diameter(angular_diameter: f32) -> f32 {
    if angular_diameter.is_nan() {
        0.
    } else {
        angular_diameter.clamp(0., std::f32::consts::FRAC_PI_2)
    }
}

/// The radius at unit distance of a disc spanning `angular_diameter`
/// radians, clamped to 0..=π/2 (NaN as 0).
fn disc_radius(diameter: f32) -> f32 {
    (angular_diameter(diameter) * 0.5).tan()
}

/// How `light` reaches a camera at `eye` through the air of `sky`: the
/// air's transmittance toward it from the camera's height as the sky's
/// transmittance table gives it (its Rust twin; for a centre below the
/// horizon, the horizon's), and the share of its disc the planet's horizon
/// leaves in sight (Bevy's `calculate_visible_sun_ratio`).
fn through_sky(sky: &crate::Sky, light: &DirectionalLight, eye: Vec3) -> (Vec3, f32) {
    use crate::shading::sky;
    let r = sky::camera_radius(sky, eye);
    let mu = (-light.direction.normalize()).y;
    let atmosphere = sky::SkyAtmosphereUniform::of(sky);
    (
        sky::transmittance(&atmosphere, r, mu),
        sky::visible_sun_ratio(r, mu, angular_diameter(light.angular_diameter)),
    )
}

/// Directional light `index` of `input` as it reaches a camera at `eye`,
/// unless it is absent, off or, under a procedural sky, wholly below the
/// horizon: the one resolver of the frame's directional lights, so
/// surfaces, shadows, the fog, probe captures, ray hits and the dynamic GI
/// volume take one light. Under a procedural sky (`FrameEnvironment::Sky`)
/// its colour is its colour above the air times the air's transmittance
/// toward it from the camera's height and the share of its disc above the
/// horizon (the architecture's Sky).
fn directional_light(input: &FrameInput, index: usize, eye: Vec3) -> Option<DirectionalLight> {
    let light = input.directional_lights[index].filter(DirectionalLight::is_on)?;
    let FrameEnvironment::Sky(sky) = &input.environment else {
        return Some(light);
    };
    let (transmittance, visible) = through_sky(sky, &light, eye);
    if visible <= 0. {
        return None;
    }
    let color = Vec3::from(light.color) * transmittance * visible;
    Some(DirectionalLight {
        color: color.to_array(),
        ..light
    })
}

/// The directional light that casts the frame's shadow for a camera at
/// `eye`, by its index in `FrameInput::directional_lights`, with its
/// shadow: the first light that reaches the camera (`directional_light`)
/// and has one.
pub(crate) fn directional_shadow(
    input: &FrameInput,
    eye: Vec3,
) -> Option<(usize, DirectionalShadow)> {
    (0..input.directional_lights.len()).find_map(|index| {
        directional_light(input, index, eye)?
            .shadow
            .map(|shadow| (index, shadow))
    })
}

/// The yaw `input`'s backdrop is turned by, `None` for a colour: a
/// procedural sky is not turned (its lights place it), so it is 0.
pub(crate) fn backdrop_yaw(input: &FrameInput) -> Option<f32> {
    match input.backdrop {
        Backdrop::Environment { yaw, .. } => Some(match input.environment {
            FrameEnvironment::Sky(_) => 0.,
            _ => yaw,
        }),
        Backdrop::Color(_) => None,
    }
}

/// The procedural sky's backdrop values for a camera at `eye` (`Frame`'s
/// `sky_camera_radius` and `sky_discs`): with no sky, zero. Each disc is its
/// light's colour times its illuminance times the air's transmittance
/// toward it over the disc's solid angle, times `Sky::sun_disc` (without
/// the share above the horizon, which the backdrop masks per pixel), and
/// its angular radius; black for a light that does not reach the camera.
fn sky_backdrop(input: &FrameInput, eye: Vec3) -> (f32, [[f32; 4]; 2]) {
    let FrameEnvironment::Sky(sky) = &input.environment else {
        return (0., [[0.; 4]; 2]);
    };
    let discs = std::array::from_fn(|index| {
        let Some(light) = input.directional_lights[index]
            .filter(|_| directional_light(input, index, eye).is_some())
        else {
            return [0.; 4];
        };
        let diameter = angular_diameter(light.angular_diameter);
        let solid_angle = crate::shading::sky::disc_solid_angle(diameter);
        if solid_angle <= 0. {
            return [0.; 4];
        }
        let (transmittance, _) = through_sky(sky, &light, eye);
        let radiance = Vec3::from(light.color) * light.illuminance * transmittance / solid_angle
            * sky.resolved().sun_disc;
        radiance.extend(diameter * 0.5).to_array()
    });
    (crate::shading::sky::camera_radius(sky, eye), discs)
}

/// The directional shadow of one frame's views: the light that casts it and
/// its cascades, the camera's filter, and the frames since history
/// restarted, which turn the temporal filter's noise.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FrameShadow {
    pub light: Option<usize>,
    pub cascades: Cascades,
    pub filter: ShadowFilter,
    pub frame_count: u32,
}

impl FrameShadow {
    /// The shadow `input`'s camera sees in cascades of `map_size` texels.
    /// Its surfaces take every shadow, local lights' too, with `filter`,
    /// whether or not a directional light casts one.
    pub fn camera(
        input: &FrameInput,
        map_size: u32,
        filter: ShadowFilter,
        frame_count: u32,
        origin: glam::DVec3,
        allow_outer_stabilization: bool,
    ) -> Self {
        let camera = input.camera;
        let stabilize_outer = allow_outer_stabilization && filter != ShadowFilter::Soft;
        let (light, cascades) = Self::fit(input, camera.eye, |direction, shadow| {
            Cascades::camera(
                camera.view,
                camera.projection,
                direction,
                shadow,
                map_size,
                origin,
                stabilize_outer,
            )
        })
        .map_or((None, Cascades::default()), |(light, cascades)| {
            (Some(light), cascades)
        });
        Self {
            light,
            cascades,
            filter,
            frame_count,
        }
    }

    /// The shadow of `input`'s light for a probe capture at `center`, in
    /// cascades of `map_size` texels, in the render frame of the scene's
    /// `origin`.
    pub fn capture(input: &FrameInput, center: Vec3, map_size: u32, origin: glam::DVec3) -> Self {
        Self::fit(input, center, |direction, shadow| {
            Cascades::capture(center, direction, shadow, map_size, origin)
        })
        .map_or_else(Self::default, |(light, cascades)| Self {
            light: Some(light),
            cascades,
            ..Self::default()
        })
    }

    /// The casting light for a camera at `eye`, by its index, and its
    /// cascades, fit by `fit` from its direction and shadow.
    fn fit(
        input: &FrameInput,
        eye: Vec3,
        fit: impl FnOnce(Vec3, &DirectionalShadow) -> Cascades,
    ) -> Option<(usize, Cascades)> {
        let (light, shadow) = directional_shadow(input, eye)?;
        let direction = input.directional_lights[light]?.direction;
        Some((light, fit(direction, &shadow)))
    }
}

/// Sanitized `FrameInput::ambient_floor` values ready for `FrameUniform`.
pub(super) struct PackedAmbientFloor {
    pub sky: [f32; 3],
    pub ground: [f32; 3],
    pub near: f32,
    pub far: f32,
    pub far_scale: f32,
    pub active: bool,
}

/// Sanitizes `floor` into `FrameUniform`'s pre-multiplied `irradiance / PI`
/// sky/ground colours, clamped distance range, far residual share, and
/// `FRAME_AMBIENT_FLOOR` activation flag.
pub(super) fn pack_ambient_floor(
    floor: crate::content::lighting::AmbientFloor,
) -> PackedAmbientFloor {
    let pos = |v: f32| if v.is_finite() && v > 0. { v } else { 0. };
    let scale = pos(floor.intensity) * std::f32::consts::FRAC_1_PI;
    let sky = floor.sky_color.map(|c| pos(pos(c) * scale));
    let ground = floor.ground_color.map(|c| pos(pos(c) * scale));
    let near = pos(floor.near_distance);
    let far = if floor.far_distance.is_finite() {
        floor.far_distance.max(near)
    } else {
        near
    };
    let far_scale = if floor.far_scale.is_finite() {
        floor.far_scale.clamp(0., 1.)
    } else {
        0.
    };
    let active = sky.into_iter().chain(ground).any(|c| c > 0.);
    PackedAmbientFloor {
        sky,
        ground,
        near,
        far,
        far_scale,
        active,
    }
}

/// Shared by the frame uniform and CPU shadow-ray reach.
pub(crate) fn shadow_softness(input: &FrameInput) -> f32 {
    if input.shadow_softness.is_finite() {
        input.shadow_softness.max(0.)
    } else {
        1.
    }
}

/// The view's first active directional light from the already-packed
/// `directional_lights` array resolved by `directional_light`: unit world-space
/// direction toward the light and linear RGB normal-incidence illuminance
/// (`color * illuminance`), or zeros when no active directional light reaches
/// the view.
fn primary_sun(directional_lights: &[DirectionalLightUniform; 2]) -> PrimarySunUniform {
    let Some(light) = directional_lights
        .iter()
        .find(|light| light.illuminance > 0.)
    else {
        return PrimarySunUniform::zeroed();
    };
    PrimarySunUniform {
        sun_dir: Vec3::from(light.direction_to_light)
            .normalize_or_zero()
            .to_array(),
        _pad0: 0.,
        sun_color: (Vec3::from(light.color) * light.illuminance).to_array(),
        _pad1: 0.,
    }
}

/// The frame data of `input` seen from `eye` with the directional
/// `shadow`. The `fog` argument describes the layout of
/// the frame's fog volume while it has one (its fog or its sky's aerial
/// perspective ran), from which draws then fog, and
/// `dynamic_gi` the dynamic GI cascades whose probes group 0 binds, which
/// then light the frame, none where they do not. Its directional lights are as they reach `eye`
/// (`directional_light`).
pub(crate) fn frame_uniform(
    input: &FrameInput,
    eye: Vec3,
    shadow: &FrameShadow,
    fog: Option<crate::shading::fog::FogLayout>,
    grid: Option<crate::LightGrid>,
    dynamic_gi: &crate::content::dynamic_gi::Cascades<ProbePlacement>,
) -> FrameUniform {
    let cascades = shadow.cascades.as_slice();
    let directional_lights = std::array::from_fn(|index| {
        directional_light(input, index, eye).map_or(DirectionalLightUniform::zeroed(), |light| {
            DirectionalLightUniform {
                direction_to_light: (-light.direction).to_array(),
                flags: flag(shadow.light == Some(index), DIRECTIONAL_LIGHT_SHADOW),
                color: light.color,
                illuminance: light.illuminance,
                // As `is_on` takes a light it cannot shine for none, a fog
                // energy the fog cannot scale by leaves it out of the fog.
                fog_energy: if light.fog_energy.is_finite() && light.fog_energy > 0. {
                    light.fog_energy
                } else {
                    0.
                },
                // A shadow opacity the blend cannot take draws no shadow.
                shadow_opacity: if light.shadow_opacity.is_finite() {
                    light.shadow_opacity.clamp(0., 1.)
                } else {
                    0.
                },
                disc_radius: disc_radius(light.angular_diameter),
                padding: 0.,
            }
        })
    });
    let primary_sun = primary_sun(&directional_lights);
    let shadow_cascades: [ShadowCascadeUniform; MAX_SHADOW_CASCADES] =
        std::array::from_fn(|index| {
            cascades
                .get(index)
                .map_or(ShadowCascadeUniform::zeroed(), |cascade| {
                    ShadowCascadeUniform {
                        clip_from_world: cascade.clip_from_world.to_cols_array_2d(),
                        texel_size: cascade.texel_size,
                        far_bound: cascade.far_bound,
                        padding: [0.; 2],
                    }
                })
        });
    let (backdrop_color, backdrop_brightness) = match input.backdrop {
        Backdrop::Environment { brightness, .. } => ([0.; 3], brightness),
        Backdrop::Color(color) => (color, 0.),
    };
    let backdrop_yaw = backdrop_yaw(input).unwrap_or(0.);
    let sky = matches!(input.environment, FrameEnvironment::Sky(_));
    // No yaw turns a procedural sky.
    let environment_yaw = |yaw: f32| if sky { 0. } else { yaw };
    let (sky_camera_radius, sky_discs) = sky_backdrop(input, eye);
    let hemisphere = input.hemisphere_light;
    let floor = pack_ambient_floor(input.ambient_floor);
    let mist = input.mist;
    FrameUniform {
        directional_lights,
        shadow_cascades,
        hemisphere_sky_color: hemisphere.sky_color,
        hemisphere_intensity: hemisphere.intensity,
        hemisphere_ground_color: hemisphere.ground_color,
        diffuse_environment_yaw: environment_yaw(input.diffuse_environment.yaw),
        backdrop_color,
        diffuse_environment_intensity: input.diffuse_environment.intensity,
        mist_thin_color: mist.thin_color,
        mist_opacity: mist.opacity,
        mist_dense_color: mist.dense_color,
        backdrop_yaw,
        mist_size: [mist.width, mist.height],
        mist_drift: mist.drift,
        backdrop_brightness,
        reflection_yaw: environment_yaw(input.reflection_environment.yaw),
        reflection_intensity: input.reflection_environment.intensity,
        elapsed_seconds: input.elapsed_seconds as f32,
        visibility_mask: input.visibility_mask,
        shadow_softness: shadow_softness(input),
        flags: flag(fog.is_some(), FRAME_FOG)
            | flag(
                matches!(input.backdrop, Backdrop::Color(_)),
                FRAME_BACKDROP_COLOR,
            )
            | flag(
                sky && matches!(input.backdrop, Backdrop::Environment { .. }),
                FRAME_BACKDROP_SKY,
            )
            | flag(
                shadow.filter == ShadowFilter::Soft,
                FRAME_SOFT_SHADOW_FILTER,
            )
            | flag(
                shadow.filter == ShadowFilter::Hardware,
                FRAME_HARDWARE_SHADOW_FILTER,
            )
            | flag(dynamic_gi[0].is_some(), FRAME_DYNAMIC_GI)
            | flag(floor.active, FRAME_AMBIENT_FLOOR),
        shadow_cascade_count: cascades.len() as u32,
        frame_count: shadow.frame_count,
        animation_phase: crate::shading::material::animation_phase(input.elapsed_seconds),
        padding_cascades: [0; 2],
        grid_origin: grid.map_or([0.; 3], |g| g.origin.to_array()),
        grid_step: grid.map_or(0., |g| g.step),
        grid_cell_size: grid.map_or([0.; 3], |g| g.cell_size.to_array()),
        grid_padding: 0,
        dynamic_gi_cascades: dynamic_gi.map(|placement| {
            placement.map_or(bytemuck::Zeroable::zeroed(), |placement| {
                placement.uniform()
            })
        }),
        dynamic_gi_cascade_count: dynamic_gi.iter().flatten().count() as u32,
        ambient_floor_far_scale: floor.far_scale,
        // A frame without history evaluates its motion at its own time.
        previous_elapsed_seconds: input.elapsed_seconds as f32,
        previous_animation_phase: crate::shading::material::animation_phase(input.elapsed_seconds),
        // Nor has its sky turned.
        previous_backdrop_yaw: backdrop_yaw,
        sky_camera_radius,
        padding_sky: [0; 2],
        ambient_floor_sky: floor.sky,
        ambient_floor_near: floor.near,
        ambient_floor_ground: floor.ground,
        ambient_floor_far: floor.far,
        sky_discs,
        primary_sun,
        fog: fog.unwrap_or_else(|| crate::shading::fog::FogLayout::new(None, false)),
    }
}

/// The jitter antialiasing applies to a view's raster projection: an NDC
/// offset, and the texture mip bias that goes with it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Jitter {
    pub ndc: [f32; 2],
    pub mip_bias: f32,
}

/// One view: the view data it renders and culls with. Each kind of view has
/// its constructor.
#[derive(Clone, Copy)]
pub(crate) struct ViewData {
    pub uniform: ViewUniform,
}

impl ViewData {
    /// The main camera, with the view data its frame uploaded.
    pub fn camera(uniform: ViewUniform) -> Self {
        Self { uniform }
    }

    /// Face `face` (0..6) of a static specular probe captured at `center`.
    /// Faces use right-handed views stored as a cube mirrored in world Z, so
    /// scene winding is unchanged; lookups flip Z back.
    pub fn probe_face(center: Vec3, face: u8) -> Self {
        let crate::Camera {
            view, projection, ..
        } = probe_camera(center, face);
        let view_projection = projection * view;
        Self {
            uniform: ViewUniform {
                view: view.to_cols_array_2d(),
                projection: projection.to_cols_array_2d(),
                view_projection: view_projection.to_cols_array_2d(),
                inverse_view_projection: view_projection.inverse().to_cols_array_2d(),
                stable_view_projection: view_projection.to_cols_array_2d(),
                previous_view_projection: view_projection.to_cols_array_2d(),
                eye: center.to_array(),
                mip_bias: 0.,
                jitter: [0.; 2],
                viewport: [0.; 2],
                flags: VIEW_PROBE_CAPTURE,
                padding: 0,
                output_size: [0.; 2],
            },
        }
    }

    /// A directional shadow cascade with reversed-Z orthographic
    /// `clip_from_world`: an identity view with the cascade's matrix as the
    /// projection.
    pub fn shadow_cascade(clip_from_world: Mat4) -> Self {
        let clip = clip_from_world.to_cols_array_2d();
        Self {
            uniform: ViewUniform {
                view: Mat4::IDENTITY.to_cols_array_2d(),
                projection: clip,
                view_projection: clip,
                ..ViewUniform::zeroed()
            },
        }
    }

    /// Face `face` (0..6) of the local-light shadow cube of a light at
    /// `position`, reaching `range` metres: a right-handed 90° view along
    /// the face's axis, reversed-Z out to the range.
    pub fn local_shadow_face(face: u8, position: Vec3, range: f32) -> Self {
        let (direction, up) = LOCAL_SHADOW_FACES[usize::from(face)];
        Self::local_shadow(position, direction, up, std::f32::consts::FRAC_PI_2, range)
    }

    /// The local-light shadow face of a spot light at `position` shining
    /// along unit `direction`, its cone `outer_angle` wide and reaching
    /// `range` metres: a view along its direction covering the cone, as
    /// Bevy's and Godot's spot shadows are, reversed-Z out to the range.
    pub fn spot_shadow(position: Vec3, direction: Vec3, outer_angle: f32, range: f32) -> Self {
        let up = if direction.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::X
        };
        Self::local_shadow(position, direction, up, 2. * outer_angle, range)
    }

    fn local_shadow(position: Vec3, direction: Vec3, up: Vec3, fov: f32, range: f32) -> Self {
        let projection = camera::rh::proj::directx::perspective(fov, 1., range, LOCAL_SHADOW_NEAR);
        let view = camera::rh::view::look_to_mat4(position, direction, up);
        Self {
            uniform: ViewUniform {
                view: view.to_cols_array_2d(),
                projection: projection.to_cols_array_2d(),
                view_projection: (projection * view).to_cols_array_2d(),
                eye: position.to_array(),
                ..ViewUniform::zeroed()
            },
        }
    }

    pub fn view_projection(&self) -> Mat4 {
        Mat4::from_cols_array_2d(&self.uniform.view_projection)
    }

    /// The clip volume an object at `pose` is rasterized against, with the
    /// view's jitter.
    pub fn frustum(&self, pose: Mat4) -> culling::Frustum {
        culling::Frustum::new(
            Mat4::from_cols_array_2d(&self.uniform.view),
            Mat4::from_cols_array_2d(&self.uniform.projection),
            pose,
            self.uniform.jitter,
        )
    }
}

/// One GPU-built view of a frame: its view data, the uniform buffer group 0
/// binds it from, and its draw list, with the CPU time its list took to
/// build (preparing it, and encoding its cull) and its passes since took to
/// record its draws, in milliseconds (diagnostics; zero without them).
pub(crate) struct ViewSlot {
    pub view: ViewData,
    pub buffer: wgpu::Buffer,
    pub list: draw_list::gpu::GpuList,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    build_ms: std::cell::Cell<f64>,
    encode_ms: std::cell::Cell<f64>,
}

impl ViewSlot {
    fn new(device: &wgpu::Device, label: &str) -> Self {
        let view = ViewData {
            uniform: ViewUniform::zeroed(),
        };
        Self {
            buffer: crate::scene::buffer(
                device,
                label,
                bytemuck::bytes_of(&view.uniform),
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            view,
            list: draw_list::gpu::GpuList::new(device),
            build_ms: std::cell::Cell::new(0.),
            encode_ms: std::cell::Cell::new(0.),
        }
    }

    /// After its list was prepared from `started`: the frame's build and
    /// recording start.
    pub fn built(&mut self, started: crate::counters::Moment) {
        self.build_ms.set(started.elapsed_ms());
        self.encode_ms.set(0.);
    }

    /// Adds the time since `started` to its list's build: the cull stage
    /// took it as it began encoding the list's cull.
    pub fn culled_since(&self, started: crate::counters::Moment) {
        self.build_ms
            .set(self.build_ms.get() + started.elapsed_ms());
    }

    /// Adds the time since `started` to its draws' recording: the caller
    /// took it at the start of a pass that draws its list and calls this
    /// once the pass has ended.
    pub fn recorded_since(&self, started: crate::counters::Moment) {
        self.encode_ms
            .set(self.encode_ms.get() + started.elapsed_ms());
    }

    /// The CPU time its list's last build took and its passes took to
    /// record its draws since.
    #[cfg(feature = "diagnostics")]
    pub fn cpu_ms(&self) -> crate::diagnostics::ViewTime {
        crate::diagnostics::ViewTime {
            build_ms: self.build_ms.get(),
            encode_ms: self.encode_ms.get(),
        }
    }

    /// Resets this slot's build and encode times to zero (for reused or
    /// unused cascade layers).
    pub fn clear_times(&mut self) {
        self.build_ms.set(0.);
        self.encode_ms.set(0.);
    }

    /// Sets this slot's view and uploads its uniform.
    pub fn set(&mut self, queue: &wgpu::Queue, view: ViewData) {
        self.view = view;
        crate::counters::write_buffer(queue, &self.buffer, 0, bytemuck::bytes_of(&view.uniform));
    }
}

/// What the current frame does for one directional shadow cascade layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum CascadeWork {
    /// Past `cascade_count` or no directional shadow readers.
    #[default]
    Unused,
    /// Existing depth layer is bit-for-bit valid for this frame; skip
    /// preparation, GPU culling, and rasterization.
    Reuse,
    /// Must cull and rasterize this frame.
    Draw,
}

/// The views of one frame and what each sees, built once per frame by the
/// prepare stage and read by every later stage: the camera and its
/// clusters, the light and decal lists of world-space ray hits and of the
/// dynamic GI probe rays' hits, the directional shadow's cascades and the
/// draw instances of every CPU-built list the frame draws.
pub(crate) struct FrameViews {
    pub camera: ViewSlot,
    /// The camera's blended surfaces, back to front; `camera.list` holds
    /// its opaque and masked ones.
    pub blended: draw_list::DrawList,
    /// The camera's sprite batches.
    pub sprites: sprites::SpriteList,
    /// The camera's instance footprints, while TAA or FSR runs and its
    /// frame continues its history (the register's M-23).
    pub footprints: footprints::FootprintList,
    /// The scene lights and decals that reach each of the camera's
    /// clusters.
    pub clusters: clusters::Clusters,
    /// The scene lights and decals world-space ray hits shade with.
    pub ray_lists: clusters::Clusters,
    /// The scene lights and decals the dynamic GI probe rays' hits shade
    /// with.
    pub volume_lists: clusters::Clusters,
    /// Each directional shadow cascade, nearest first; the frame uses the
    /// first `cascade_count`.
    pub cascades: [ViewSlot; MAX_SHADOW_CASCADES],
    pub cascade_count: usize,
    /// Per-layer work decision owned by `Directional` and consumed by
    /// prepare, cull, directional shadows and diagnostics.
    pub cascade_work: [CascadeWork; MAX_SHADOW_CASCADES],
    /// The camera as reflections and DiligentFX see it: its view and its
    /// projection with the frame's jitter.
    pub reflection_camera: reflection_camera::Camera,
    /// Every CPU-built draw list's instances this frame: the blended
    /// list's, the footprints' and the local-light shadow faces'.
    pub instances: draw_list::DrawInstances,
    /// A reflected view's reflector (the architecture's Frame, "Planar
    /// reflections"), which the renderer sets before prepare: none for any
    /// other view.
    pub reflected: Option<Reflected>,
    /// The planar reflectors the view shows in this frame, which the
    /// renderer sets before prepare: their surfaces' pictures move while
    /// their own motion stands still (the register's M-16).
    pub mirrors: Vec<crate::PlanarReflectorId>,
}

/// What makes a view the reflected view of a planar reflector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Reflected {
    /// The reflector, whose materials' surfaces the camera does not draw:
    /// they are the mirror its picture is seen in.
    pub reflector: crate::PlanarReflectorId,
    /// The oblique near plane, relaxed for displaced receivers.
    pub clip: glam::Vec4,
    /// Highest possible receiver above the mean plane, in metres.
    pub crest: f32,
    /// Its mean plane in world space (unit normal, d), where fog starts.
    pub plane: glam::Vec4,
}

impl FrameViews {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            camera: ViewSlot::new(device, "camera view"),
            blended: draw_list::DrawList::default(),
            sprites: Default::default(),
            footprints: Default::default(),
            clusters: clusters::Clusters::new(device, "camera clusters"),
            ray_lists: clusters::Clusters::new(device, "ray hit lights and decals"),
            volume_lists: clusters::Clusters::new(device, "dynamic GI probe hit lights and decals"),
            cascades: std::array::from_fn(|_| ViewSlot::new(device, "directional shadow cascade")),
            cascade_count: 0,
            cascade_work: [CascadeWork::Unused; MAX_SHADOW_CASCADES],
            reflection_camera: reflection_camera::Camera::new(Mat4::IDENTITY, Mat4::IDENTITY),
            instances: draw_list::DrawInstances::default(),
            reflected: None,
            mirrors: Vec::new(),
        }
    }
}

#[cfg(test)]
mod ambient_floor_tests;
#[cfg(test)]
mod sky_tests;
