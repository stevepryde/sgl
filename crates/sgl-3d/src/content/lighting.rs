//! The frame's lights and authored look, as the game describes them in
//! `FrameInput`: directional lights, the hemisphere fill, the environment
//! (a map or a procedural sky) with its lighting and backdrop, and the mist.
//! Metres, radians about +Y and linear RGB. Point and spot lights are scene
//! content (`Light`); SGL3D packs all of these into its frame data itself.
use super::identity::EnvironmentId;
use glam::Vec3;

/// Validated procedural sky shader and parameter bytes for a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkyLayer {
    pub(crate) id: super::identity::SkyLayerId,
    pub(crate) parameters: [u8; super::shader::SKY_LAYER_PARAMS_MAX_BYTES as usize],
}

/// What surrounds the frame: what its backdrop shows and its environment light comes from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum FrameEnvironment {
    /// No environment: black.
    #[default]
    None,
    /// One of the scene's environment maps; an ended identity is `None`.
    Map(EnvironmentId),
    /// A procedural sky lit by `FrameInput::directional_lights`.
    Sky(Sky),
}

/// A procedural, physically based sky (Hillaire 2020, as Bevy's atmosphere
/// ports it): the air of an Earth-like planet whose surface lies
/// `ground_height` below the camera, lit by the frame's directional lights,
/// whose `illuminance` and `color` are then their light above the air and
/// whose `angular_diameter` sizes their discs. SGL3D owns the model: the
/// planet's radii, the media's coefficients and profiles, the tables'
/// sizes and the sample counts. The game says what and how much: the
/// densities as scales of Earth's, the ground's albedo and the discs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sky {
    /// Optional procedural radiance over the atmosphere, made by `Scene::sky_layer`.
    pub layer: Option<SkyLayer>,
    /// World Y of the planet's surface below the camera, in the scene's render frame, metres.
    pub ground_height: f32,
    /// Density of the air's molecules (Rayleigh), as a scale of Earth's. Default 1.
    pub rayleigh: f32,
    /// Density of haze (Mie aerosols), as a scale of a clear Earth day's. Default 1.
    pub mie: f32,
    /// Density of ozone, as a scale of Earth's. Default 1.
    pub ozone: f32,
    /// Linear RGB albedo of the planet's ground, 0..=1. Default 0.3.
    pub ground_albedo: [f32; 3],
    /// Scales each directional light's disc in the backdrop; 0 draws none. Default 1.
    pub sun_disc: f32,
    /// How much air each metre of view distance counts as: 1 is the planet's, 0 no aerial
    /// perspective, above 1 hazier (a small world reads as a large one). Default 1.
    pub aerial_perspective: f32,
}

impl Default for Sky {
    /// Earth, as Wicked Engine and Hillaire's sample hold it: the ground at
    /// world Y 0, clear air of Earth's densities over ground of albedo 0.3,
    /// the lights' discs at their own size and radiance, and the air's aerial
    /// perspective at its own distance.
    fn default() -> Self {
        Self {
            layer: None,
            ground_height: 0.,
            rayleigh: 1.,
            mie: 1.,
            ozone: 1.,
            ground_albedo: [0.3; 3],
            sun_disc: 1.,
            aerial_perspective: 1.,
        }
    }
}

impl Sky {
    /// As the sky stage takes it: a negative or non-finite density, disc
    /// scale or aerial perspective is 0, each albedo channel is clamped to 0..=1 (NaN as 0), and
    /// a non-finite ground height is 0.
    pub(crate) fn resolved(&self) -> Self {
        let scale = |value: f32| {
            if value.is_finite() && value > 0. {
                value
            } else {
                0.
            }
        };
        let albedo = |value: f32| {
            if value.is_nan() {
                0.
            } else {
                value.clamp(0., 1.)
            }
        };
        Self {
            layer: self.layer,
            ground_height: if self.ground_height.is_finite() {
                self.ground_height
            } else {
                0.
            },
            rayleigh: scale(self.rayleigh),
            mie: scale(self.mie),
            ozone: scale(self.ozone),
            ground_albedo: self.ground_albedo.map(albedo),
            sun_disc: scale(self.sun_disc),
            aerial_perspective: scale(self.aerial_perspective),
        }
    }
}

/// A light at infinity, such as the sun or the moon (Bevy's
/// `DirectionalLight`, Godot's `DirectionalLight3D`, Filament's directional
/// light).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalLight {
    /// Where the light shines, from the light toward what it lights; any
    /// nonzero length. A zero or non-finite direction is no light.
    pub direction: Vec3,
    /// Linear RGB, nonnegative.
    pub color: [f32; 3],
    /// Illuminance at normal incidence (lux), on the scale of scene lights'
    /// candela; zero turns the light off.
    pub illuminance: f32,
    /// The light's shadow, `None` for none. One directional light has a
    /// shadow: the first that is on and has one.
    pub shadow: Option<DirectionalShadow>,
    /// Scales the light it scatters in the volumetric fog, nonnegative
    /// (Godot's `light_volumetric_fog_energy`): 1 is physical, 2 doubles
    /// it, and at most 0.001 (Godot's cutoff) leaves the light out of the
    /// fog, which then skips its attenuation and shadow lookup. Surfaces
    /// take the light alike whatever its value, and its shadow is still
    /// drawn for them. A negative or non-finite value leaves it out too.
    pub fog_energy: f32,
    /// How dark its shadow is, 0..=1 (Godot's `shadow_opacity`), on surfaces
    /// and in the volumetric fog alike: 1 hides all of its light behind its
    /// casters, 0.4 lets 0.6 of it through, and at most 0.001 (Godot's
    /// cutoff) draws no shadow and skips the lookup. Above 1 is 1; a
    /// negative or non-finite value draws none.
    pub shadow_opacity: f32,
    /// The angle the light's disc spans in the sky, in radians: the sun's,
    /// about 0.00925 (0.53°), is the default. Its specular highlights spread
    /// over the disc's reflection, so the sun on water shows a disc, and
    /// ray-traced shadows' and the dynamic GI volume's visibility rays each
    /// leave toward the light in a direction within the disc, so the shadow
    /// softens with the distance from its caster; 0 is a point's highlight
    /// and a hard shadow. Clamped to 0..=π/2 (NaN as 0).
    pub angular_diameter: f32,
}

impl DirectionalLight {
    /// The sun's angular diameter seen from the Earth, in radians (0.53°).
    pub const SUN_ANGULAR_DIAMETER: f32 = 0.53 * std::f32::consts::PI / 180.;
}

impl Default for DirectionalLight {
    /// Godot's `DirectionalLight3D` defaults: white, shining along -Z (as
    /// Godot's and Bevy's untransformed lights do), of π lux (its light
    /// energy of 1, which its renderer scales by π), with no shadow (at
    /// opacity 1 when it has one) and fog energy 1, and the sun's angular
    /// diameter. Set what differs and take the rest with
    /// `..Default::default()`.
    fn default() -> Self {
        Self {
            direction: Vec3::NEG_Z,
            color: [1.; 3],
            illuminance: std::f32::consts::PI,
            shadow: None,
            fog_energy: 1.,
            shadow_opacity: 1.,
            angular_diameter: Self::SUN_ANGULAR_DIAMETER,
        }
    }
}

/// A directional light's cascaded shadow, which SGL3D splits and fits from
/// the camera (Godot's `DirectionalLight3D` splits, Bevy's cascade fit).
/// The camera's view depth from its near plane to `distance` is split into
/// `cascades`, each a shadow map of the same size covering a farther and
/// larger part of the view, so texels near the camera are small. SGL3D
/// places the splits as Godot does by default: each cascade but the last
/// ends 0.1, 0.2 and 0.5 of the way from the near plane to `distance`, and
/// the last at `distance`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalShadow {
    /// The farthest view depth that is shadowed, in metres (Godot's
    /// `directional_shadow_max_distance`, Bevy's `maximum_distance`), at
    /// least 1 mm beyond the camera's near plane, as Godot keeps it, and at
    /// most 8192 m, the top of Godot's `directional_shadow_max_distance`
    /// range (NaN as 0). `DirectionalLight::shadow` as `None` casts
    /// no shadow.
    pub distance: f32,
    /// How many cascades split `distance`, 1 to 4; others are clamped.
    pub cascades: u32,
}

impl DirectionalShadow {
    /// Bevy's `CascadeShadowConfigBuilder` defaults (150 m and 4 cascades),
    /// as `Default::default()` returns them, for a `const` to build from:
    ///
    /// ```
    /// use sgl_3d::DirectionalShadow;
    /// const COURSE_SHADOW: DirectionalShadow = DirectionalShadow {
    ///     distance: 200.,
    ///     ..DirectionalShadow::DEFAULT
    /// };
    /// ```
    pub const DEFAULT: Self = Self {
        distance: 150.,
        cascades: 4,
    };
}

impl Default for DirectionalShadow {
    /// [`DirectionalShadow::DEFAULT`]. Set what differs and take the rest
    /// with `..Default::default()`.
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl DirectionalLight {
    /// The light reaches anything: positive illuminance and a direction
    /// that normalises. A light that is off is packed as no light and casts
    /// no shadow.
    pub(crate) fn is_on(&self) -> bool {
        self.illuminance > 0. && self.direction.try_normalize().is_some()
    }
}

/// A sky and ground fill (Three.js's `HemisphereLight`): a surface facing
/// straight up receives `sky_color` and one facing straight down
/// `ground_color`, blended by the normal's height, times `intensity`, as
/// irradiance on the directional lights' scale. It lights diffuse surfaces
/// only.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HemisphereLight {
    /// Linear RGB, nonnegative.
    pub sky_color: [f32; 3],
    /// Linear RGB, nonnegative.
    pub ground_color: [f32; 3],
    /// Nonnegative; zero turns the fill off.
    pub intensity: f32,
}

/// Viewer-distance-attenuated perceptual ambient fill for sky-occluded
/// interiors (`FrameInput::ambient_floor`): a sky/ground hemisphere fill on
/// `HemisphereLight`'s irradiance scale, weighted by `saturate(1 - sky_visibility)`
/// and attenuated smoothly from `1` at and within `near_distance` down to
/// `far_scale` at and beyond `far_distance`. Applied solely in camera views
/// (excluded from DDGI probe ray hits and static reflection probe captures).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmbientFloor {
    /// Linear RGB for upward-facing surfaces (`N.y = +1`), nonnegative.
    pub sky_color: [f32; 3],
    /// Linear RGB for downward-facing surfaces (`N.y = -1`), nonnegative.
    pub ground_color: [f32; 3],
    /// Nonnegative irradiance scale on the directional lights' scale (`0.` by default, turning the fill off).
    pub intensity: f32,
    /// Camera distance in metres within which the fill applies at full `intensity`.
    pub near_distance: f32,
    /// Camera distance in metres at and beyond which the fill reaches `far_scale * intensity`.
    pub far_distance: f32,
    /// Residual share (`0.0..=1.0`) retained at and beyond `far_distance`.
    pub far_scale: f32,
}

impl AmbientFloor {
    /// Off by default (`intensity: 0.`), attenuating from `0` to `32` m down to `0.`.
    pub const DEFAULT: Self = Self {
        sky_color: [0.; 3],
        ground_color: [0.; 3],
        intensity: 0.,
        near_distance: 0.,
        far_distance: 32.,
        far_scale: 0.,
    };
}

impl Default for AmbientFloor {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The frame environment's map turned about +Y and scaled where it lights
/// one lobe: `FrameInput::diffuse_environment` or `reflection_environment`.
/// No yaw turns a procedural sky, which its lights place.
/// Bevy's `EnvironmentMapLight` and Filament's `IndirectLight` carry the same
/// rotation and intensity but scale diffuse and specular together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnvironmentLight {
    /// Radians about +Y.
    pub yaw: f32,
    /// Nonnegative scale of the map's radiance.
    pub intensity: f32,
}

impl Default for EnvironmentLight {
    /// The map unturned at its own radiance (yaw 0, intensity 1), as
    /// Three.js r185's `Scene.environmentRotation` and
    /// `environmentIntensity`.
    fn default() -> Self {
        Self {
            yaw: 0.,
            intensity: 1.,
        }
    }
}

/// What the camera sees where no surface is (Godot's background mode,
/// Filament's `Skybox`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Backdrop {
    /// The frame environment's panorama (Bevy's `Skybox`), turned `yaw`
    /// radians about +Y, its radiance scaled by `brightness`; or its
    /// procedural sky, scaled by `brightness`, which `yaw` does not turn.
    Environment { yaw: f32, brightness: f32 },
    /// One linear RGB colour.
    Color([f32; 3]),
}

/// The look of the mist billboards at the scene's mist positions
/// (`Scene::update_mist`), shaded by animated noise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mist {
    /// Linear RGB where the noise is thin.
    pub thin_color: [f32; 3],
    /// Linear RGB where the noise is dense.
    pub dense_color: [f32; 3],
    /// The densest noise's opacity, 0..=1; zero hides the mist.
    pub opacity: f32,
    /// Each billboard's width in metres.
    pub width: f32,
    /// Each billboard's height in metres.
    pub height: f32,
    /// How fast and which way the noise moves across each billboard, in
    /// billboard widths per second rightward and heights per second upward
    /// on screen.
    pub drift: [f32; 2],
}

impl Default for Mist {
    /// Hidden: black, opacity 0, on 1 m square billboards, drifting slowly
    /// up and to the left. Set the colours and opacity to show it.
    fn default() -> Self {
        Self {
            thin_color: [0.; 3],
            dense_color: [0.; 3],
            opacity: 0.,
            width: 1.,
            height: 1.,
            // SGL3D's own, from Hyperdrive: its noise, 7 by 3 cells across
            // a billboard (mist.wgsl), moved -0.025 and 0.035 cells a second.
            drift: [-0.025 / 7., 0.035 / 3.],
        }
    }
}
