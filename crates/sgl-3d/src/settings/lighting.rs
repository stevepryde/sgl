//! Quality choices for ambient light, fog, global illumination and shadows.
use super::RenderPreset;
use serde::{Deserialize, Serialize};

/// Current-frame diffuse visibility. Off by default; `Preset` opts into tier
/// scaling (`Low` on Low, `Medium` on Medium, `High` on High).
/// `Low` evaluates one visible receiver per 2×2 block at ≥16×16 with bilateral
/// reconstruction; `Medium`, `High`, and `Ultra` use horizontal-pair
/// checkerboard evaluation and upstream XeGTAO sample counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AmbientOcclusionQuality {
    /// Scales with `Settings::preset`: `Low` on Low, `Medium` on Medium, `High` on High.
    Preset,
    #[default]
    Off,
    Low,
    Medium,
    High,
    Ultra,
}
impl AmbientOcclusionQuality {
    /// The chosen AO quality (never `Preset`).
    pub fn resolve(self, preset: RenderPreset) -> Self {
        match self {
            Self::Preset => match preset {
                RenderPreset::Low => Self::Low,
                RenderPreset::Medium => Self::Medium,
                RenderPreset::High => Self::High,
            },
            other => other,
        }
    }
}

/// The resolution of the volumetric fog's froxel volume: Godot's
/// `volumetric_fog/volume_size` across the geometric mean of the frame's
/// sides, in square froxels, with its default `volume_depth` of 64 slices.
/// `Preset` selects `Low` on Low and Medium and `High` on High.
/// Higher resolves sharper light shafts and shadow edges in the fog at a
/// higher cost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FogQuality {
    /// Scales with `Settings::preset`: `Low` on Low and Medium, `High` on High.
    #[default]
    Preset,
    /// Godot's default: 64 froxels across, about 260,000 at 16:9.
    Low,
    /// 128 across, about a million at 16:9, as many as Unreal's and
    /// Frostbite's froxel grids hold at 1080p.
    High,
}

impl FogQuality {
    /// The chosen fog quality (never `Preset`).
    pub fn resolve(self, preset: RenderPreset) -> Self {
        match self {
            Self::Preset => match preset {
                RenderPreset::Low | RenderPreset::Medium => Self::Low,
                RenderPreset::High => Self::High,
            },
            other => other,
        }
    }

    /// Froxels across the geometric mean of the frame's sides, and depth
    /// slices. Requires a resolved tier (never `Preset`).
    pub(crate) fn volume(self) -> (u32, u32) {
        match self {
            Self::Low => (64, 64),
            Self::High => (128, 64),
            Self::Preset => unreachable!("FogQuality::Preset must be resolved before stage use"),
        }
    }
}

/// Dynamic diffuse GI from the scene's volumes of probes
/// (`Scene::set_dynamic_gi_volumes`), Wicked Engine's DDGI: the most rays
/// each probe traces a frame. `Preset` selects `Low` on Low and Medium and
/// `High` on High. A probe whose light has settled traces a few
/// whatever the tier; one whose light changes traces up to the most, and so
/// settles faster and with less noise at High, faster still at Ultra. Off
/// traces none, and surfaces take their indirect diffuse light as without a
/// volume. Without a volume nothing runs at any tier. At every tier but
/// Off, each camera pixel of a static opaque surface takes the volumes'
/// light once, after the G-buffer, at its own point and normal, rather than
/// at every fragment drawn (D-169).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DynamicGiQuality {
    /// Scales with `Settings::preset`: `Low` on Low and Medium, `High` on High.
    #[default]
    Preset,
    Off,
    /// Up to 128 rays a probe.
    Low,
    /// Up to 256 rays a probe, Wicked's default.
    High,
    /// Up to 512 rays a probe, and twice High's rays a frame: a probe's
    /// light settles with half the noise of High's for its rays. A lattice
    /// too large for the device to hold 512 rays a probe takes as many as
    /// it holds, never fewer than High's.
    Ultra,
}

impl DynamicGiQuality {
    /// The chosen dynamic GI quality (never `Preset`).
    pub fn resolve(self, preset: RenderPreset) -> Self {
        match self {
            Self::Preset => match preset {
                RenderPreset::Low | RenderPreset::Medium => Self::Low,
                RenderPreset::High => Self::High,
            },
            other => other,
        }
    }

    /// The most rays a probe traces a frame, while it runs. Requires a resolved
    /// tier (never `Preset`).
    pub(crate) const fn rays(self) -> Option<u32> {
        match self {
            Self::Off => None,
            Self::Low => Some(128),
            Self::High => Some(256),
            Self::Ultra => Some(crate::shading::dynamic_gi::MOST_RAYS),
            Self::Preset => {
                panic!("DynamicGiQuality::Preset must be resolved before stage use")
            }
        }
    }
}

/// The shadows' map sizes and the filter the camera's surfaces take them
/// with, as Godot's desktop and mobile project settings set them
/// (b130438: `directional_shadow/size`, `positional_shadow/atlas_size` and
/// both `soft_shadow_filter_quality` settings, and their `.mobile`
/// overrides). `Preset` selects `Low` on Low and `High` on Medium and High.
/// Probe captures and world-space ray hits keep Castaño's kernel, and the fog
/// its one tap, at either.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShadowQuality {
    /// Scales with `Settings::preset`: `Low` on Low, `High` on Medium and High.
    #[default]
    Preset,
    /// Godot's mobile defaults: 1024-texel cascades (its 2048 directional
    /// atlas holds four), a 2048-texel local-light atlas, and one hardware
    /// 2×2 comparison tap (its `Hard` filter).
    Low,
    /// Godot's desktop defaults: 2048-texel cascades (its 4096 atlas holds
    /// four; Bevy's `DirectionalLightShadowMap` default), a 4096-texel
    /// local-light atlas, and static Castaño 9-tap Gaussian PCF (or PCSS when
    /// `SoftShadows` resolves on).
    High,
}

impl ShadowQuality {
    /// The chosen shadow quality (never `Preset`).
    pub fn resolve(self, preset: RenderPreset) -> Self {
        match self {
            Self::Preset => match preset {
                RenderPreset::Low => Self::Low,
                RenderPreset::Medium | RenderPreset::High => Self::High,
            },
            other => other,
        }
    }

    /// Each directional shadow cascade's size in texels: a power of two, as
    /// the cascade fit's texel snapping needs. Requires a resolved tier.
    pub(crate) fn cascade_size(self) -> u32 {
        match self {
            Self::Low => 1024,
            Self::High => 2048,
            Self::Preset => unreachable!("ShadowQuality::Preset must be resolved before stage use"),
        }
    }

    /// The local-light shadow atlas's width and height in texels. Requires a
    /// resolved tier.
    pub(crate) fn atlas_size(self) -> u32 {
        match self {
            Self::Low => 2048,
            Self::High => 4096,
            Self::Preset => unreachable!("ShadowQuality::Preset must be resolved before stage use"),
        }
    }
}

/// Contact-hardening soft shadows: the camera's shadows from the maps stay
/// sharp where a caster meets its receiver and widen with the distance
/// between them, by `DirectionalLight::angular_diameter` and a point or spot
/// light's `radius`, as ray-traced shadows do. In effect only where the
/// camera takes `ShadowQuality::High` (frame-independent PCSS); elsewhere the
/// fixed filters stay. Probe captures, ray hits, the fog and rectangle lights
/// keep their filters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SoftShadows {
    /// On at `RenderPreset::High`, off at `RenderPreset::Low` and `RenderPreset::Medium`.
    #[default]
    Preset,
    Off,
    On,
}
impl SoftShadows {
    pub fn enabled(self, preset: RenderPreset) -> bool {
        match self {
            Self::Preset => preset == RenderPreset::High,
            Self::Off => false,
            Self::On => true,
        }
    }
}

/// How much the ray-traced shadows (`Settings::ray_traced_shadows`) are
/// denoised while they run; without them it has no effect. Every light that
/// holds one of the shadows' sixteen slots, the directional light and up to
/// fifteen local lights, is filtered with AMD's FidelityFX shadow
/// denoiser. High filters in three passes, as Wicked Engine does; Low in
/// two, whose soft shadows' edges are noisier, in motion most, for about
/// 0.5 ms a frame less for each four lights at 1920×1080 on an Apple M5.
/// A change keeps the shadows' history.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RayTracedShadowQuality {
    /// The preset's: Low on `RenderPreset::Low` and `RenderPreset::Medium`,
    /// High on `RenderPreset::High`.
    #[default]
    Preset,
    Low,
    High,
}
impl RayTracedShadowQuality {
    /// The chosen quality: Low or High.
    pub fn resolve(self, preset: RenderPreset) -> Self {
        match self {
            Self::Preset => match preset {
                RenderPreset::Low | RenderPreset::Medium => Self::Low,
                RenderPreset::High => Self::High,
            },
            other => other,
        }
    }
}

/// Screen-space contact shadows for the directional light with the
/// frame's cascades: how far toward the light each pixel of the camera's
/// opaque surfaces looks for a caster in the frame's depth, in render
/// pixels, so small casters the cascades miss (a chair leg, a kerb) shadow
/// what they stand on. Off by default and in no preset: while they run one
/// compute march runs between the opaque stage's depth parts and its lit pass.
/// They need a `perspective` camera
/// and give way to ray-traced shadows (`Settings::ray_traced_shadows`),
/// whose rays resolve contact already. The reach is in render pixels, so it
/// covers less of the scene at a higher scene resolution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContactShadows {
    #[default]
    Off,
    /// 63 pixels.
    Short,
    /// 127 pixels.
    Medium,
    /// 191 pixels.
    Long,
}

/// Resolution of direct light focused by [crate::WaterCaustics].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CausticsQuality {
    #[default]
    Off,
    Low,
    High,
}
