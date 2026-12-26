//! Stylized water surface appearance and built-in presets for [`crate::WaterMedium`].
//!
//! Adapted from the MIT-licensed Wobble FX Stylized Water breakdown
//! (`https://github.com/dxu/wobble-fx`, revision `2b83681`, `stylized-water/docs/looks.mjs`
//! and `settings.mjs`). Colours are linear RGB; all stylized controls default to neutral/off
//! so realistic water renders identically unless opted into.
use super::srgb::to_linear;
use glam::Vec3;

/// Built-in water style presets adapted from Wobble FX (`looks.mjs`) to SGL's
/// linear HDR rendering conventions.
///
/// Screen-space post-processing effects (pixelation, palette dithering, full-scene
/// outlines) belong in post-processing / HDR effects rather than inside the water pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WaterPreset {
    /// Physical refraction, absorption, reflections, and underwater optics with all
    /// stylized surface overlays disabled.
    #[default]
    Realistic,
    /// Flat cartoon blue ("Wind Waker") with no reflections and hard-cutout white
    /// surface caustics over a darker parallax foam layer.
    CelShaded,
    /// Japanese woodblock print: stepped depth bands, Prussian blues, no reflections,
    /// and tapered inked contour lines with parchment highlights across waves.
    UkiyoE,
    /// Night water where steep ripples and foam glow electric blue and break into
    /// twinkling bioluminescent sparks.
    Bioluminescent,
    /// Zero-jitter surface caustics aligned into a glowing magenta grid over deep
    /// violet with cyan emissive ripples and boosted reflections.
    Synthwave,
    /// Dark bumpy basalt rock plates floating on slow molten magma, split by glowing
    /// jagged orange-gold caustic cracks and emissive ripples.
    Lava,
    /// Frozen still water (`flow_speed = 0`) with razor-sharp jagged cracks,
    /// parallax crack walls, faceted ice plates, and windblown snow cover.
    Ice,
    /// Murky dark-olive water under discrete floating duckweed pieces that part
    /// around wakes and steep ripples.
    Swamp,
}

impl WaterPreset {
    /// Every built-in preset in declaration order.
    pub const ALL: [Self; 8] = [
        Self::Realistic,
        Self::CelShaded,
        Self::UkiyoE,
        Self::Bioluminescent,
        Self::Synthwave,
        Self::Lava,
        Self::Ice,
        Self::Swamp,
    ];

    /// Suggested `(extinction, in_scattering)` pair for [`crate::WaterMedium`],
    /// in per-metre RGB extinction and linear RGB asymptotic radiance.
    #[must_use]
    pub fn optics(self) -> (Vec3, Vec3) {
        let base_ext = Vec3::new(0.4, 0.16, 0.1);
        match self {
            Self::Realistic => (base_ext, Vec3::new(0.01, 0.08, 0.11)),
            Self::CelShaded => (base_ext, Vec3::from_array(hex(0x1467d8))),
            Self::UkiyoE => (base_ext * 2.6, Vec3::from_array(hex(0x12386e))),
            Self::Bioluminescent => (base_ext * 1.4, Vec3::from_array(hex(0x031a30))),
            Self::Synthwave => (base_ext, Vec3::from_array(hex(0x0a0322))),
            Self::Lava => (base_ext * 3.0, Vec3::from_array(hex(0x3a0c03))),
            Self::Ice => (base_ext * 2.8, Vec3::from_array(hex(0x04202c))),
            Self::Swamp => (base_ext * 4.8, Vec3::from_array(hex(0x12160a))),
        }
    }

    /// Surface style parameters matching this preset.
    #[must_use]
    pub fn style(self) -> WaterStyle {
        WaterStyle::from_preset(self)
    }
}

/// Procedural stylized surface controls on [`crate::WaterMedium`].
///
/// The five primary stylized knobs are:
/// - [`Self::surface_caustics`]: lifts procedural Voronoi caustics onto the water surface.
/// - [`Self::caustic_jitter`]: controls organic (`0.382`) vs regular grid (`0.0`) cell placement.
/// - [`Self::contour_lines`]: draws height-stepped inked contour stripes across waves.
/// - [`Self::emission`]: emissive HDR glow weighted by steep wave slopes/ripples.
/// - [`Self::floating_cover`]: procedural surface crust, snow, or discrete floating duckweed.
///
/// Rule of thumb: dial realistic cues ([`Self::transmission`], [`Self::reflection_strength`])
/// down before raising stylized knobs when authoring graphic looks.
///
/// [`Default::default()`] matches [`WaterPreset::Realistic`]: all stylized overlays are off
/// and existing realistic `WaterMedium` rendering is bit-for-bit unchanged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterStyle {
    // ---- Realistic balance ----
    /// Share of the refracted/absorbed underwater view that shows through (`0..=1`).
    /// Zero replaces the water body with [`Self::surface_color`].
    pub transmission: f32,
    /// Linear RGB flat water surface colour used as [`Self::transmission`] approaches zero.
    pub surface_color: [f32; 3],
    /// Multiplier on Fresnel planar, screen-space, and environment reflections (`>= 0`).
    /// Set to `0.0` for flat graphic looks (cel-shaded, ukiyo-e, lava).
    pub reflection_strength: f32,
    /// Depth quantization step in metres (`>= 0`). Zero keeps smooth Beer-Lambert absorption;
    /// positive values cut absorption depth into flat bands (e.g. `0.24` for ukiyo-e).
    pub depth_bands: f32,
    /// Animation speed multiplier for procedural stylized patterns (`>= 0`). Zero freezes them
    /// (e.g. frozen ice).
    pub flow_speed: f32,
    /// Linear RGB tint applied to wave/breaker foam and contour edge highlights.
    pub foam_color: [f32; 3],
    /// Additive emissive glow on wave foam (`>= 0`, e.g. bioluminescent/synthwave/lava).
    pub foam_emission: f32,
    /// Blends soft foam (`0.0`) to hard graphic cutout foam (`1.0`).
    pub foam_cutout: f32,

    // ---- Surface caustics & cell jitter ----
    /// Lifts Voronoi caustics onto the water surface (`0..=1`, default `0.0`).
    pub surface_caustics: f32,
    /// Organic vs grid-aligned Voronoi cell placement (`0..=0.5`, default `0.382`).
    /// Set to `0.0` for a regular synthwave grid riding every wave.
    pub caustic_jitter: f32,
    /// Linear RGB primary colour of surface caustic lines.
    pub caustic_color: [f32; 3],
    /// Linear RGB core colour where intense surface caustic lines peak.
    pub caustic_core_color: [f32; 3],
    /// Brightness multiplier of surface caustic lines (`>= 0`).
    pub caustic_strength: f32,
    /// Spatial density of caustic cells per metre (`> 0`).
    pub caustic_scale: f32,
    /// Sharpness of caustic lines (`> 0`); higher values produce thinner lines.
    pub caustic_sharpness: f32,
    /// Soft halo brightness around caustic lines (`>= 0`).
    pub caustic_glow: f32,
    /// Falloff rate of the caustic halo (`> 0`).
    pub caustic_spread: f32,
    /// Curvature/meander applied to caustic coordinates (`>= 0`; `0.0` keeps straight grids).
    pub caustic_warp: f32,
    /// High-frequency jagged crack distortion (`0..=1`, e.g. lava and ice cracks).
    pub caustic_roughness: f32,
    /// Rotation of the caustic pattern in degrees (`-180..=180`).
    pub caustic_turn_degrees: f32,
    /// Uniform baseline brightness shared by all caustic lines (`>= 0`).
    pub caustic_base: f32,
    /// Noise-modulated patchy variation across caustic lines (`>= 0`).
    pub caustic_patches: f32,
    /// Secondary finer crack network layered over primary caustics (`0..=1`).
    pub caustic_fine: f32,
    /// Blends smooth caustic glow (`0.0`) to hard flat graphic cutout (`1.0`).
    pub caustic_cutout: f32,
    /// Parallax-shifted second caustic layer below the water surface (`0..=1`).
    pub caustic_under: f32,
    /// Parallax vertical crack walls descending below the surface (`0..=1`, e.g. ice).
    pub caustic_walls: f32,
    /// Parallax depth in metres for [`Self::caustic_under`] and [`Self::caustic_walls`] (`>= 0`).
    pub caustic_under_depth: f32,
    /// Linear RGB colour for the second layer and ice crack walls.
    pub caustic_under_color: [f32; 3],
    /// Per-cell Voronoi faceting and slight normal tilt (`0..=1`, e.g. lava & ice plates).
    pub cell_plates: f32,

    // ---- Contour lines ----
    /// Height-stepped inked contour stripes across waves (`0..=1`, default `0.0`).
    pub contour_lines: f32,
    /// Linear RGB colour of contour stripes.
    pub contour_color: [f32; 3],
    /// Vertical height spacing between contour lines in metres (`> 0`).
    pub contour_step: f32,
    /// Calligraphic swelling/tapering along contour lines (`0..=1`).
    pub contour_taper: f32,
    /// Paints the lit edge of each contour stripe in [`Self::foam_color`] (`0..=1`).
    pub contour_highlight: f32,

    // ---- Slope-weighted emission & ripple paint ----
    /// Emissive HDR glow weighted by steep wave slopes/ripples (`>= 0`, default `0.0`).
    pub emission: f32,
    /// Linear RGB colour of slope-weighted emission and ripple paint.
    pub emission_color: [f32; 3],
    /// Solid non-emissive paint opacity on steep ripples (`0..=1`, default `0.0`).
    pub ripple_paint: f32,
    /// Edge softness of slope-weighted ripples (`> 0`; small values give crisp cartoon edges).
    pub ripple_softness: f32,
    /// Slope threshold shift (`-1..=1`): positive lights gentle ripples too; negative keeps
    /// only the steepest crests.
    pub ripple_reach: f32,
    /// Breaks slope glow and foam into blinking bioluminescent point sparks (`0..=1`).
    pub ripple_sparkle: f32,

    // ---- Floating cover ----
    /// Coverage of procedural floating surface crust, snow, or duckweed (`0..=1`, default `0.0`).
    pub floating_cover: f32,
    /// Linear RGB base colour of the floating cover.
    pub cover_color: [f32; 3],
    /// Spatial scale of cover patches (`> 0`; higher values make smaller patches).
    pub cover_scale: f32,
    /// Surface bump/relief roughness of the cover under light (`>= 0`).
    pub cover_roughness: f32,
    /// Stretches cover patches along wind direction (`0..=1`, e.g. windblown snow on ice).
    pub cover_stretch: f32,
    /// Breaks cover into discrete floating pieces (`0..=1`, e.g. swamp duckweed leaves).
    pub cover_pieces: f32,
    /// How strongly surface caustics split the cover apart (`0..=1`; `1.0` for lava cracks,
    /// `0.0` for snow sitting over ice cracks).
    pub cover_split: f32,
    /// Grazing Fresnel environment sheen on the floating cover (`>= 0`, e.g. basalt rock).
    pub cover_sheen: f32,
}

impl Default for WaterStyle {
    /// Neutral realistic defaults: every stylized overlay is off and existing realistic
    /// water renders identically.
    fn default() -> Self {
        Self::realistic()
    }
}

impl WaterStyle {
    /// Build a style from a built-in [`WaterPreset`].
    #[must_use]
    pub fn from_preset(preset: WaterPreset) -> Self {
        match preset {
            WaterPreset::Realistic => Self::realistic(),
            WaterPreset::CelShaded => Self::cel_shaded(),
            WaterPreset::UkiyoE => Self::ukiyo_e(),
            WaterPreset::Bioluminescent => Self::bioluminescent(),
            WaterPreset::Synthwave => Self::synthwave(),
            WaterPreset::Lava => Self::lava(),
            WaterPreset::Ice => Self::ice(),
            WaterPreset::Swamp => Self::swamp(),
        }
    }

    /// Neutral realistic water: all stylized controls off (`Default::default()`).
    #[must_use]
    pub fn realistic() -> Self {
        Self {
            transmission: 1.0,
            surface_color: hex(0x087fae),
            reflection_strength: 1.0,
            depth_bands: 0.0,
            flow_speed: 1.0,
            foam_color: [1.0; 3],
            foam_emission: 0.0,
            foam_cutout: 0.0,

            surface_caustics: 0.0,
            caustic_jitter: 0.382,
            caustic_color: hex(0xb1f2e4),
            caustic_core_color: [1.0; 3],
            caustic_strength: 1.0,
            caustic_scale: 2.86,
            caustic_sharpness: 24.0,
            caustic_glow: 0.36,
            caustic_spread: 6.0,
            caustic_warp: 1.0,
            caustic_roughness: 0.0,
            caustic_turn_degrees: 0.0,
            caustic_base: 0.32,
            caustic_patches: 0.9,
            caustic_fine: 0.0,
            caustic_cutout: 0.0,
            caustic_under: 0.0,
            caustic_walls: 0.0,
            caustic_under_depth: 0.1,
            caustic_under_color: hex(0x0b3f8f),
            cell_plates: 0.0,

            contour_lines: 0.0,
            contour_color: hex(0x7fb0c9),
            contour_step: 0.05,
            contour_taper: 0.0,
            contour_highlight: 0.0,

            emission: 0.0,
            emission_color: [1.0; 3],
            ripple_paint: 0.0,
            ripple_softness: 0.4,
            ripple_reach: 0.0,
            ripple_sparkle: 0.0,

            floating_cover: 0.0,
            cover_color: hex(0x6b6f6a),
            cover_scale: 2.0,
            cover_roughness: 0.5,
            cover_stretch: 0.0,
            cover_pieces: 0.0,
            cover_split: 1.0,
            cover_sheen: 0.0,
        }
    }

    /// Flat cel-shaded cartoon sea ("Wind Waker" look): no reflections, opaque vibrant blue,
    /// and crisp white surface caustics over a darker parallax foam layer.
    #[must_use]
    pub fn cel_shaded() -> Self {
        Self {
            transmission: 0.0,
            surface_color: hex(0x1467d8),
            reflection_strength: 0.0,
            foam_color: hex(0xf6fcff),
            foam_cutout: 1.0,

            surface_caustics: 1.0,
            caustic_cutout: 1.0,
            caustic_strength: 3.2,
            caustic_sharpness: 25.0,
            caustic_glow: 0.0,
            caustic_base: 0.0,
            caustic_patches: 1.15,
            caustic_scale: 1.55,
            caustic_warp: 3.4,
            caustic_jitter: 0.44,
            caustic_color: hex(0xf6fcff),
            caustic_under: 1.0,
            caustic_under_depth: 0.16,
            caustic_under_color: hex(0x0d4fb8),

            ripple_paint: 1.0,
            emission_color: hex(0xf6fcff),
            ripple_softness: 0.03,
            ripple_reach: -0.6,
            ..Self::realistic()
        }
    }

    /// Japanese woodblock print look: stepped Prussian blue depth bands, no reflections,
    /// and tapered inked contour lines with parchment highlight edges.
    #[must_use]
    pub fn ukiyo_e() -> Self {
        Self {
            reflection_strength: 0.0,
            depth_bands: 0.24,
            foam_color: hex(0xf7edd3),
            foam_cutout: 1.0,

            caustic_strength: 0.0,

            contour_lines: 1.0,
            contour_color: hex(0x6f9fc0),
            contour_taper: 1.0,
            contour_highlight: 1.0,

            ripple_paint: 1.0,
            emission_color: hex(0xf7edd3),
            ripple_softness: 0.03,
            ripple_reach: -0.6,
            ..Self::realistic()
        }
    }

    /// Dark night water where steep ripples and foam glow electric blue and break into
    /// twinkling bioluminescent sparks.
    #[must_use]
    pub fn bioluminescent() -> Self {
        Self {
            foam_color: hex(0x2f9bff),
            foam_emission: 1.6,

            caustic_color: hex(0x6fc4ff),
            caustic_strength: 0.4,

            emission: 3.4,
            emission_color: hex(0x1fa2ff),
            ripple_paint: 0.25,
            ripple_softness: 0.5,
            ripple_reach: 0.7,
            ripple_sparkle: 0.85,
            ..Self::realistic()
        }
    }

    /// Retro synthwave grid: zero-jitter caustics form a glowing magenta grid riding every
    /// wave over deep violet, with cyan emissive ripples and boosted reflections.
    #[must_use]
    pub fn synthwave() -> Self {
        Self {
            transmission: 0.0,
            surface_color: hex(0x0a0322),
            reflection_strength: 1.2,
            foam_color: hex(0x19e8ff),
            foam_emission: 1.0,
            foam_cutout: 1.0,

            surface_caustics: 1.0,
            caustic_color: hex(0xff1fc0),
            caustic_core_color: hex(0xffd6f7),
            caustic_strength: 1.7,
            caustic_sharpness: 44.0,
            caustic_glow: 0.34,
            caustic_spread: 9.0,
            caustic_scale: 2.9,
            caustic_jitter: 0.0,
            caustic_warp: 0.0,
            caustic_turn_degrees: -21.0,
            caustic_base: 1.1,
            caustic_patches: 0.3,

            emission: 1.2,
            emission_color: hex(0x19e8ff),
            ripple_paint: 0.5,
            ripple_softness: 0.02,
            ripple_reach: 0.2,
            ..Self::realistic()
        }
    }

    /// Molten volcanic lava: dark bumpy basalt crust plates split apart by glowing jagged
    /// orange-gold caustics and slow-flowing emissive magma ripples.
    #[must_use]
    pub fn lava() -> Self {
        Self {
            transmission: 0.0,
            surface_color: hex(0x3a0c03),
            reflection_strength: 0.0,
            flow_speed: 0.3,
            foam_color: hex(0xffb03a),
            foam_emission: 1.6,

            surface_caustics: 1.0,
            caustic_color: hex(0xff3603),
            caustic_core_color: hex(0xffc24e),
            caustic_strength: 1.45,
            caustic_sharpness: 30.0,
            caustic_glow: 0.16,
            caustic_spread: 4.2,
            caustic_scale: 1.6,
            caustic_warp: 2.6,
            caustic_roughness: 0.8,
            caustic_base: 0.0,
            caustic_patches: 2.3,
            caustic_fine: 0.75,
            cell_plates: 0.6,

            emission: 1.2,
            emission_color: hex(0xff8a1f),
            ripple_paint: 0.8,
            ripple_softness: 0.5,

            floating_cover: 1.0,
            cover_color: hex(0x3b3330),
            cover_scale: 2.9,
            cover_roughness: 2.0,
            cover_split: 1.0,
            cover_sheen: 1.6,
            ..Self::realistic()
        }
    }

    /// Frozen lake ice: animation stops (`flow_speed = 0`), jagged surface caustics become
    /// crisp ice cracks with parallax walls beneath windblown snow patches.
    #[must_use]
    pub fn ice() -> Self {
        Self {
            reflection_strength: 0.55,
            flow_speed: 0.0,

            surface_caustics: 1.0,
            caustic_color: hex(0xe8f8ff),
            caustic_strength: 1.15,
            caustic_sharpness: 120.0,
            caustic_glow: 0.0,
            caustic_scale: 1.25,
            caustic_jitter: 0.5,
            caustic_warp: 0.25,
            caustic_roughness: 0.45,
            caustic_base: 0.35,
            caustic_fine: 0.6,
            caustic_walls: 1.0,
            caustic_under_depth: 0.42,
            caustic_under_color: hex(0xc9ecf5),
            cell_plates: 0.8,

            floating_cover: 0.24,
            cover_color: [1.0; 3],
            cover_scale: 2.2,
            cover_roughness: 1.0,
            cover_stretch: 0.4,
            cover_split: 0.0,
            ..Self::realistic()
        }
    }

    /// Murky swamp water under a skin of discrete floating duckweed leaves that clear around
    /// wakes and steep ripples.
    #[must_use]
    pub fn swamp() -> Self {
        Self {
            reflection_strength: 1.15,
            flow_speed: 0.35,
            foam_color: hex(0xc3cc8a),

            caustic_strength: 0.06,

            floating_cover: 0.42,
            cover_color: hex(0x76902a),
            cover_scale: 2.4,
            cover_roughness: 0.8,
            cover_pieces: 1.0,
            cover_split: 1.0,
            ..Self::realistic()
        }
    }

    /// Whether any stylized overlay or realistic-balance override is active.
    /// When `false`, the waterline shader skips stylized work completely so realistic
    /// water renders identically.
    #[must_use]
    pub fn is_stylized(&self) -> bool {
        self.transmission < 1.0
            || self.reflection_strength != 1.0
            || self.depth_bands > 0.0
            || self.foam_color != [1.0; 3]
            || self.foam_emission > 0.0
            || self.foam_cutout > 0.0
            || self.surface_caustics > 0.0
            || self.caustic_under > 0.0
            || self.caustic_walls > 0.0
            || self.cell_plates > 0.0
            || self.contour_lines > 0.0
            || self.emission > 0.0
            || self.ripple_paint > 0.0
            || self.ripple_sparkle > 0.0
            || self.floating_cover > 0.0
    }

    /// Whether all fields are finite and within their documented domains.
    pub(crate) fn valid(&self) -> bool {
        let unit = |v: f32| v.is_finite() && (0.0..=1.0).contains(&v);
        let nonneg = |v: f32| v.is_finite() && v >= 0.0;
        let pos = |v: f32| v.is_finite() && v > 0.0;
        let rgb = |c: [f32; 3]| c.into_iter().all(nonneg);

        unit(self.transmission)
            && rgb(self.surface_color)
            && nonneg(self.reflection_strength)
            && nonneg(self.depth_bands)
            && nonneg(self.flow_speed)
            && rgb(self.foam_color)
            && nonneg(self.foam_emission)
            && unit(self.foam_cutout)
            && unit(self.surface_caustics)
            && self.caustic_jitter.is_finite()
            && (0.0..=0.5).contains(&self.caustic_jitter)
            && rgb(self.caustic_color)
            && rgb(self.caustic_core_color)
            && nonneg(self.caustic_strength)
            && pos(self.caustic_scale)
            && pos(self.caustic_sharpness)
            && nonneg(self.caustic_glow)
            && pos(self.caustic_spread)
            && nonneg(self.caustic_warp)
            && unit(self.caustic_roughness)
            && self.caustic_turn_degrees.is_finite()
            && (-180.0..=180.0).contains(&self.caustic_turn_degrees)
            && nonneg(self.caustic_base)
            && nonneg(self.caustic_patches)
            && unit(self.caustic_fine)
            && unit(self.caustic_cutout)
            && unit(self.caustic_under)
            && unit(self.caustic_walls)
            && nonneg(self.caustic_under_depth)
            && rgb(self.caustic_under_color)
            && unit(self.cell_plates)
            && unit(self.contour_lines)
            && rgb(self.contour_color)
            && pos(self.contour_step)
            && unit(self.contour_taper)
            && unit(self.contour_highlight)
            && nonneg(self.emission)
            && rgb(self.emission_color)
            && unit(self.ripple_paint)
            && pos(self.ripple_softness)
            && self.ripple_reach.is_finite()
            && (-1.0..=1.0).contains(&self.ripple_reach)
            && unit(self.ripple_sparkle)
            && unit(self.floating_cover)
            && rgb(self.cover_color)
            && pos(self.cover_scale)
            && nonneg(self.cover_roughness)
            && unit(self.cover_stretch)
            && unit(self.cover_pieces)
            && unit(self.cover_split)
            && nonneg(self.cover_sheen)
    }
}

/// Convert a 24-bit sRGB hex literal (`0xRRGGBB`) to linear RGB `[f32; 3]`.
fn hex(rgb: u32) -> [f32; 3] {
    [
        to_linear(((rgb >> 16) & 0xff) as f32 / 255.0),
        to_linear(((rgb >> 8) & 0xff) as f32 / 255.0),
        to_linear((rgb & 0xff) as f32 / 255.0),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn realistic_default_is_valid_and_not_stylized() {
        let style = WaterStyle::default();
        assert!(style.valid());
        assert!(!style.is_stylized());
        assert!(
            WaterStyle {
                ripple_sparkle: 0.5,
                ..Default::default()
            }
            .is_stylized()
        );
    }

    #[test]
    fn every_preset_is_valid_and_stylized_presets_are_active() {
        for preset in WaterPreset::ALL {
            let style = preset.style();
            assert!(style.valid(), "{preset:?} style failed validation");
            let (ext, scatter) = preset.optics();
            assert!(ext.is_finite() && ext.min_element() >= 0.0);
            assert!(scatter.is_finite() && scatter.min_element() >= 0.0);
            assert_eq!(
                style.is_stylized(),
                preset != WaterPreset::Realistic,
                "{preset:?} stylized flag mismatch"
            );
        }
    }

    #[test]
    fn invalid_style_values_are_rejected() {
        for bad in [
            WaterStyle {
                surface_caustics: 1.1,
                ..Default::default()
            },
            WaterStyle {
                caustic_jitter: 0.6,
                ..Default::default()
            },
            WaterStyle {
                contour_step: 0.0,
                ..Default::default()
            },
            WaterStyle {
                emission: f32::NAN,
                ..Default::default()
            },
            WaterStyle {
                floating_cover: -0.1,
                ..Default::default()
            },
            WaterStyle {
                caustic_color: [-0.1, 0.0, 0.0],
                ..Default::default()
            },
        ] {
            assert!(!bad.valid());
        }
    }
}
