//! A finite homogeneous basin. The boundary material owns the IOR and
//! displaced geometry. Local and ocean waves extend it to the eye.
use super::{Scene, SceneError, water::Field};
use crate::{MaterialId, ShaderResourceId, SurfaceMaterial, WaterPreset, WaterStyle};
use glam::{Vec2, Vec3, Vec3Swizzles};

/// One bounded body of water, in metres in the scene's render frame.
/// Use an upward-facing, lit transmitting Blend receiver for the top.
/// Its IOR, normals, displacement and planar reflector participate.
/// Water replaces its ordinary thickness, tint and blended shading.
///
/// Construct with [`WaterMedium::new`] for realistic water or [`WaterMedium::preset`]
/// (and its named helpers like [`WaterMedium::cel_shaded`], [`WaterMedium::lava`], etc.)
/// for stylized presets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterMedium {
    /// Material used only for the basin's top. Set its IOR to at least one.
    pub surface: MaterialId,
    /// Minimum and maximum corners. Maximum Y is the still water level.
    pub bounds: [Vec3; 2],
    /// RGB extinction coefficients per metre, finite and nonnegative.
    pub extinction: Vec3,
    /// Linear RGB radiance approached in deep water, finite and nonnegative.
    pub in_scattering: Vec3,
    /// Local waves, one receiver vertex per cell centre.
    pub field: Option<ShaderResourceId>,
    /// Minimum field XZ in render metres. None starts at the basin minimum.
    pub field_origin: Option<Vec2>,
    /// Vertical swell across the whole basin, from Scene::add_ocean.
    pub ocean: Option<ShaderResourceId>,
    /// Optional stylized surface appearance; defaults to [`WaterStyle::realistic`]
    /// (all stylized overlays off, identical to realistic water).
    pub style: WaterStyle,
}

impl WaterMedium {
    /// Realistic water basin with default optics and neutral [`WaterStyle::default`].
    #[must_use]
    pub fn new(surface: MaterialId, bounds: [Vec3; 2]) -> Self {
        Self::preset(surface, bounds, WaterPreset::Realistic)
    }

    /// Water basin preconfigured with a built-in [`WaterPreset`]'s optics and [`WaterStyle`].
    #[must_use]
    pub fn preset(surface: MaterialId, bounds: [Vec3; 2], preset: WaterPreset) -> Self {
        let (extinction, in_scattering) = preset.optics();
        Self {
            surface,
            bounds,
            extinction,
            in_scattering,
            field: None,
            field_origin: None,
            ocean: None,
            style: preset.style(),
        }
    }

    /// Realistic water preset (physical refraction, absorption, reflections, and underwater).
    #[must_use]
    pub fn realistic(surface: MaterialId, bounds: [Vec3; 2]) -> Self {
        Self::preset(surface, bounds, WaterPreset::Realistic)
    }

    /// Flat cartoon blue ("Wind Waker") preset with white surface caustics and no reflections.
    #[must_use]
    pub fn cel_shaded(surface: MaterialId, bounds: [Vec3; 2]) -> Self {
        Self::preset(surface, bounds, WaterPreset::CelShaded)
    }

    /// Japanese woodblock print preset with stepped Prussian blues and inked contour lines.
    #[must_use]
    pub fn ukiyo_e(surface: MaterialId, bounds: [Vec3; 2]) -> Self {
        Self::preset(surface, bounds, WaterPreset::UkiyoE)
    }

    /// Night water preset with glowing blue ripples and twinkling bioluminescent sparks.
    #[must_use]
    pub fn bioluminescent(surface: MaterialId, bounds: [Vec3; 2]) -> Self {
        Self::preset(surface, bounds, WaterPreset::Bioluminescent)
    }

    /// Retro synthwave preset with a zero-jitter glowing magenta caustic grid and cyan ripples.
    #[must_use]
    pub fn synthwave(surface: MaterialId, bounds: [Vec3; 2]) -> Self {
        Self::preset(surface, bounds, WaterPreset::Synthwave)
    }

    /// Volcanic lava preset with floating basalt crust plates split by glowing orange cracks.
    #[must_use]
    pub fn lava(surface: MaterialId, bounds: [Vec3; 2]) -> Self {
        Self::preset(surface, bounds, WaterPreset::Lava)
    }

    /// Frozen ice preset with sharp cracks, parallax walls, and windblown snow cover.
    #[must_use]
    pub fn ice(surface: MaterialId, bounds: [Vec3; 2]) -> Self {
        Self::preset(surface, bounds, WaterPreset::Ice)
    }

    /// Murky swamp preset with discrete floating duckweed pieces that part around wakes.
    #[must_use]
    pub fn swamp(surface: MaterialId, bounds: [Vec3; 2]) -> Self {
        Self::preset(surface, bounds, WaterPreset::Swamp)
    }

    /// Override the surface [`WaterStyle`] while keeping this basin's bounds, optics, and waves.
    #[must_use]
    pub fn with_style(mut self, style: WaterStyle) -> Self {
        self.style = style;
        self
    }
    pub(crate) fn validate_surface(material: SurfaceMaterial) -> Result<(), SceneError> {
        if material.receives_screen_space_reflections()
            && material.transmissive()
            && !material.unlit
            && material.ior.is_finite()
            && material.ior >= 1.
        {
            Ok(())
        } else {
            Err(SceneError::InvalidWaterMedium)
        }
    }
    pub(crate) fn origin(self) -> Vec2 {
        self.field_origin.unwrap_or(self.bounds[0].xz())
    }
    pub(crate) fn sea(self, scene: &Scene) -> Option<&super::ocean::Field> {
        let id = self.ocean?;
        scene.oceans.iter().find(|f| f.ids[0] == id)
    }
    pub(crate) fn bound(self, scene: &Scene) -> f32 {
        self.waves(scene).map_or(0., |f| f.current.area.bound)
            + self.sea(scene).map_or(0., |f| f.sea.displacement_bound())
    }
    pub(super) fn validate_bound(
        self,
        material: SurfaceMaterial,
        bound: f32,
    ) -> Result<(), SceneError> {
        if bound >= self.bounds[1].y - self.bounds[0].y
            || material.shader.map_or(0., |s| s.displacement_bound) < bound
        {
            return Err(SceneError::InvalidWaterMedium);
        }
        Ok(())
    }
    pub(crate) fn waves(self, scene: &Scene) -> Option<&Field> {
        let id = self.field?;
        scene.water.iter().find(|field| field.ids[0] == id)
    }
}

impl Scene {
    /// Replace the basin, or detach it with `None` (the default).
    pub fn set_water_medium(&mut self, medium: Option<WaterMedium>) -> Result<(), SceneError> {
        let mut open_edges = 0;
        if let Some(m) = medium {
            let material = self.material(m.surface)?;
            WaterMedium::validate_surface(material)?;
            let [lo, hi] = m.bounds;
            let extent = hi - lo;
            if !extent.is_finite()
                || extent.min_element() <= 0.
                || !m.extinction.is_finite()
                || m.extinction.min_element() < 0.
                || !m.in_scattering.is_finite()
                || m.in_scattering.min_element() < 0.
                || !m.style.valid()
            {
                return Err(SceneError::InvalidWaterMedium);
            }
            if m.field.is_some() {
                let field = m.waves(self).ok_or(SceneError::InvalidWaterMedium)?;
                let same_placement = self.water_medium.is_some_and(|prev| {
                    prev.bounds == m.bounds
                        && prev.field == m.field
                        && prev.field_origin == m.field_origin
                });
                if same_placement {
                    open_edges = self.water_open_edges;
                } else {
                    let origin = m.origin();
                    // Allow roundoff in both ends of a wall-sized field at its
                    // coordinate scale. Once attached, translating the grid or
                    // editing optical properties cannot open a closed wall.
                    let scale = field
                        .extent
                        .max(lo.xz().abs().max_element())
                        .max(hi.xz().abs().max_element())
                        .max(origin.abs().max_element());
                    let tolerance = 4. * f32::EPSILON * scale;
                    let low = origin - lo.xz();
                    let high = hi.xz() - (origin + field.extent);
                    for (bit, gap) in [low.x, high.x, low.y, high.y].into_iter().enumerate() {
                        if !gap.is_finite() || gap < -tolerance {
                            return Err(SceneError::InvalidWaterMedium);
                        }
                        open_edges |= u32::from(gap > tolerance) << bit;
                    }
                }
            } else if m.field_origin.is_some() {
                return Err(SceneError::InvalidWaterMedium);
            }
            if m.ocean.is_some() && m.sea(self).is_none() {
                return Err(SceneError::InvalidWaterMedium);
            }
            m.validate_bound(material, m.bound(self))?;
        }
        if self.water_medium != medium {
            self.water_medium = medium;
            self.water_open_edges = open_edges;
        }
        Ok(())
    }

    /// The current basin, translated by any render origin moves.
    pub fn water_medium(&self) -> Option<WaterMedium> {
        self.water_medium
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn waterline_edits_keep_the_attached_field_and_material_live() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let field = scene.add_water_field(Default::default(), &[]).unwrap();
    let material = crate::asset::Material {
        transmission: 1.,
        alpha: crate::AlphaMode::Blend {
            receives_screen_space_reflections: true,
            keeps_specular: true,
        },
        ..Default::default()
    };
    let surface = scene
        .add_materials(&device, &queue, &[material], &[])
        .unwrap()[0];
    let mut medium = WaterMedium {
        field_origin: None,
        ocean: None,
        surface,
        field: Some(field),
        bounds: [Vec3::ZERO, Vec3::new(32., 8., 32.)],
        extinction: Vec3::ONE,
        in_scattering: Vec3::ZERO,
        style: WaterStyle::default(),
    };
    let sea = scene.add_ocean(Default::default()).unwrap();
    for waves in [
        medium,
        WaterMedium {
            field: None,
            ocean: Some(sea),
            ..medium
        },
    ] {
        assert!(matches!(
            scene.set_water_medium(Some(waves)),
            Err(SceneError::InvalidWaterMedium)
        ));
    }
    let shader = crate::test_support::add_test_shader(&mut scene);
    crate::test_support::set_shader(&mut scene, &queue, surface, (shader, 3.5));
    scene.set_water_medium(Some(medium)).unwrap();
    medium.ocean = Some(sea);
    medium.bounds[1] = Vec3::new(64., 8., 48.);
    medium.field_origin = Some(Vec2::new(16., 4.));
    scene.set_water_medium(Some(medium)).unwrap();
    let attached = scene.material(surface).unwrap();
    for shader in [
        None,
        Some(crate::MaterialShader {
            shader,
            displacement_bound: 3.,
        }),
    ] {
        let changed = SurfaceMaterial { shader, ..attached };
        assert!(matches!(
            scene.set_material(&queue, surface, changed),
            Err(SceneError::InvalidWaterMedium)
        ));
        assert_eq!(scene.material(surface).unwrap(), attached);
    }
    assert!(matches!(
        scene.remove_shader_resource(sea),
        Err(SceneError::ShaderResourceInUse)
    ));
    assert!(matches!(
        scene.set_ocean(
            sea,
            crate::Ocean {
                height: 4.,
                ..Default::default()
            }
        ),
        Err(SceneError::InvalidWaterMedium)
    ));
    for p in [
        Vec2::new(f32::NAN, 0.),
        Vec2::new(-1., 0.),
        Vec2::new(34., 0.),
    ] {
        let bad = WaterMedium {
            field_origin: Some(p),
            ..medium
        };
        assert!(matches!(
            scene.set_water_medium(Some(bad)),
            Err(SceneError::InvalidWaterMedium)
        ));
    }
    medium.bounds[1].x = 16.;
    assert!(matches!(
        scene.set_water_medium(Some(medium)),
        Err(SceneError::InvalidWaterMedium)
    ));
    assert!(matches!(
        scene.remove_shader_resource(field),
        Err(SceneError::ShaderResourceInUse)
    ));
    assert!(matches!(
        scene.remove_material(surface),
        Err(SceneError::MaterialInUse)
    ));
    let mut values = scene.material(surface).unwrap();
    values.transmission = 0.;
    assert!(matches!(
        scene.set_material(&queue, surface, values),
        Err(SceneError::InvalidWaterMedium)
    ));
    scene
        .move_origin(&device, &queue, Vec3::new(16., 8., 16.))
        .unwrap();
    assert_eq!(
        scene.water_medium().unwrap().bounds,
        [Vec3::new(-16., -8., -16.), Vec3::new(48., 0., 32.)]
    );
    assert_eq!(
        scene.water_medium().unwrap().field_origin,
        Some(Vec2::new(0., -12.))
    );
    scene.set_water_medium(None).unwrap();
    scene.remove_shader_resource(sea).unwrap();
    scene.remove_shader_resource(field).unwrap();
    scene.remove_material(surface).unwrap();
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn editing_optics_after_fractional_origin_shift_preserves_closed_walls() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    for shift in [250.2f32, 250.3f32] {
        let mut scene = Scene::new(&device, &queue);
        let field = scene
            .add_water_field(
                crate::WaterField {
                    extent: 16.,
                    resolution: 32,
                    ..Default::default()
                },
                &[],
            )
            .unwrap();
        let shader = crate::test_support::add_test_shader(&mut scene);
        let material = crate::asset::Material {
            transmission: 1.,
            alpha: crate::AlphaMode::Blend {
                receives_screen_space_reflections: true,
                keeps_specular: true,
            },
            ..Default::default()
        };
        let surface = scene
            .add_materials(&device, &queue, &[material], &[])
            .unwrap()[0];
        crate::test_support::set_shader(&mut scene, &queue, surface, (shader, 0.5));
        let medium = WaterMedium {
            bounds: [Vec3::new(-8., -4., -8.), Vec3::new(8., 0., 8.)],
            surface,
            field: Some(field),
            field_origin: None,
            ocean: None,
            extinction: Vec3::ONE,
            in_scattering: Vec3::ZERO,
            style: WaterStyle::default(),
        };
        scene.set_water_medium(Some(medium)).unwrap();
        assert_eq!(scene.water_open_edges, 0);
        scene
            .move_origin(&device, &queue, Vec3::new(shift, 0., 0.))
            .unwrap();
        let mut edited = scene.water_medium().unwrap();
        edited.extinction = Vec3::splat(2.);
        scene.set_water_medium(Some(edited)).unwrap();
        assert_eq!(
            scene.water_open_edges, 0,
            "shift {shift} reopened a closed wall"
        );
    }
}
