//! A finite homogeneous basin. The boundary material owns the IOR and
//! displaced geometry. The optional local field extends it to the eye.
use super::{Scene, SceneError, water::Field};
use crate::{MaterialId, ShaderResourceId, SurfaceMaterial};
use glam::Vec3;

/// One bounded body of water, in metres in the scene's render frame.
/// Use an upward-facing, lit transmitting Blend receiver for the top.
/// Its IOR, normals, displacement and planar reflector participate.
/// Water replaces its ordinary thickness, tint and blended shading.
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
    /// Local waves starting at the minimum XZ corner, or a level surface.
    /// Use the same field on the receiver, one vertex per cell centre.
    pub field: Option<ShaderResourceId>,
}

impl WaterMedium {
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
    pub(crate) fn waves(self, scene: &Scene) -> Option<&Field> {
        let id = self.field?;
        scene.water.iter().find(|field| field.ids[0] == id)
    }
}

impl Scene {
    /// Replace the basin, or detach it with `None` (the default).
    pub fn set_water_medium(&mut self, medium: Option<WaterMedium>) -> Result<(), SceneError> {
        if let Some(m) = medium {
            WaterMedium::validate_surface(self.material(m.surface)?)?;
            let [lo, hi] = m.bounds;
            let extent = hi - lo;
            if !extent.is_finite()
                || extent.min_element() <= 0.
                || !m.extinction.is_finite()
                || m.extinction.min_element() < 0.
                || !m.in_scattering.is_finite()
                || m.in_scattering.min_element() < 0.
            {
                return Err(SceneError::InvalidWaterMedium);
            }
            if m.field.is_some() {
                let field = m.waves(self).ok_or(SceneError::InvalidWaterMedium)?;
                let area = field.current.area;
                let side = area.spacing * area.side as f32;
                if (extent.x - side).abs().max((extent.z - side).abs()) > side * f32::EPSILON
                    || extent.y <= area.bound
                {
                    return Err(SceneError::InvalidWaterMedium);
                }
            }
        }
        if self.water_medium != medium {
            self.water_medium = medium;
            self.edited();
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
        surface,
        field: Some(field),
        bounds: [Vec3::ZERO, Vec3::new(32., 8., 32.)],
        extinction: Vec3::ONE,
        in_scattering: Vec3::ZERO,
    };
    scene.set_water_medium(Some(medium)).unwrap();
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
        [Vec3::new(-16., -8., -16.), Vec3::new(16., 0., 16.)]
    );
    scene.set_water_medium(None).unwrap();
    scene.remove_shader_resource(field).unwrap();
    scene.remove_material(surface).unwrap();
}
