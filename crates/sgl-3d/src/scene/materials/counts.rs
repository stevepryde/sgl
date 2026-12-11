//! How many of the scene's materials have each feature that turns a part of
//! the frame on: the pipelines compile, evaluate or sample it only while one
//! does. `Materials` counts each material in when it is added, out when it
//! is removed, and out and in again when its values are edited.
use crate::content::material::SurfaceMaterial;

#[derive(Default)]
pub(crate) struct Counts {
    /// How many of its blended materials receive screen-space
    /// reflections, how many opaque or masked
    /// ones' surfaces may move from frame to frame (their records move, they
    /// have a shader or they name a render texture: `Scene::shading_changes`)
    /// and of those how many
    /// records do (`Material::record_moves`), and how many have an
    /// iridescent film.
    receivers: usize,
    moving: usize,
    moving_records: usize,
    films: usize,
    sheens: usize,
    clearcoats: usize,
    anisotropy_or_env_scale: usize,
    diffuse_transmission: usize,
    transmissive: usize,
    /// How many have an occlusion map of its own or a specular or specular
    /// colour map in effect (`holds_occlusion_specular`).
    occlusion_specular: usize,
}

impl Counts {
    /// Whether a material is a blended receiver of screen-space reflections.
    pub fn holds_receivers(&self) -> bool {
        self.receivers > 0
    }

    /// Whether an opaque or masked material's shading may change where its
    /// geometry stands still in some frame (`Scene::shading_changes`): its
    /// record moves (`Material::record_moves`), it has a shader or it names
    /// a render texture.
    pub fn holds_moving_surfaces(&self) -> bool {
        self.moving > 0
    }

    /// Whether an opaque or masked material's record moves
    /// (`Material::record_moves`), as rays see it.
    pub fn holds_moving_records(&self) -> bool {
        self.moving_records > 0
    }

    /// Whether a material has an iridescent film: the lit pipelines
    /// evaluate films only while one does (`LitConstants::films`).
    pub fn holds_films(&self) -> bool {
        self.films > 0
    }

    /// Whether a material has a sheen: the lit pipelines evaluate sheens
    /// only while one does (`LitConstants::sheens`).
    pub fn holds_sheens(&self) -> bool {
        self.sheens > 0
    }

    /// Whether a material has a clearcoat: the G-buffer's material target
    /// widens to four channels only while one does (`gbuffer::MATERIAL_COATED`).
    pub fn holds_clearcoat(&self) -> bool {
        self.clearcoats > 0
    }

    /// Whether a material has anisotropy or a non-unit environment scale:
    /// the opaque stage writes the anisotropy target only while one does.
    pub fn holds_anisotropy(&self) -> bool {
        self.anisotropy_or_env_scale > 0
    }

    /// Whether a material passes diffuse light through: the lit pipelines
    /// evaluate the transmitted lobe only while one does
    /// (`LitConstants::diffuse_transmission`).
    pub fn holds_diffuse_transmission(&self) -> bool {
        self.diffuse_transmission > 0
    }

    /// Whether a material is transmissive: the blended pipelines compile
    /// transmission in only while one is.
    pub fn holds_transmissive(&self) -> bool {
        self.transmissive > 0
    }

    /// Whether a material has an occlusion map of its own or a specular or
    /// specular colour map in effect: ray hits sample them only while one
    /// does (`LitConstants::occlusion_specular`).
    pub fn holds_occlusion_specular(&self) -> bool {
        self.occlusion_specular > 0
    }

    /// Counts `by` more materials of `values` whose record moves or not
    /// (`record_moves`): one with an iridescent film among the films, one
    /// with a sheen among the sheens, one that passes diffuse light through
    /// among those; a blended one among the receivers where it is one, else
    /// one
    /// whose surface moves (its record, with a shader or naming a render
    /// texture) among the moving and one whose record moves among those.
    pub(super) fn count(&mut self, values: &SurfaceMaterial, record_moves: bool, by: isize) {
        let add = |count: &mut usize| *count = count.checked_add_signed(by).unwrap();
        if values.iridescence > 0. {
            add(&mut self.films);
        }
        if values.sheen_color.iter().any(|&channel| channel > 0.) {
            add(&mut self.sheens);
        }
        // A custom `material_surface` shader can raise `clearcoat > 0` dynamically
        // even when `values.clearcoat == 0`, so keep the 4-channel `MATERIAL` target.
        if values.clearcoat > 0. || values.shader.is_some() {
            add(&mut self.clearcoats);
        }
        if values.anisotropy_strength > 0. || values.environment_scale != 1. {
            add(&mut self.anisotropy_or_env_scale);
        }
        if values.diffuse_transmission > 0. {
            add(&mut self.diffuse_transmission);
        }
        if values.transmissive() {
            add(&mut self.transmissive);
        }
        if values.blended() {
            if values.receives_screen_space_reflections() {
                add(&mut self.receivers);
            }
            return;
        }
        if record_moves || values.shader.is_some() || values.emission_render_texture.is_some() {
            add(&mut self.moving);
        }
        if record_moves {
            add(&mut self.moving_records);
        }
    }

    /// Counts `by` more materials with an occlusion map of their own or a
    /// specular or specular colour map in effect where `occlusion_specular`
    /// (`Material::occlusion_specular`). A material's maps are fixed when it
    /// is added, so only adding and removing it count it.
    pub(super) fn count_maps(&mut self, occlusion_specular: bool, by: isize) {
        if occlusion_specular {
            self.occlusion_specular = self.occlusion_specular.checked_add_signed(by).unwrap();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Counts;
    use crate::content::material::{AlphaMode, SurfaceMaterial};
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test(unsupported = test)]
    fn clearcoat_and_anisotropy_counts_follow_add_replace_and_remove() {
        let mut counts = Counts::default();
        assert!(!counts.holds_clearcoat());
        assert!(!counts.holds_anisotropy());

        let plain = SurfaceMaterial::default();
        counts.count(&plain, false, 1);
        assert!(!counts.holds_clearcoat());
        assert!(!counts.holds_anisotropy());

        let coated = SurfaceMaterial {
            clearcoat: 0.4,
            ..plain
        };
        let aniso = SurfaceMaterial {
            anisotropy_strength: 0.5,
            ..plain
        };
        let scaled_blended = SurfaceMaterial {
            environment_scale: 0.5,
            alpha: AlphaMode::Blend {
                receives_screen_space_reflections: true,
                keeps_specular: true,
            },
            ..plain
        };

        // Add coated and anisotropic materials.
        counts.count(&coated, false, 1);
        assert!(counts.holds_clearcoat());
        assert!(!counts.holds_anisotropy());

        counts.count(&aniso, false, 1);
        assert!(counts.holds_anisotropy());

        // Add a second anisotropy/env-scale holder (blended) and replace `aniso` with `plain`.
        counts.count(&scaled_blended, false, 1);
        counts.count(&aniso, false, -1);
        counts.count(&plain, false, 1);
        assert!(
            counts.holds_anisotropy(),
            "non-unit environment_scale keeps anisotropy target live"
        );

        // Replace `coated` with a coated+anisotropic material, then with `plain`.
        let both = SurfaceMaterial {
            clearcoat: 1.0,
            anisotropy_strength: 0.25,
            ..plain
        };
        counts.count(&coated, false, -1);
        counts.count(&both, false, 1);
        assert!(counts.holds_clearcoat());
        assert!(counts.holds_anisotropy());

        counts.count(&both, false, -1);
        counts.count(&plain, false, 1);
        assert!(!counts.holds_clearcoat());
        assert!(counts.holds_anisotropy());

        // Remove the remaining env-scale holder and plain materials.
        counts.count(&scaled_blended, false, -1);
        assert!(!counts.holds_anisotropy());
        counts.count(&plain, false, -1);
        counts.count(&plain, false, -1);
        counts.count(&plain, false, -1);
        assert!(!counts.holds_clearcoat());
        assert!(!counts.holds_anisotropy());

        // A material shader with record clearcoat == 0 can still raise clearcoat dynamically.
        let shaded = SurfaceMaterial {
            shader: Some(crate::MaterialShader {
                shader: <crate::ShaderId as crate::content::identity::Identity>::issue(0, 1),
                displacement_bound: 0.,
            }),
            ..plain
        };
        counts.count(&shaded, false, 1);
        assert!(counts.holds_clearcoat());
        counts.count(&shaded, false, -1);
        assert!(!counts.holds_clearcoat());
    }
}
