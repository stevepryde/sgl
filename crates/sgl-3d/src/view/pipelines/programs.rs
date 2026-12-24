//! The shader modules the geometry pipelines are created from: one program
//! set for materials without a shader, and one for each shader a material
//! of the scene names, each holding the geometry program of each form
//! (`shading::programs::GeometryForm`) and the caster program, without and
//! with the occlusion and specular maps' sampling
//! (`Variant::occlusion_specular`), made when a pipeline first needs it, on
//! the thread that creates that pipeline, and dropped with the set and the
//! last pipeline job holding it.
use crate::Scene;
use crate::content::identity::ShaderId;
use crate::shading::bind::BindingTier;
use crate::shading::material::Modifiers;
use crate::shading::programs::{
    CameraShadows, GeometryForm, GeometrySource, ProgramShader, caster_program, geometry_program,
};
use crate::view::compile::SharedModule;
use std::sync::Arc;

/// Which program of a set a pipeline is created from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Program {
    Geometry(GeometryForm),
    Caster,
}

/// The camera lighting's program slots: one for each of `CameraShadows`.
const CAMERA_SLOTS: usize = 6;

/// The camera lighting program's slot for its shadows provider.
fn camera_slot(shadows: CameraShadows) -> usize {
    match shadows {
        CameraShadows::Maps => 0,
        CameraShadows::ShadowMask => 1,
        CameraShadows::ContactMask => 2,
        CameraShadows::WaterMaps => 3,
        CameraShadows::WaterShadowMask => 4,
        CameraShadows::WaterContactMask => 5,
    }
}

type Slot = Option<SharedModule>;

/// The programs of one material shader with one occlusion and specular
/// provider.
#[derive(Default)]
struct Programs {
    geometry: Slot,
    depth: Slot,
    outline: Slot,
    /// The camera lighting's, one for each combination of what it binds
    /// at group 3, indexed by `camera_slot`.
    camera: [Slot; CAMERA_SLOTS],
    blended: Slot,
    wet: Slot,
    caster: Slot,
}

/// One material shader's programs: SGL3D's default provider's, or a game's
/// module's, without and with the occlusion and specular maps' sampling.
pub(super) struct ProgramSet {
    /// The game's module, none for the default provider.
    source: Option<Arc<str>>,
    label: String,
    /// By `Variant::occlusion_specular`.
    programs: [Programs; 2],
    modified: std::collections::HashMap<(GeometrySource, Modifiers), [Programs; 2]>,
}

impl ProgramSet {
    /// The default provider's programs.
    pub fn default_set() -> Self {
        Self {
            source: None,
            label: "SGL material".into(),
            programs: Default::default(),
            modified: Default::default(),
        }
    }

    /// `shader`'s programs, of `scene`'s live shader.
    pub fn of(scene: &Scene, shader: ShaderId) -> Self {
        let shader = scene
            .shaders
            .get(shader)
            .expect("a shader a material names lives");
        Self {
            source: Some(shader.source.as_str().into()),
            label: format!("SGL material shader {}", shader.label),
            ..Self::default_set()
        }
    }

    fn shader(&self) -> ProgramShader<'_> {
        self.source
            .as_deref()
            .map_or(ProgramShader::Default, ProgramShader::Game)
    }

    /// The module of `program` on a device of `tier`, with the occlusion
    /// and specular maps' sampling where `occlusion_specular`: a form that
    /// does not differ from the plain geometry program
    /// (`GeometryForm::distinct`) takes that one.
    pub fn module(
        &mut self,
        tier: BindingTier,
        program: Program,
        provider: GeometrySource,
        occlusion_specular: bool,
        modifiers: Modifiers,
    ) -> SharedModule {
        let program = match program {
            Program::Geometry(form) if !form.distinct(tier, self.shader()) => {
                Program::Geometry(GeometryForm::Plain)
            }
            program => program,
        };
        let sets = if modifiers == Modifiers::default() && provider == GeometrySource::Instance {
            &mut self.programs
        } else {
            self.modified.entry((provider, modifiers)).or_default()
        };
        let programs = &mut sets[usize::from(occlusion_specular)];
        let (slot, name) = match program {
            Program::Geometry(GeometryForm::Outline) => (&mut programs.outline, "material outline"),
            Program::Geometry(GeometryForm::Plain) => (&mut programs.geometry, "geometry"),
            Program::Geometry(GeometryForm::Depth) => (&mut programs.depth, "depth prepass"),
            Program::Geometry(GeometryForm::Camera { shadows }) => {
                let name = match shadows {
                    CameraShadows::Maps => "camera geometry",
                    CameraShadows::ShadowMask => "geometry with the shadow mask",
                    CameraShadows::ContactMask => "geometry with the contact mask",
                    _ => "geometry with water caustics",
                };
                (&mut programs.camera[camera_slot(shadows)], name)
            }
            Program::Geometry(GeometryForm::Blended) => (&mut programs.blended, "blended geometry"),
            Program::Geometry(GeometryForm::WaterBlended) => {
                (&mut programs.wet, "wet blended geometry")
            }
            Program::Caster => (&mut programs.caster, "casters"),
        };
        let maps = if occlusion_specular {
            " with occlusion and specular maps"
        } else {
            ""
        };
        let (source, label) = (&self.source, &self.label);
        slot.get_or_insert_with(|| {
            let source = source.clone();
            SharedModule::new(format!("{label} {name}{maps}"), move || {
                let shader = source
                    .as_deref()
                    .map_or(ProgramShader::Default, ProgramShader::Game);
                match program {
                    Program::Geometry(form) => geometry_program(
                        provider,
                        form,
                        tier,
                        shader,
                        occlusion_specular,
                        modifiers,
                    ),
                    Program::Caster => {
                        caster_program(provider, tier, shader, occlusion_specular, modifiers)
                    }
                }
            })
        })
        .clone()
    }

    /// How many modules it holds.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn modules(&self) -> usize {
        self.programs
            .iter()
            .chain(self.modified.values().flatten())
            .flat_map(|programs| {
                [
                    &programs.geometry,
                    &programs.depth,
                    &programs.outline,
                    &programs.blended,
                    &programs.wet,
                    &programs.caster,
                ]
                .into_iter()
                .chain(&programs.camera)
            })
            .filter(|module| module.as_ref().is_some_and(SharedModule::created))
            .count()
    }
}
