//! Glow and HDR fragment programs: each one's validated WGSL module and its parameter block's
//! layout, with the `Scene` operations that add, read and remove them and
//! make a frame's effect with its parameters (the architecture's Scene
//! content, HDR effect).
use super::slots::Slots;
use super::{Scene, SceneError};
use crate::content::hdr_effect::HdrEffect;
use crate::content::identity::HdrEffectId;
use crate::content::shader::{ShaderParamsLayout, ShaderProgram};

pub(crate) struct FragmentModule {
    /// Validated module with generated resource accessors.
    pub source: String,
    pub inputs: Option<Box<super::shader_resources::Inputs>>,
    pub label: String,
    pub layout: ShaderParamsLayout,
}

pub(crate) type HdrEffects = FragmentPrograms<HdrEffectId>;
pub(crate) struct FragmentPrograms<I> {
    pub slots: Slots<I, FragmentModule>,
    pub(super) active: Vec<I>,
}

impl<I: crate::content::identity::Identity> Default for FragmentPrograms<I> {
    fn default() -> Self {
        Self {
            slots: Default::default(),
            active: Vec::new(),
        }
    }
}
impl<I: crate::content::identity::Identity> FragmentPrograms<I> {
    pub(super) fn modules_mut(&mut self) -> impl Iterator<Item = &mut FragmentModule> {
        self.slots.iter_mut().map(|(_, m)| m)
    }
}
impl Scene {
    /// Register a fragment-only GlowParams/glow_fragment module.
    pub fn add_glow_shader(
        &mut self,
        source: impl Into<ShaderProgram>,
    ) -> Result<crate::GlowShaderId, SceneError> {
        let program = self.validate_program(
            source.into(),
            crate::shading::shader::resources::Usage::Glow(self.materials.tier()),
        )?;
        Ok(self.glow_shaders.slots.insert(FragmentModule {
            source: program.source.wgsl,
            label: program.source.label,
            layout: program.layout,
            inputs: program.inputs,
        }))
    }
    /// The exact uniform field offsets and byte length required by this shader.
    pub fn glow_shader_parameters_layout(
        &self,
        id: crate::GlowShaderId,
    ) -> Result<&ShaderParamsLayout, SceneError> {
        Ok(&self
            .glow_shaders
            .slots
            .get(id)
            .ok_or(SceneError::UnknownGlowShader)?
            .layout)
    }
    /// Release a program after replacing every batch that names it.
    pub fn remove_glow_shader(&mut self, id: crate::GlowShaderId) -> Result<(), SceneError> {
        if self.transient.batches.iter().any(|b| b.shader == Some(id)) {
            return Err(SceneError::GlowShaderInUse);
        }
        self.glow_shaders
            .slots
            .remove(id)
            .ok_or(SceneError::UnknownGlowShader)?;
        self.glow_shaders.active.retain(|&other| other != id);
        Ok(())
    }
}
impl HdrEffects {
    pub fn get(&self, id: HdrEffectId) -> Result<&FragmentModule, SceneError> {
        self.slots.get(id).ok_or(SceneError::UnknownHdrEffect)
    }
}

impl Scene {
    /// Adds a game's HDR effect: one WGSL module that defines
    /// `struct EffectParams` and `hdr_effect` over the HDR effect contract
    /// (the package README's "HDR effects"), which a view's frame applies to
    /// its antialiased HDR frame through `FrameInput::hdr_effect`. It is
    /// validated here, composed into its program, with naga's validation
    /// that wgpu runs, so a module this accepts does not fail it later; one
    /// it refuses adds nothing
    /// (`SceneError::Shader`). Each view creates its pipeline on the first
    /// frame that applies it, or in the job `Renderer::compile` queues for
    /// that frame.
    pub fn add_hdr_effect(
        &mut self,
        source: impl Into<ShaderProgram>,
    ) -> Result<HdrEffectId, SceneError> {
        let validated = self.validate_program(
            source.into(),
            crate::shading::shader::resources::Usage::Effect,
        )?;
        let source = validated.source;
        Ok(self.hdr_effects.slots.insert(FragmentModule {
            source: source.wgsl,
            label: source.label,
            layout: validated.layout,
            inputs: validated.inputs,
        }))
    }

    /// Removes an HDR effect. A frame whose input still names it applies
    /// none, and each view drops its pipeline at its next frame.
    pub fn remove_hdr_effect(&mut self, id: HdrEffectId) -> Result<(), SceneError> {
        self.hdr_effects.get(id)?;
        self.hdr_effects.active.retain(|&active| active != id);
        self.hdr_effects.slots.remove(id);
        Ok(())
    }

    /// The uniform layout naga gives the effect's `EffectParams`, which a
    /// game's Rust mirror of the block checks itself against.
    pub fn hdr_effect_parameters_layout(
        &self,
        id: HdrEffectId,
    ) -> Result<&ShaderParamsLayout, SceneError> {
        Ok(&self.hdr_effects.get(id)?.layout)
    }

    /// The frame value that applies `effect` with `parameters`, its
    /// `EffectParams` as `hdr_effect_parameters_layout` lays them out
    /// (`FrameInput::hdr_effect`): exactly the block's size, else
    /// `SceneError::HdrEffectParameters`.
    pub fn hdr_effect(
        &self,
        effect: HdrEffectId,
        parameters: &[u8],
    ) -> Result<HdrEffect, SceneError> {
        let expected = self.hdr_effects.get(effect)?.layout.size;
        if parameters.len() != expected as usize {
            return Err(SceneError::HdrEffectParameters {
                expected,
                given: u32::try_from(parameters.len()).unwrap_or(u32::MAX),
            });
        }
        Ok(HdrEffect::new(effect, parameters))
    }

    /// The module of the effect `input` names, while the scene holds it.
    pub(crate) fn applied_hdr_effect(
        &self,
        input: Option<HdrEffect>,
    ) -> Option<(HdrEffect, &FragmentModule)> {
        let effect = input?;
        Some((effect, self.hdr_effects.get(effect.effect()).ok()?))
    }
}
