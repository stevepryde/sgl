//! Scene-owned procedural sky programs and their resolved frame inputs.
use super::{Scene, SceneError};
use crate::{FrameEnvironment, FrameInput, SkyLayer, SkyLayerId, shader::ShaderParamsLayout};

pub(crate) struct Module {
    pub source: String,
    layout: ShaderParamsLayout,
    reads_time: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Key {
    pub layer: SkyLayer,
    pub clock: Option<u64>,
}

impl Scene {
    /// Registers a WGSL sky layer after validating both consuming programs.
    pub fn add_sky_layer(&mut self, source: &str) -> Result<SkyLayerId, SceneError> {
        let (layout, reads_time) = crate::shading::shader::validate_sky_layer(source)?;
        Ok(self.sky_layers.insert(Module {
            source: source.into(),
            layout,
            reads_time,
        }))
    }

    /// Uniform layout of the registered SkyLayerParams block.
    pub fn sky_layer_parameters_layout(
        &self,
        id: SkyLayerId,
    ) -> Result<&ShaderParamsLayout, SceneError> {
        self.sky_layers
            .get(id)
            .map(|m| &m.layout)
            .ok_or(SceneError::UnknownSkyLayer)
    }

    /// Copies one complete parameter block for `Sky::layer`.
    pub fn sky_layer(&self, id: SkyLayerId, params: &[u8]) -> Result<SkyLayer, SceneError> {
        let expected = self.sky_layer_parameters_layout(id)?.size;
        if params.len() != expected as usize {
            return Err(SceneError::SkyLayerParameters {
                expected,
                given: u32::try_from(params.len()).unwrap_or(u32::MAX),
            });
        }
        let mut layer = SkyLayer {
            id,
            parameters: [0; crate::shader::SKY_LAYER_PARAMS_MAX_BYTES as usize],
        };
        layer.parameters[..params.len()].copy_from_slice(params);
        Ok(layer)
    }

    /// Ends this identity. Frames still naming it draw the ordinary sky.
    pub fn remove_sky_layer(&mut self, id: SkyLayerId) -> Result<(), SceneError> {
        self.sky_layers
            .remove(id)
            .map(drop)
            .ok_or(SceneError::UnknownSkyLayer)
    }

    pub(crate) fn applied_sky_layer(&self, input: &FrameInput) -> Option<(Key, &Module)> {
        let FrameEnvironment::Sky(sky) = &input.environment else {
            return None;
        };
        let layer = sky.layer?;
        let module = self.sky_layers.get(layer.id)?;
        Some((
            Key {
                layer,
                clock: module.reads_time.then_some(input.elapsed_seconds.to_bits()),
            },
            module,
        ))
    }
}
