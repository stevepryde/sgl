//! A live, game-supplied field of local diffuse light and sky visibility.
use glam::Vec3;

/// Axis-aligned placement of the scene's runtime light grid.
/// See [`crate::Scene::set_light_grid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightGrid {
    /// Least corner of the first cell in the scene's render frame.
    pub origin: Vec3,
    /// Positive cell dimensions in metres.
    pub cell_size: Vec3,
    /// Nonzero dimensions within the device's 3D texture limit.
    pub cells: [u32; 3],
    /// Intra-cell plateaus from trilinear (0) to sharp cell edges (1).
    pub step: f32,
}

impl LightGrid {
    pub(crate) fn valid(&self) -> bool {
        let end = self.origin + self.cell_size * Vec3::from_array(self.cells.map(|n| n as f32));
        self.origin.is_finite()
            && self.cell_size.is_finite()
            && self.cell_size.cmpgt(Vec3::ZERO).all()
            && !self.cells.contains(&0)
            && end.is_finite()
            && (0. ..=1.).contains(&self.step)
    }
}

/// A single isotropic sample. The default gives open sky with no local light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightCell {
    /// Linear RGB irradiance / PI from local propagation, each in 0..=65504.
    pub irradiance: [f32; 3],
    /// Fraction of the sky reaching this cell, in 0..=1.
    pub sky_visibility: f32,
}

impl Default for LightCell {
    fn default() -> Self {
        Self {
            irradiance: [0.; 3],
            sky_visibility: 1.,
        }
    }
}

impl LightCell {
    pub(crate) fn valid(&self) -> bool {
        self.irradiance.iter().all(|v| (0. ..=65504.).contains(v))
            && (0. ..=1.).contains(&self.sky_visibility)
    }
}
