//! The irradiance volume's placement and cells, as the game describes them
//! to `Scene::set_irradiance_volume` and `PreparedIrradianceRegion::new`.
//! Metres; light is irradiance / PI on the directional lights' scale.
use super::static_lighting::{AmbientCube, valid_irradiance};
use glam::Vec3;

/// How the scene's [`IrradianceVolume`] composes with [`DynamicGiVolume`]
/// cascades and directional sunlight.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IrradianceVolumeRole {
    /// Authored light overrides dynamic GI cascades and ambient cubes across
    /// the volume's extent.
    #[default]
    Override,
    /// The volume sits beneath dynamic GI cascades: active cascades lead with
    /// their diffuse irradiance floored at the volume's own light and their sky
    /// visibility capped by the volume's, while receivers outside cascades or
    /// in occluded probe cells hand over to the volume instead of open sky.
    /// Escaped DDGI probe rays and directional lights are also gated by the
    /// volume's sky visibility.
    Baseline,
}

/// Where a scene's irradiance volume lies: a lattice of cells the game
/// places over the part of its world it lights from a field it computes,
/// such as a voxel world's propagated sky and block light at a metre or a
/// level's bake, and keeps up by region (`Scene::write_irradiance_cells`).
/// Every surface within the lattice, static or moving, takes its indirect
/// diffuse light from the cells about it unless a lightmap or irradiance
/// atlas chart lights it; under [`IrradianceVolumeRole::Override`] (the
/// default) the volume stands in for dynamic GI and ambient cubes across its
/// extent, while under [`IrradianceVolumeRole::Baseline`] it sits beneath
/// dynamic GI cascades as their floor, fallback, and sky-visibility gate. A
/// cell the game has not written reads as the frame's ambient whole with no
/// light of its own.
///
/// Each cell costs 48 bytes of texture memory (160 × 128 × 160 cells of a
/// metre, 157 MB); nothing is uploaded per frame. Installing the same cell
/// size and counts at another origin scrolls the volume by whole cells,
/// keeping the cells that stay and updating `role` and `step` in place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IrradianceVolume {
    /// The least corner of its first cell: the lattice's corner at its
    /// least x, y and z.
    pub origin: Vec3,
    /// A cell's size along each axis, positive.
    pub cell_size: Vec3,
    /// How many cells lie along each axis, at least one. The device's 3D
    /// texture limit bounds them: under WebGPU's default of 2048, at most
    /// 2048 on x, 1024 on y and 682 on z.
    pub cells: [u32; 3],
    /// Whether the volume overrides dynamic GI (`Override`, default) or sits
    /// beneath dynamic GI cascades as their floor, fallback, and sky gate
    /// (`Baseline`).
    pub role: IrradianceVolumeRole,
    /// Plateau cell-stepping factor in `0.0..=1.0` (`0.0` by default): `0.0`
    /// keeps standard hardware trilinear filtering; larger values widen flat
    /// intra-cell plateaus up to sharp cell-edge transitions at `1.0`.
    pub step: f32,
}

impl IrradianceVolume {
    /// Default placement: a single 1 m cell at the origin with
    /// [`IrradianceVolumeRole::Override`] and trilinear filtering (`step: 0.0`).
    pub const DEFAULT: Self = Self {
        origin: Vec3::ZERO,
        cell_size: Vec3::ONE,
        cells: [1, 1, 1],
        role: IrradianceVolumeRole::Override,
        step: 0.,
    };

    /// Whether its values describe a valid lattice and plateau step: finite,
    /// with a positive cell size, at least one cell along each axis, and
    /// `step` finite in `0.0..=1.0`.
    pub(crate) fn valid(&self) -> bool {
        let end = self.origin + self.cell_size * Vec3::from_array(self.cells.map(|n| n as f32));
        self.origin.is_finite()
            && self.cell_size.is_finite()
            && self.cell_size.cmpgt(Vec3::ZERO).all()
            && self.cells.iter().all(|&n| n >= 1)
            && end.is_finite()
            && self.step.is_finite()
            && (0. ..=1.).contains(&self.step)
    }
}

impl Default for IrradianceVolume {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// One cell of an irradiance volume: an ambient cube of its own light and
/// how much of the frame's ambient reaches it, each in the cube's face
/// order +X, −X, +Y, −Y, +Z, −Z. A face is what a surface facing that way
/// receives: a surface takes the three faces its normal points to, weighted
/// by the normal's squared components (Valve's ambient cube, as Bevy's
/// irradiance volume samples it).
#[derive(Clone, Copy, Debug)]
pub struct IrradianceCell {
    /// The cell's own light toward each face, from the world's emitters and
    /// whatever bounce the game's field carries: irradiance / PI, finite,
    /// nonnegative and within RGBA16F range. It is not a scene light: a
    /// fixture whose light the game writes here is not also added as a
    /// baked light, or the game leaves the field's share of it out.
    pub irradiance: AmbientCube,
    /// The share of the frame's ambient (the environment's diffuse light and
    /// the hemisphere fill) that reaches the cell from each face's side, 0
    /// to 1: 1 under open sky, 0 deep in a cave. It also darkens the sky's
    /// share of a surface's environment specular there.
    pub sky_visibility: [f32; 6],
}

impl Default for IrradianceCell {
    /// A cell as the volume starts: no light of its own and the frame's
    /// ambient whole.
    fn default() -> Self {
        Self {
            irradiance: AmbientCube::default(),
            sky_visibility: [1.; 6],
        }
    }
}

impl IrradianceCell {
    /// Whether its light is finite, nonnegative and within RGBA16F range,
    /// and its sky visibility within 0..=1.
    pub(crate) fn valid(&self) -> bool {
        valid_irradiance(&self.irradiance.irradiance)
            && self
                .sky_visibility
                .iter()
                .all(|&value| (0. ..=1.).contains(&value))
    }
}
