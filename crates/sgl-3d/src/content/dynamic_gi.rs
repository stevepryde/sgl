//! A dynamic GI volume's placement, as the game describes each cascade of
//! its stack to `Scene::set_dynamic_gi_volumes`. Metres.
use glam::Vec3;

/// The most dynamic GI volumes a scene holds at once, its cascades
/// (`Scene::set_dynamic_gi_volumes`).
pub const DYNAMIC_GI_MAX_CASCADES: usize = 4;

/// Something for each cascade a scene holds, finest first: the slots filled
/// are the array's first ones.
pub(crate) type Cascades<T> = [Option<T>; DYNAMIC_GI_MAX_CASCADES];

/// Where a scene's dynamic diffuse GI probes lie: a lattice of probes the
/// game places over the part of its world it wants lit by bounced light, as
/// RTXGI's and Wicked Engine's DDGI volumes are. Each frame traces rays
/// from the probes through the scene, keeping each probe's irradiance and
/// the distances to what surrounds it up to date, and surfaces within the
/// lattice take their indirect diffuse light from the probes about them
/// (`Settings::dynamic_gi` sets how many rays). How the probes are kept up
/// is SGL3D's.
///
/// Probes cost texture memory, a few kilobytes each, and rays each frame:
/// a few for a probe whose light has settled, up to the quality's most
/// while it changes. A spacing of one to a few metres suits rooms and
/// streets; a lattice need not cover the world, and surfaces beyond it keep
/// their other indirect light.
///
/// A scene holds up to `DYNAMIC_GI_MAX_CASCADES` of them as cascades, the
/// finest first: a fine lattice about the camera for alcoves, doorways and
/// corridors within a coarser one over the rooms and streets about them.
/// Each surface takes the finest cascade that reaches it, fading to the next
/// across the finer one's outermost cells, and the cascades share the
/// quality's rays each frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicGiVolume {
    /// The first probe's position: the lattice's corner at its least x, y
    /// and z. Installed again with the same spacing and counts, it scrolls
    /// that volume, from anywhere (`Scene::set_dynamic_gi_volumes`).
    pub origin: Vec3,
    /// The distance between neighbouring probes along each axis, positive.
    pub spacing: Vec3,
    /// How many probes lie along each axis, at least two, and at least five
    /// for a cascade a coarser one follows.
    pub probes: [u32; 3],
}

impl DynamicGiVolume {
    /// Fits a grid to a box in metres about `center`. Each face has room
    /// for scrolling by half a cell and fading to the next cascade over
    /// one cell. Keep the half extents and spacing fixed to follow a camera.
    ///
    /// Returns none for nonfinite positions, nonpositive or nonfinite sizes,
    /// or an unrepresentable grid. Installation checks the device's limits.
    pub fn covering(center: Vec3, half_extent: Vec3, spacing: f32) -> Option<Self> {
        if !center.is_finite()
            || !half_extent.is_finite()
            || half_extent.min_element() <= 0.
            || !spacing.is_finite()
            || spacing <= 0.
        {
            return None;
        }
        let cells = (half_extent.as_dvec3() * (2. / f64::from(spacing))).ceil() + 3.;
        if cells.max_element() >= f64::from(u32::MAX) {
            return None;
        }
        let volume = Self {
            origin: (center.as_dvec3() - cells * (0.5 * f64::from(spacing))).as_vec3(),
            spacing: Vec3::splat(spacing),
            probes: cells.to_array().map(|n| n as u32 + 1),
        };
        let end = volume.end();
        (volume.valid() && volume.origin.cmplt(center).all() && end.cmpgt(center).all())
            .then_some(volume)
    }

    /// The lattice's corner opposite `origin`: its last probe's position.
    pub(crate) fn end(&self) -> Vec3 {
        self.origin + self.spacing * (Vec3::from_array(self.probes.map(|n| n as f32)) - 1.)
    }

    /// Whether its values describe a lattice: finite, with a positive
    /// spacing and at least two probes on each axis.
    pub(crate) fn valid(&self) -> bool {
        self.origin.is_finite()
            && self.spacing.is_finite()
            && self.spacing.cmpgt(Vec3::ZERO).all()
            && self.probes.iter().all(|&n| n >= 2)
            && self.end().is_finite()
    }

    /// Its longest spacing, which orders a stack's cascades.
    pub(crate) fn longest_spacing(&self) -> f32 {
        self.spacing.max_element()
    }
}
