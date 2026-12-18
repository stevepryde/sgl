//! The dynamic GI volumes' placements: a stack of cascades the game installs
//! whole, finest first, each of which the dynamic GI stage keeps probes for
//! and scrolls by whole spacings.
use super::{Scene, SceneError};
use crate::content::dynamic_gi::{Cascades, DYNAMIC_GI_MAX_CASCADES, DynamicGiVolume};
use glam::{DVec3, I64Vec3, Vec3};

/// The fewest probes along each axis of a cascade a coarser one follows: its
/// share is whole over the cells between the half spacing inside each face
/// and the spacing its fade takes (dynamic_gi_sample.wgsl's
/// `ddgi_cascade_share`), which fewer probes would leave no cell for.
const FOLLOWED_PROBES: u32 = 5;

/// An installed volume, its origin in the frame the scene was created in,
/// so a move of the render origin translates it without rounding it again
/// and the stage sees the same placement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct InstalledVolume {
    /// Its first probe's position: the point of its lattice nearest the
    /// origin the game gave.
    pub origin: DVec3,
    pub spacing: Vec3,
    pub probes: [u32; 3],
    /// The lattice it lies on, among every lattice installed: another
    /// spacing or count is another one, whose probes start afresh.
    pub lattice: u64,
    /// The whole spacings its origin has moved along each axis since its
    /// lattice was installed.
    pub scroll: I64Vec3,
    /// The origin the game gave, within half a spacing of `origin` on each
    /// axis. The share of a cascade a coarser one follows fades about it, so
    /// it moves with the game's volume and not by the whole spacings its
    /// probes do.
    pub given: DVec3,
}

/// A volume as a frame packs it: its placement in the scene's render frame,
/// and where its probes are stored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ProbePlacement {
    /// Its lattice: its origin is its first probe's position.
    pub volume: DynamicGiVolume,
    /// Each probe is stored at its lattice coordinate plus this, wrapping
    /// (`ddgi_probe_stored` in shading/dynamic_gi.wgsl), so a scroll moves
    /// no probe: its scroll, modulo the probe counts.
    pub scroll: [u32; 3],
    /// From its origin to the origin the game gave (`InstalledVolume::given`),
    /// in spacings: within half of one on each axis.
    pub fade: Vec3,
}

impl ProbePlacement {
    pub(crate) fn uniform(&self) -> crate::shading::dynamic_gi::CascadeUniform {
        crate::shading::dynamic_gi::CascadeUniform::new(&self.volume, self.scroll, self.fade)
    }
}

impl InstalledVolume {
    /// It as a frame packs it, with its origin in a render frame at
    /// `render_origin`.
    pub fn placement(&self, render_origin: DVec3) -> ProbePlacement {
        ProbePlacement {
            volume: DynamicGiVolume {
                origin: (self.origin - render_origin).as_vec3(),
                spacing: self.spacing,
                probes: self.probes,
            },
            scroll: std::array::from_fn(|axis| {
                self.scroll[axis].rem_euclid(i64::from(self.probes[axis])) as u32
            }),
            fade: ((self.given - self.origin) / self.spacing.as_dvec3()).as_vec3(),
        }
    }

    /// The volume the game gave, with its origin in a render frame at
    /// `render_origin`.
    fn given(&self, render_origin: DVec3) -> DynamicGiVolume {
        DynamicGiVolume {
            origin: (self.given - render_origin).as_vec3(),
            spacing: self.spacing,
            probes: self.probes,
        }
    }

    /// Whether `volume` lies on its lattice wherever its origin is: the same
    /// spacing and counts.
    fn holds(&self, volume: &DynamicGiVolume) -> bool {
        self.spacing == volume.spacing && self.probes == volume.probes
    }

    /// It scrolled to the point of its lattice nearest `given`, an origin in
    /// the frame the scene was created in (RTXGI's scroll anchor).
    fn scrolled_to(&self, given: DVec3) -> Self {
        let steps = (given - self.origin) / self.spacing.as_dvec3();
        let steps = (steps + 0.5).floor().as_i64vec3();
        Self {
            origin: self.origin + steps.as_dvec3() * self.spacing.as_dvec3(),
            scroll: self.scroll + steps,
            given,
            ..*self
        }
    }
}

impl Scene {
    /// Installs the dynamic GI volumes, replacing those installed: the
    /// scene's cascades, at most `DYNAMIC_GI_MAX_CASCADES`, the finest
    /// first, so their longest spacings never fall along the slice. An empty
    /// slice removes them all, and a scene without one pays nothing for it.
    /// A surface takes its bounced light from the first cascade that reaches
    /// it, fading to the next over that cascade's outermost cells, so a
    /// cascade a coarser one follows needs at least five probes on each
    /// axis; past the last cascade it keeps its other indirect light.
    ///
    /// A volume of the same spacing and counts as one installed is that
    /// volume moved, whichever place it has in the slice: its probes lie at
    /// the points of its lattice nearest the origin given, within half a
    /// spacing, so the probes that stay keep what they hold and those that
    /// enter start afresh, as a volume that follows the camera does. Give
    /// the origin unsnapped: a cascade's fade to the next follows the origin
    /// given, so its light moves smoothly while its probes move by whole
    /// spacings. Another spacing or count is another volume, all of whose
    /// probes start afresh, and the others keep theirs. Until a probe has
    /// been traced it lights nothing, and surfaces about it take the next
    /// cascade or keep their other indirect light.
    ///
    /// Installing the same placements again changes nothing, and
    /// `Scene::move_origin` translates the volumes with everything else,
    /// their probes kept. Fails with `SceneError::InvalidDynamicGiVolume`
    /// for more volumes than the most, a placement that is not a lattice,
    /// cascades out of order or a followed cascade of fewer than five probes
    /// on an axis, and with `SceneError::DeviceLimit` where a volume's
    /// probes would exceed the device's texture or buffer limits; either
    /// keeps the installed volumes.
    pub fn set_dynamic_gi_volumes(
        &mut self,
        device: &wgpu::Device,
        volumes: &[DynamicGiVolume],
    ) -> Result<(), SceneError> {
        let followed = &volumes[..volumes.len().saturating_sub(1)];
        if volumes.len() > DYNAMIC_GI_MAX_CASCADES
            || volumes.iter().any(|volume| !volume.valid())
            || volumes
                .windows(2)
                .any(|pair| pair[1].longest_spacing() < pair[0].longest_spacing())
            || followed
                .iter()
                .any(|volume| volume.probes.iter().any(|&n| n < FOLLOWED_PROBES))
        {
            return Err(SceneError::InvalidDynamicGiVolume);
        }
        let limits = device.limits();
        if volumes
            .iter()
            .any(|volume| !crate::shading::dynamic_gi::fits(volume.probes, &limits))
        {
            return Err(SceneError::DeviceLimit);
        }
        let given = |volume: &DynamicGiVolume| volume.origin.as_dvec3() + self.origin();
        let mut installed: Cascades<InstalledVolume> = [None; DYNAMIC_GI_MAX_CASCADES];
        let mut claimed = [false; DYNAMIC_GI_MAX_CASCADES];
        // A volume keeps its place's lattice where that holds it.
        for (index, volume) in volumes.iter().enumerate() {
            if let Some(current) = self.dynamic_gi[index].filter(|current| current.holds(volume)) {
                installed[index] = Some(current.scrolled_to(given(volume)));
                claimed[index] = true;
            }
        }
        // Else another place's that no volume kept, the nearest; else a new
        // one.
        for (index, volume) in volumes.iter().enumerate() {
            if installed[index].is_some() {
                continue;
            }
            let moved = (0..DYNAMIC_GI_MAX_CASCADES)
                .filter(|&from| !claimed[from])
                .filter_map(|from| Some((from, self.dynamic_gi[from]?)))
                .filter(|(_, current)| current.holds(volume))
                .map(|(from, current)| {
                    let moved = current.scrolled_to(given(volume));
                    let steps = (moved.scroll - current.scroll).abs().element_sum();
                    (steps, from, moved)
                })
                .min_by_key(|&(steps, from, _)| (steps, from));
            installed[index] = Some(match moved {
                Some((_, from, moved)) => {
                    claimed[from] = true;
                    moved
                }
                None => InstalledVolume {
                    origin: given(volume),
                    spacing: volume.spacing,
                    probes: volume.probes,
                    lattice: super::next_generation(),
                    scroll: I64Vec3::ZERO,
                    given: given(volume),
                },
            });
        }
        *self.dynamic_gi = installed;
        Ok(())
    }

    /// The installed dynamic GI volumes, finest first, each as the game gave
    /// it, in the scene's render frame. A volume's probes lie at the points
    /// of its lattice nearest, within half a spacing of its origin.
    pub fn dynamic_gi_volumes(&self) -> impl ExactSizeIterator<Item = DynamicGiVolume> + '_ {
        let count = self.dynamic_gi.iter().flatten().count();
        self.dynamic_gi[..count]
            .iter()
            .map(|volume| volume.expect("a filled slot").given(self.origin()))
    }

    /// Index of the finest installed probe grid enclosing `point` in render
    /// coordinates, accounting for lattice snapping. None outside every
    /// grid. This measures placement only, regardless of occlusion, probe
    /// activity, cascade fading or whether a view runs dynamic GI.
    pub fn dynamic_gi_coverage(&self, point: Vec3) -> Option<usize> {
        self.dynamic_gi.iter().flatten().position(|installed| {
            let grid = installed.placement(self.origin()).volume;
            point.cmpge(grid.origin).all() && point.cmple(grid.end()).all()
        })
    }

    /// The installed dynamic GI volumes as a frame packs them.
    pub(crate) fn dynamic_gi_placements(&self) -> Cascades<ProbePlacement> {
        self.dynamic_gi
            .map(|volume| volume.map(|volume| volume.placement(self.origin())))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "dynamic_gi_tests.rs"]
mod tests;
