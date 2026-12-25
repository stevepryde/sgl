//! The scene's render origin (the architecture's "Render origin"): where the
//! frame its positions are expressed in lies in the frame the scene was
//! created in, and `Scene::move_origin`, which translates every position the
//! scene retains into a new one. It is an edit, not a static edit: it
//! records no bounds, makes no local-light shadow cache stale, writes no
//! motion and cuts no history (directional shadow cascade reuse keys on
//! `origin_revision` so translated `f32` poses redraw cleanly). Renderers
//! carry the origin with their histories and translate what they retain by
//! the difference.
use super::{Scene, SceneError};
use glam::{DVec3, Mat4, Vec3, Vec3Swizzles};

/// `pose` in a render frame whose origin lies `by` from its own: its
/// translation less `by`, rounded once.
pub(crate) fn translated(pose: Mat4, by: Vec3) -> Mat4 {
    Mat4::from_translation(-by) * pose
}

impl Scene {
    /// Moves the scene's render origin to `to`, a finite position in the
    /// current render frame, exactly as given: every position the scene
    /// holds becomes what it was less `to`, and from then on the game
    /// expresses the camera, the frame input and what it edits in the new
    /// frame. A game whose world is larger than `f32` renders precisely
    /// keeps its own coordinates and moves the origin to stay near what it
    /// renders, chunk-aligned in a streamed world. Instances keep their
    /// motion, local-light shadow caches and histories stay valid, directional
    /// cascades redraw after an origin move, and a game that never moves the
    /// origin pays nothing. A move that would carry a
    /// position the scene holds past `f32`'s range fails with
    /// `SceneError::InvalidOrigin` and changes nothing.
    pub fn move_origin(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        to: Vec3,
    ) -> Result<(), SceneError> {
        if !to.is_finite() || !self.moves_finitely(to) {
            return Err(SceneError::InvalidOrigin);
        }
        if to == Vec3::ZERO {
            return Ok(());
        }
        // Light grid and dynamic GI origins stay in the frame the scene was created in,
        // so they translate with the sum.
        self.origin += to.as_dvec3();
        for (_, p) in self.scatter.iter_mut() {
            p.rebase(queue, to);
        }
        self.origin_revision += 1;
        if let Some(s) = &mut self.caustics {
            s.config.origin -= to;
        }
        self.instances
            .move_origin(to, &self.models, &mut self.ray_instances);
        self.ray_instances.rebuild_statics();
        self.footprints.move_origin(to);
        self.static_edits.move_origin(to);
        self.gi_edits.move_origin(to);
        self.gi_light_edits.move_origin(to);
        let decals = &self.decals;
        self.lights
            .move_origin(queue, to, &super::lights::cookie_rects(decals));
        self.decals.move_origin(to);
        self.planar_reflectors.move_origin(to);
        if let Some(m) = &mut self.water_medium {
            m.bounds = m.bounds.map(|p| p - to);
            m.field_origin = m.field_origin.map(|p| p - to.xz());
        }
        self.transient.move_origin(queue, to);
        self.sprites.move_origin(queue, to);
        for (_, pool) in self.particles.iter_mut() {
            pool.move_origin(to);
        }
        if let Some(probes) = &mut self.probes {
            probes.move_origin(device, to);
            // Group 0 binds the probes' metadata.
            self.resources = super::next_generation();
        }
        Ok(())
    }

    /// Whether moving the origin to `to` keeps every position the scene
    /// translates finite: each owner checks what its `move_origin`
    /// translates, with its own arithmetic, before any of them changes.
    fn moves_finitely(&self, to: Vec3) -> bool {
        self.caustics
            .as_ref()
            .is_none_or(|s| (s.config.origin - to).is_finite())
            && self
                .light_grid()
                .is_none_or(|grid| (grid.origin - to).is_finite())
            && self.instances.moves_finitely(to)
            && self.scatter.iter().all(|(_, p)| p.fits_origin(to))
            && self.footprints.moves_finitely(to)
            && self.static_edits.moves_finitely(to)
            && self.lights.moves_finitely(to)
            && self.decals.moves_finitely(to)
            && self.planar_reflectors.moves_finitely(to)
            && self.water_medium.is_none_or(|m| {
                m.bounds.iter().all(|&p| (p - to).is_finite())
                    && m.field_origin.is_none_or(|p| (p - to.xz()).is_finite())
            })
            && self.transient.moves_finitely(to)
            && self.sprites.moves_finitely(to)
            && self
                .particles
                .iter()
                .all(|(_, pool)| pool.moves_finitely(to))
            && self
                .probes
                .as_ref()
                .is_none_or(|probes| probes.moves_finitely(to))
    }

    /// Where the render origin lies in the frame the scene was created in:
    /// the sum of its moves.
    pub(crate) fn origin(&self) -> DVec3 {
        self.origin
    }

    /// Revision incremented by every successful nonzero `move_origin`.
    pub(crate) fn origin_revision(&self) -> u64 {
        self.origin_revision
    }
}
