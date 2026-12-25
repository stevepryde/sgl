use super::voxel::buffers::{DirtyBrick, SectionRef};
use crate::{
    FrameInput, Scene, content::identity::Identity, scene::mesh_ranges::INDICES_PER_LEAF,
    scene::static_edits::posed_bounds, settings::RenderPreset, shading::dynamic_gi::*,
};
use glam::{DVec3, I64Vec3, UVec3, Vec3};

const VOXEL_EPS: f32 = 16. * f32::EPSILON;
const MAX_CASCADES: usize = 4;

/// Stack-resident dirty-brick acceleration for CPU section culling (AR-14).
/// Each cascade has at most (48/8)^3 = 216 bricks, fitting in 4 u64 words.
#[derive(Clone, Copy)]
struct DirtyCascade {
    active: bool,
    side: u32,
    n: f32,
    cell: f32,
    origin: Vec3,
    bounds: [Vec3; 2],
    mask: [u64; 4],
}
impl Default for DirtyCascade {
    fn default() -> Self {
        Self {
            active: false,
            side: 0,
            n: 0.,
            cell: 1.,
            origin: Vec3::ZERO,
            bounds: [Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)],
            mask: [0; 4],
        }
    }
}
struct DirtySet {
    cascades: [DirtyCascade; MAX_CASCADES],
    count: usize,
}
impl DirtySet {
    fn build(g: &VoxelGiUniform, dirty: &[DirtyBrick]) -> Self {
        let mut set = Self {
            cascades: [DirtyCascade::default(); MAX_CASCADES],
            count: g.count as usize,
        };
        let side = g.n / BRICK;
        for (c, slot) in set.cascades.iter_mut().take(set.count).enumerate() {
            let grid = g.cascades[c];
            slot.side = side;
            slot.n = g.n as f32;
            slot.cell = grid.cell;
            slot.origin = Vec3::from_array(grid.origin);
        }
        for brick in dirty {
            let c = brick.cascade as usize;
            let slot = &mut set.cascades[c];
            let bx = brick.base[0] / BRICK;
            let by = brick.base[1] / BRICK;
            let bz = brick.base[2] / BRICK;
            let bit = (bx + slot.side * (by + slot.side * bz)) as usize;
            slot.mask[bit / 64] |= 1u64 << (bit % 64);
            let lo = slot.origin + UVec3::from_array(brick.base).as_vec3() * slot.cell;
            let hi = lo + Vec3::splat(BRICK as f32 * slot.cell);
            slot.bounds[0] = slot.bounds[0].min(lo);
            slot.bounds[1] = slot.bounds[1].max(hi);
            slot.active = true;
        }
        set
    }

    fn overlaps_world(&self, bounds: [Vec3; 2]) -> bool {
        let ext = (bounds[1] - bounds[0]) * 0.5;
        for c in 0..self.count {
            let slot = &self.cascades[c];
            if !slot.active {
                continue;
            }
            // Conservative 2x VOXEL_EPS margin matching sections.wgsl so CPU
            // culling never rejects a section the GPU kernel would keep.
            let reach = ext / slot.cell + Vec3::splat(0.5 * BRICK as f32);
            let pad = (reach + Vec3::splat(slot.n)) * (2. * VOXEL_EPS * slot.cell)
                + Vec3::splat(1e-4 * slot.cell);
            let lo = bounds[0] - pad;
            let hi = bounds[1] + pad;
            if hi.cmplt(slot.bounds[0]).any() || lo.cmpgt(slot.bounds[1]).any() {
                continue;
            }
            let brick_span = BRICK as f32 * slot.cell;
            let inv = 1. / brick_span;
            let max_i = (slot.side - 1) as i32;
            let b0 = ((lo - slot.origin) * inv)
                .floor()
                .as_ivec3()
                .clamp(glam::IVec3::ZERO, glam::IVec3::splat(max_i));
            let b1 = ((hi - slot.origin) * inv)
                .floor()
                .as_ivec3()
                .clamp(glam::IVec3::ZERO, glam::IVec3::splat(max_i));
            let side = slot.side as usize;
            let x_bits = ((1u64 << (b1.x - b0.x + 1)) - 1) << b0.x;
            for bz in b0.z as usize..=b1.z as usize {
                for by in b0.y as usize..=b1.y as usize {
                    let row = (by + side * bz) * side;
                    let w = row / 64;
                    let s = row % 64;
                    let hit = (slot.mask[w] & (x_bits << s)) != 0
                        || (s + side > 64
                            && w + 1 < 4
                            && (slot.mask[w + 1] & (x_bits >> (64 - s))) != 0);
                    if hit {
                        return true;
                    }
                }
            }
        }
        false
    }
}

#[derive(Clone, Copy)]
pub(super) struct Inputs {
    lighting: Lighting,
    pub reuse: bool,
    pub scene: u64,
    pub tier: RenderPreset,
    pub eye: DVec3,
    pub placement: Placement,
    pub(super) revision: u64,
    pub(super) light_revision: u64,
    pub(super) mask: u32,
    pub output: usize,
}
// Compare the actual frame inputs. Scene edits use a revision so a
// light or decal changed in place invalidates even an unmoved lattice.
#[derive(Clone, Copy, PartialEq)]
struct Lighting {
    local_lights: bool,
    revision: u64,
    layer: Option<crate::scene::sky_layers::Key>,
    directional: [Option<crate::DirectionalLight>; 2],
    sky: crate::FrameEnvironment,
    ambient: crate::HemisphereLight,
    diffuse: crate::EnvironmentLight,
}
impl Inputs {
    pub fn unchanged(&self, old: Self) -> bool {
        self.mask == old.mask
            && self.lighting == old.lighting
            && self.placement.cells == old.placement.cells
            && self.placement.uniform.n == old.placement.uniform.n
            && self.placement.uniform.count == old.placement.uniform.count
            && self.placement.uniform.cascades == old.placement.uniform.cascades
    }

    pub fn new(scene: &Scene, input: &FrameInput, tier: RenderPreset, local_lights: bool) -> Self {
        let eye = scene.origin() + input.camera.eye.as_dvec3();
        Self {
            lighting: Lighting {
                local_lights,
                revision: scene.gi_lighting,
                layer: scene.applied_sky_layer(input).map(|(key, _)| key),
                directional: input.directional_lights,
                sky: input.environment,
                ambient: input.hemisphere_light,
                diffuse: input.diffuse_environment,
            },
            reuse: false,
            scene: scene.id,
            tier,
            eye,
            placement: Grid::new(tier).placement(eye, scene.origin()),
            revision: scene.gi_edits.revision(),
            light_revision: scene.gi_light_edits.revision(),
            mask: input.visibility_mask,
            output: 0,
        }
    }
}

#[derive(Default)]
pub(super) struct Planner {
    pub dirty: Vec<DirtyBrick>,
    pub relight: Vec<DirtyBrick>,
    pub relight_all: bool,
    pub structural_dirty: bool,
    pub sections: Vec<SectionRef>,
    pub scrolled: u32,
    visibility: Vec<[Vec3; 2]>,
}
impl Planner {
    pub fn sections(&mut self, scene: &Scene, g: &VoxelGiUniform, mask: u32) {
        self.sections.clear();
        let dirty = DirtySet::build(g, &self.dirty);
        for (id, instance) in scene.instances.slots.iter() {
            if !instance.gi_visible() {
                continue;
            }
            let model = scene.drawn_model(instance.state.model);
            let pose = instance.state.pose;
            let rigid = instance.displaced().is_none() && instance.deformation.is_none();
            if !dirty.overlaps_world(posed_bounds(instance.ray_bounds(model), pose)) {
                continue;
            }
            let displaced = instance.displaced().map_or(0, |p| p.vertices());
            let object = id.index() as u32;
            for (index, mesh) in model.meshes.iter().enumerate() {
                let material = scene.drawn_material(mesh.material);
                let m = &material.values;
                if m.transmissive()
                    || mesh.ray_class == crate::scene::ray_class::RayClass::None
                    || !material.enabled(Some(mask))
                {
                    continue;
                }
                let mesh_word = model.ray.mesh_word(index);
                if rigid {
                    let nodes = &mesh.ranges.nodes;
                    let mut at = 0;
                    while at < nodes.len() {
                        let node = &nodes[at];
                        if !dirty.overlaps_world(posed_bounds(node.bounds, pose)) {
                            at = node.end;
                            continue;
                        }
                        if node.end == at + 1 {
                            self.sections.push(SectionRef {
                                object,
                                mesh: mesh_word,
                                section: node.indices.start / INDICES_PER_LEAF as u32,
                                displaced: 0,
                            });
                        }
                        at += 1;
                    }
                } else {
                    self.sections.extend(SectionRef::of(
                        object,
                        mesh_word,
                        &mesh.ranges,
                        displaced,
                    ));
                }
            }
        }
    }
    pub fn plan(&mut self, scene: &Scene, next: &Inputs, old: Option<Inputs>) {
        self.dirty.clear();
        self.relight.clear();
        self.relight_all = false;
        self.structural_dirty = false;
        self.scrolled = 0;
        let g = next.placement.uniform;
        let old = old.filter(|i| i.scene == next.scene && i.tier == next.tier);
        self.visibility.clear();
        if let Some(i) = old.filter(|i| i.mask != next.mask) {
            for (_, instance) in scene.instances.slots.iter() {
                if !instance.gi_visible() {
                    continue;
                }
                let model = scene.drawn_model(instance.state.model);
                for (index, mesh) in model.meshes.iter().enumerate() {
                    let m = scene.drawn_material(mesh.material);
                    if m.enabled(Some(i.mask)) != m.enabled(Some(next.mask))
                        && let Some(bounds) = instance.mesh_bounds(model, index)
                    {
                        self.visibility
                            .push(crate::scene::static_edits::posed_bounds(
                                instance.ray_edit_bounds(bounds),
                                instance.state.pose,
                            ));
                    }
                }
            }
        }
        let edits = old.and_then(|i| scene.gi_edits.since(i.revision));
        let light_edits = old.and_then(|i| scene.gi_light_edits.since(i.light_revision));
        let base_global_relight = old
            .is_none_or(|i| i.lighting != next.lighting || i.mask != next.mask)
            || edits.is_none()
            || light_edits.is_none();
        let mut structural_dirty = false;
        let mut outer_scrolled = false;
        for c in 0..g.count as usize {
            let grid = g.cascades[c];
            let delta = old.map(|i| next.placement.cells[c] - i.placement.cells[c]);
            for z in (0..g.n).step_by(BRICK as usize) {
                for y in (0..g.n).step_by(BRICK as usize) {
                    for x in (0..g.n).step_by(BRICK as usize) {
                        let base = UVec3::new(x, y, z);
                        let entering = delta.is_some_and(|d| {
                            let q = base.as_i64vec3() + d;
                            q.cmplt(I64Vec3::ZERO).any()
                                || q.cmpge(I64Vec3::splat(i64::from(g.n))).any()
                        });
                        let lo = Vec3::from_array(grid.origin) + base.as_vec3() * grid.cell;
                        let hi = lo + Vec3::splat(BRICK as f32 * grid.cell);
                        if entering {
                            self.scrolled += 1;
                            if c + 1 == g.count as usize {
                                outer_scrolled = true;
                            }
                        }
                        let brick = DirtyBrick {
                            base: base.to_array(),
                            cascade: c as u32,
                        };
                        let mut hit_structural = false;
                        let mut hit_surface = false;
                        if let Some(changes) = edits.clone() {
                            for e in changes {
                                if e.bounds[0].cmple(hi).all() && e.bounds[1].cmpge(lo).all() {
                                    if e.structural {
                                        hit_structural = true;
                                        break;
                                    }
                                    hit_surface = true;
                                }
                            }
                        } else {
                            hit_structural = true;
                        }
                        let hit_visibility = self
                            .visibility
                            .iter()
                            .any(|bounds| bounds[0].cmple(hi).all() && bounds[1].cmpge(lo).all());
                        if hit_structural || hit_visibility {
                            structural_dirty = true;
                        }
                        if entering || hit_structural || hit_surface || hit_visibility {
                            self.dirty.push(brick);
                        }
                        if !base_global_relight
                            && !structural_dirty
                            && (entering
                                || hit_surface
                                || light_edits.clone().is_some_and(|mut changes| {
                                    changes.any(|e| {
                                        e.bounds[0].cmple(hi).all() && e.bounds[1].cmpge(lo).all()
                                    })
                                }))
                        {
                            self.relight.push(brick);
                        }
                    }
                }
            }
        }
        self.structural_dirty = structural_dirty;
        self.relight_all = base_global_relight || structural_dirty || outer_scrolled;
        if self.relight_all {
            self.relight.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_set_tracks_every_brick_across_64_bit_word_boundaries() {
        let grid = Grid::new(RenderPreset::High);
        let placement = grid.placement(DVec3::ZERO, DVec3::ZERO);
        let g = placement.uniform;
        let side = g.n / BRICK;
        assert_eq!(side, 6);
        let c = 0usize;
        let cell = g.cascades[c].cell;
        let origin = Vec3::from_array(g.cascades[c].origin);
        let brick_span = BRICK as f32 * cell;
        for bz in 0..side {
            for by in 0..side {
                for bx in 0..side {
                    let dirty = [DirtyBrick {
                        base: [bx * BRICK, by * BRICK, bz * BRICK],
                        cascade: c as u32,
                    }];
                    let set = DirtySet::build(&g, &dirty);
                    let centre =
                        origin + (Vec3::new(bx as f32, by as f32, bz as f32) + 0.5) * brick_span;
                    let half = Vec3::splat(0.1 * cell);
                    assert!(
                        set.overlaps_world([centre - half, centre + half]),
                        "missed dirty brick ({bx},{by},{bz})"
                    );
                    let other_x = (bx + 1) % side;
                    let miss = origin
                        + (Vec3::new(other_x as f32, by as f32, bz as f32) + 0.5) * brick_span;
                    assert!(
                        !set.overlaps_world([miss - half, miss + half]),
                        "false positive on clean brick ({other_x},{by},{bz}) vs ({bx},{by},{bz})"
                    );
                }
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn sub_brick_camera_motion_keeps_inputs_unchanged() {
        let Some((device, queue)) = crate::test_support::device() else {
            return;
        };
        let scene = Scene::new(&device, &queue);
        let mut a_in = FrameInput::new(crate::Camera {
            view: glam::Mat4::IDENTITY,
            projection: crate::perspective(1., 1., 0.1),
            eye: Vec3::ZERO,
        });
        let mut b_in = a_in;
        b_in.camera.eye = Vec3::new(0.1, 0.0, -0.1);
        let a = Inputs::new(&scene, &a_in, RenderPreset::High, true);
        let b = Inputs::new(&scene, &b_in, RenderPreset::High, true);
        assert_eq!(a.placement.cells, b.placement.cells);
        assert!(b.unchanged(a));

        a_in.camera.eye = Vec3::new(4.0, 0.0, 0.0);
        let c = Inputs::new(&scene, &a_in, RenderPreset::High, true);
        assert!(!c.unchanged(a));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn surface_only_and_out_of_range_gi_edits_avoid_global_relight() {
        let Some((device, queue)) = crate::test_support::device() else {
            return;
        };
        let mut scene = Scene::new(&device, &queue);
        let frame = FrameInput::new(crate::Camera {
            view: glam::Mat4::IDENTITY,
            projection: crate::perspective(1., 1., 0.1),
            eye: Vec3::ZERO,
        });
        let old = Inputs::new(&scene, &frame, RenderPreset::High, true);

        // Out-of-range structural edit touches no brick and does not trigger global relight.
        scene
            .gi_edits
            .record([Vec3::splat(500.), Vec3::splat(501.)]);
        let next = Inputs::new(&scene, &frame, RenderPreset::High, true);
        let mut planner = Planner::default();
        planner.plan(&scene, &next, Some(old));
        assert!(planner.dirty.is_empty());
        assert!(planner.relight.is_empty());
        assert!(!planner.relight_all);
        assert!(!planner.structural_dirty);

        // In-range surface-only (emission/albedo) edit dirties and relights only touched bricks.
        let prev = next;
        scene
            .gi_edits
            .record_surface([Vec3::new(0.2, 0.2, 0.2), Vec3::new(0.4, 0.4, 0.4)]);
        let next = Inputs::new(&scene, &frame, RenderPreset::High, true);
        planner.plan(&scene, &next, Some(prev));
        assert!(!planner.dirty.is_empty());
        assert_eq!(planner.dirty.len(), planner.relight.len());
        assert!(!planner.relight_all);
        assert!(!planner.structural_dirty);

        // In-range structural edit sets structural_dirty and relight_all.
        let prev = next;
        scene
            .gi_edits
            .record([Vec3::new(0.2, 0.2, 0.2), Vec3::new(0.4, 0.4, 0.4)]);
        let next = Inputs::new(&scene, &frame, RenderPreset::High, true);
        planner.plan(&scene, &next, Some(prev));
        assert!(!planner.dirty.is_empty());
        assert!(planner.structural_dirty);
        assert!(planner.relight_all);
        assert!(planner.relight.is_empty());
    }
}
