//! Which light each slot of the shadow mask holds (the architecture's
//! Ray-traced shadows). Slot 0 is the directional light with the frame's
//! cascades; slots 1 to 15 go to the casting local lights the local-light
//! atlas places, in its ranking, largest screen coverage first. A light
//! keeps its slot while the atlas places it, as it keeps its atlas slots,
//! so a slot's history is one light's; a freed slot goes to the
//! highest-ranked light without one, and its history restarts. Wicked
//! Engine's slot is a light's index among the first sixteen of its sorted
//! entity array (2ff1d9e `screenspaceshadowCS.hlsl` 76–84); SGL3D's lights
//! have no such order. Each held slot's bit in the table's `baked` says
//! whether its light is baked, as the scene holds it this frame; a slot
//! whose light turns baked or live restarts too, since its history then
//! records another set of receivers' rays.
//!
//! A baked light takes a slot only while its range reaches a receiver the
//! camera may draw an opaque or masked surface of (`SlotLights::fill`,
//! #1079): only such a surface reads a baked light's slot, one that takes
//! baked lights (baked_lighting.wgsl `takes_baked_lights`), so a baked
//! light out of reach of them all would fill a slot, and its word's
//! denoiser chain, that nothing reads. It returns as a newcomer when a
//! receiver comes within its range, where its light is still nothing.
use crate::content::identity::{Identity, LightId};
use crate::content::light::Light;
use crate::scene::static_edits::{posed_bounds, posed_grown};
use crate::shading::lights::SHADOW_OPACITY_CUTOFF;
use crate::shading::shadow_mask::{
    RT_SHADOW_LIGHTS, SHADOW_MASK_DIRECTIONAL, SHADOW_MASK_EMPTY, ShadowMaskSlots,
};
use crate::shading::uniforms::FrameValues;
use crate::view::ViewData;
use crate::view::culling::Frustum;
use crate::view::population::within;
use glam::{Mat3, Mat4, Vec3};

/// The lights a frame's slots may hold: the directional light with the
/// frame's cascades, by its index in `FrameInput::directional_lights`, and
/// the casting local lights the atlas placed, best first, each with whether
/// it is baked (`Light::baked`); each only with a shadow above the opacity
/// cutoff, which lighting looks up, and a baked one only within reach of a
/// receiver the camera may draw (`fill`).
#[derive(Clone, Debug, Default)]
pub(crate) struct SlotLights {
    pub directional: Option<usize>,
    pub local: Vec<SlotLight>,
    /// The baked lights no receiver is yet found within reach of, while
    /// `fill` looks, each with its position and range: storage it keeps
    /// from frame to frame (AR-14), which no stage reads.
    pub unreached: Vec<(LightId, Vec3, f32)>,
}

/// A local light a slot may hold, and whether it is baked
/// (`Light::baked`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotLight {
    pub id: LightId,
    pub baked: bool,
}

/// Bounds that hold the sphere about `bounds` (a model's space) posed by
/// `pose`, each side grown by `grow` in that space: a centre and a radius,
/// which a light's range is tested against before the instance's posed
/// box is found. The radius takes the pose's Frobenius norm, no less than
/// its largest stretch, and a share more than `f32` rounds either by.
fn posed_sphere(bounds: [Vec3; 2], pose: Mat4, grow: f32) -> (Vec3, f32) {
    let centre = pose.transform_point3((bounds[0] + bounds[1]) * 0.5);
    let half = (bounds[1] - bounds[0]) * 0.5 + Vec3::splat(grow);
    let linear = Mat3::from_mat4(pose);
    let stretch = (linear.x_axis.length_squared()
        + linear.y_axis.length_squared()
        + linear.z_axis.length_squared())
    .sqrt();
    let radius = half.length() * stretch;
    (
        centre,
        radius + (radius + centre.abs().max_element()) * 1e-5,
    )
}

impl SlotLights {
    /// Becomes the lights of a frame of `scene` seen as `input`, whose
    /// frame data is `values`, with the local lights the atlas placed
    /// `ranked`, in the storage it holds, which grows only past the most
    /// lights a frame has ranked (AR-14).
    pub fn fill(
        &mut self,
        input: &crate::FrameInput,
        values: &FrameValues,
        scene: &crate::Scene,
        ranked: &[LightId],
        baked_lighting_enabled: bool,
    ) {
        self.directional = crate::view::directional_shadow(input, input.camera.eye)
            .map(|(index, _)| index)
            .filter(|&index| {
                values.frame.directional_lights[index].shadow_opacity > SHADOW_OPACITY_CUTOFF
            });
        self.rank(
            ranked
                .iter()
                .filter_map(|&id| Some((id, scene.light(id).ok()?))),
        );
        if self.unreached.is_empty() {
            return;
        }
        // The receivers: the visible instances, each by the sphere about
        // it and, where a baked light comes near that, its posed bounds,
        // grown by what its materials' shaders may move it, where the
        // frame's mask enables a lit opaque or masked mesh of it that takes
        // baked lights (`baked_lighting.wgsl` `takes_baked_lights`). A
        // blended surface takes its shadows from the maps, whatever the
        // slots hold, and a static mesh backed by a lightmap or
        // irradiance-atlas chart never evaluates baked lights while baked
        // lighting is active.
        let mask = Some(values.frame.visibility_mask);
        let baked_on = baked_lighting_enabled
            && (values.frame.flags & crate::shading::uniforms::FRAME_BAKED_LIGHTING) != 0;
        let atlas_on = (values.frame.flags & crate::shading::uniforms::FRAME_IRRADIANCE_ATLAS) != 0;
        // The most any material's shader moves its surface, which the
        // sphere about an instance is grown by before its own meshes' are
        // read.
        let moved = scene
            .materials
            .slots
            .iter()
            .map(|(_, material)| material.displacement_bound())
            .fold(0., f32::max);
        let receivers = scene
            .instances
            .slots
            .iter()
            .filter(|(_, instance)| instance.state.visible)
            .map(|(_, instance)| {
                let model = scene.drawn_model(instance.state.model);
                let pose = instance.state.pose;
                let bounds = instance.bounds(model);
                let is_static = instance.mobility == crate::Mobility::Static;
                let posed = move || {
                    let mut grow = None::<f32>;
                    for mesh in &model.meshes {
                        if mesh.count == 0 {
                            continue;
                        }
                        let material = scene.drawn_material(mesh.material);
                        if !material.enabled(mask)
                            || material.values.unlit
                            || instance.draws_blended(&material.values)
                        {
                            continue;
                        }
                        if is_static
                            && baked_on
                            && (material.is_lightmapped()
                                || (atlas_on
                                    && mesh.atlas_charted
                                    && mesh.lods.iter().all(|lod| {
                                        scene
                                            .drawn_model(lod.model)
                                            .meshes
                                            .get(lod.mesh)
                                            .is_some_and(|m| m.atlas_charted)
                                    })))
                        {
                            continue;
                        }
                        grow = Some(grow.unwrap_or(0.).max(material.displacement_bound()));
                    }
                    Some(posed_grown(posed_bounds(bounds, pose), pose, grow?))
                };
                (posed_sphere(bounds, pose, moved), posed)
            });
        let frustum = ViewData::camera(values.view).frustum(Mat4::IDENTITY);
        self.reach(&frustum, receivers);
    }

    /// Takes `lights`, the casting local lights the atlas placed, best
    /// first, for its local lights: those with a shadow above the opacity
    /// cutoff, the baked ones of them `unreached` until `reach` finds a
    /// receiver within their range.
    fn rank<'a>(&mut self, lights: impl Iterator<Item = (LightId, &'a Light)>) {
        self.local.clear();
        self.unreached.clear();
        for (id, light) in lights {
            if light.shadow_opacity <= SHADOW_OPACITY_CUTOFF {
                continue;
            }
            self.local.push(SlotLight {
                id,
                baked: light.baked,
            });
            if light.baked {
                self.unreached.push((id, light.position, light.range));
            }
        }
    }

    /// Leaves out of its local lights the baked ones (`rank`'s
    /// `unreached`) whose range reaches none of `receivers` within the
    /// view's clip volume `frustum`. A receiver is something the camera
    /// may draw an opaque or masked surface of: a sphere that holds it
    /// (centre and radius), and its world bounds, found only where a light
    /// still unreached comes near the sphere, none where it turns out to
    /// draw no such surface.
    ///
    /// Where that would leave no slot a light, the best-ranked light keeps
    /// its own: the stage then runs in the frames it would with every
    /// baked light (`renderer::effective::shadow_stages`), so a receiver
    /// coming within reach of one neither restarts the stage nor changes
    /// the opaque stage's form.
    fn reach<R: FnOnce() -> Option<[Vec3; 2]>>(
        &mut self,
        frustum: &Frustum,
        receivers: impl Iterator<Item = ((Vec3, f32), R)>,
    ) {
        for ((centre, radius), posed) in receivers {
            if self.unreached.is_empty() {
                return;
            }
            let near = |&(_, position, range): &(LightId, Vec3, f32)| {
                let reach = radius + range;
                centre.distance_squared(position) <= reach * reach
            };
            if !self.unreached.iter().any(near) {
                continue;
            }
            let Some(posed) = posed() else {
                continue;
            };
            let reached =
                |&(_, position, range): &(LightId, Vec3, f32)| within(posed, (position, range));
            if self.unreached.iter().any(reached) && frustum.reaches(posed) {
                self.unreached.retain(|light| !reached(light));
            }
        }
        let Some(&best) = self.local.first().filter(|_| !self.unreached.is_empty()) else {
            return;
        };
        let unreached = &self.unreached;
        self.local
            .retain(|light| !unreached.iter().any(|&(id, ..)| id == light.id));
        if self.is_empty() {
            self.local.push(best);
        }
    }

    /// Whether no slot holds a light.
    pub fn is_empty(&self) -> bool {
        self.directional.is_none() && self.local.is_empty()
    }
}

/// The slots' lights, kept from frame to frame.
#[derive(Clone, Debug, Default)]
pub(crate) struct Slots {
    /// Slot 0's light: the shadowed directional light's index in
    /// `FrameInput::directional_lights`.
    directional: Option<usize>,
    /// Slots 1 to 15's lights, at their slot less one.
    local: [Option<LightId>; RT_SHADOW_LIGHTS - 1],
    /// The last table's `baked` bits.
    baked: u32,
}

impl Slots {
    /// This frame's slot table, for the shadowed directional light
    /// `directional` (by its index in `FrameInput::directional_lights`) and
    /// the local lights the atlas placed, `ranked` best first, each with
    /// whether it is baked. A slot whose light changed, or turned baked or
    /// live, restarts its history.
    pub fn assign(&mut self, directional: Option<usize>, ranked: &[SlotLight]) -> ShadowMaskSlots {
        let mut restart = 0;
        if directional.is_some() && directional != self.directional {
            restart |= 1;
        }
        self.directional = directional;
        let placed = |light: LightId| ranked.iter().any(|ranked| ranked.id == light);
        // A light keeps its slot while the atlas places it.
        for held in &mut self.local {
            if held.is_some_and(|light| !placed(light)) {
                *held = None;
            }
        }
        // The free slots, lowest first, go to the highest-ranked lights
        // without one.
        let held = self.local;
        let mut newcomers = ranked
            .iter()
            .filter(|ranked| !held.contains(&Some(ranked.id)));
        for (slot, held) in self.local.iter_mut().enumerate() {
            if held.is_some() {
                continue;
            }
            let Some(newcomer) = newcomers.next() else {
                break;
            };
            *held = Some(newcomer.id);
            restart |= 1 << (slot + 1);
        }
        let mut keys = [SHADOW_MASK_EMPTY; RT_SHADOW_LIGHTS];
        if directional.is_some() {
            keys[0] = SHADOW_MASK_DIRECTIONAL;
        }
        let (mut held, mut baked) = (0, 0);
        for (slot, light) in self.local.iter().enumerate() {
            if let Some(light) = light {
                keys[slot + 1] = u32::try_from(light.index()).expect("light indices fit in u32");
                held |= 1 << (slot + 1);
                if ranked
                    .iter()
                    .any(|ranked| ranked.id == *light && ranked.baked)
                {
                    baked |= 1 << (slot + 1);
                }
            }
        }
        // A held slot whose light turned baked or live.
        restart |= (baked ^ self.baked) & held;
        self.baked = baked;
        ShadowMaskSlots::new(keys, restart, baked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    fn light(index: usize) -> LightId {
        LightId::issue(index, index as u64 + 1)
    }

    /// `lights` ranked, none of them baked.
    fn live(lights: &[LightId]) -> Vec<SlotLight> {
        lights
            .iter()
            .map(|&id| SlotLight { id, baked: false })
            .collect()
    }

    /// `lights` ranked, each baked as its flag says.
    fn ranked<const N: usize>(lights: [(LightId, bool); N]) -> [SlotLight; N] {
        lights.map(|(id, baked)| SlotLight { id, baked })
    }

    /// Each slot's key, slot by slot.
    fn keys(table: &ShadowMaskSlots) -> Vec<u32> {
        table.lights.iter().flatten().copied().collect()
    }

    /// The slot holding `light`.
    fn slot_of(table: &ShadowMaskSlots, light: LightId) -> Option<usize> {
        keys(table)
            .iter()
            .position(|&key| key == light.index() as u32)
    }

    // Plausible defects: slots reassigned by rank each frame (a light's
    // history then mixes lights'), a slot kept for a light the atlas no
    // longer places, a freed slot given to a lower-ranked light, more
    // lights than slots overflowing, the directional light outside slot 0,
    // or restarts missing for a slot whose light changed, or set for one
    // whose light stayed. The oracle is the architecture's rule.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_light_keeps_its_slot_while_placed_and_a_freed_slot_goes_to_the_best_ranked() {
        let mut slots = Slots::default();
        let [a, b, c, d, e] = [10, 11, 12, 13, 14].map(light);
        let first = slots.assign(Some(1), &live(&[a, b, c]));
        assert_eq!(keys(&first)[0], SHADOW_MASK_DIRECTIONAL);
        assert_eq!(
            [a, b, c].map(|light| slot_of(&first, light)),
            [Some(1), Some(2), Some(3)]
        );
        assert_eq!(first.restart, 0b1111, "every new light restarts");
        assert!(
            keys(&first)[4..]
                .iter()
                .all(|&key| key == SHADOW_MASK_EMPTY)
        );

        // Reranked, each keeps its slot and its history.
        let reranked = slots.assign(Some(1), &live(&[c, a, b]));
        assert_eq!(keys(&reranked), keys(&first));
        assert_eq!(reranked.restart, 0);

        // b leaves; of the newcomers e outranks d, so e takes b's slot, and
        // d the next free one.
        let swapped = slots.assign(Some(1), &live(&[e, c, a, d]));
        assert_eq!(slot_of(&swapped, e), Some(2));
        assert_eq!(slot_of(&swapped, d), Some(4));
        assert_eq!(slot_of(&swapped, b), None);
        assert_eq!(
            [a, c].map(|light| slot_of(&swapped, light)),
            [Some(1), Some(3)]
        );
        assert_eq!(swapped.restart, 1 << 2 | 1 << 4);

        // The directional light changes from the second to the first, then
        // casts no shadow.
        assert_eq!(slots.assign(Some(0), &live(&[e, c, a, d])).restart, 1);
        let none = slots.assign(None, &live(&[e, c, a, d]));
        assert_eq!(keys(&none)[0], SHADOW_MASK_EMPTY);
        assert_eq!(none.restart, 0);
    }

    // Plausible defect: a light that leaves the ranking for a frame keeping
    // its slot's history when it returns (a slot reserved for it without a
    // restart), although its history stopped when it left and holds nothing
    // of the surfaces it lights on its return
    // (`a_light_that_leaves_the_view_restarts_its_slot_when_it_returns`
    // shows that history on the GPU). The oracle is the rule: a light
    // absent for a frame frees its slot, returns as a newcomer to the
    // lowest free slot, its own where none below it is free, and restarts
    // it, while the lights that stayed keep theirs.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_light_absent_for_a_frame_returns_to_the_lowest_free_slot_and_restarts_it() {
        let mut slots = Slots::default();
        let [a, b, c] = [10, 11, 12].map(light);
        let first = slots.assign(None, &live(&[a, b, c]));
        let away = slots.assign(None, &live(&[a, c]));
        assert_eq!(slot_of(&away, b), None);
        assert_eq!(away.restart, 0);
        let back = slots.assign(None, &live(&[a, b, c]));
        assert_eq!(keys(&back), keys(&first));
        assert_eq!(back.restart, 1 << slot_of(&first, b).unwrap());
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn more_lights_than_slots_fill_them_in_rank_order() {
        let mut slots = Slots::default();
        let ranked: Vec<_> = (0..20).map(light).collect();
        let table = slots.assign(None, &live(&ranked));
        for (rank, &light) in ranked.iter().enumerate() {
            let expected = (rank < RT_SHADOW_LIGHTS - 1).then_some(rank + 1);
            assert_eq!(slot_of(&table, light), expected, "rank {rank}");
        }
        // The seventh leaves: the sixteenth, the best without a slot, takes
        // its slot.
        let mut next = ranked.clone();
        next.remove(6);
        let table = slots.assign(None, &live(&next));
        assert_eq!(slot_of(&table, ranked[15]), Some(7));
        assert_eq!(table.restart, 1 << 7);
    }

    /// A casting light at `position` reaching `range` metres, baked or
    /// live.
    fn lamp(position: Vec3, range: f32, baked: bool) -> Light {
        Light {
            position,
            range,
            baked,
            casts_shadow: true,
            ..Default::default()
        }
    }

    /// The clip volume of a camera at the origin looking down -Z.
    fn frustum() -> Frustum {
        Frustum::new(
            Mat4::IDENTITY,
            crate::perspective(1., 1., 0.1),
            Mat4::IDENTITY,
            [0.; 2],
        )
    }

    /// A receiver that is the unit cube about `centre`.
    fn cube(centre: Vec3) -> ((Vec3, f32), impl FnOnce() -> Option<[Vec3; 2]>) {
        let bounds = [Vec3::splat(-0.5), Vec3::splat(0.5)];
        let pose = Mat4::from_translation(centre);
        (posed_sphere(bounds, pose, 0.), move || {
            Some(posed_bounds(bounds, pose))
        })
    }

    /// The lights `lights` take slots for, ranked as given, in a frame
    /// whose camera (`frustum`) may draw the unit cubes about `receivers`.
    fn filled(lights: &[(LightId, Light)], receivers: &[Vec3]) -> SlotLights {
        let mut slots = SlotLights::default();
        slots.rank(lights.iter().map(|(id, light)| (*id, light)));
        slots.reach(&frustum(), receivers.iter().map(|&centre| cube(centre)));
        slots
    }

    fn ids(lights: &SlotLights) -> Vec<LightId> {
        lights.local.iter().map(|light| light.id).collect()
    }

    // Plausible defects: a baked light kept though nothing the camera draws
    // is within its range (its slot and its word's chain then run for
    // nothing), or by a receiver within its range that lies outside the
    // view; a baked light dropped though a receiver in view is within its
    // range, by its side where its centre is not (its surface then reads a
    // map the frame may not draw); a live light dropped for the same; the
    // lights kept reordered; or the last light dropped, which stops the
    // stage. The oracle is the rule: a baked light holds a slot
    // while its range reaches a receiver in view, a live one always, and
    // the best-ranked light where none would.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_baked_light_takes_a_slot_only_within_reach_of_a_receiver_in_view() {
        let [live, near, far, behind] = [10, 11, 12, 13].map(light);
        let ahead = Vec3::new(0., 0., -10.);
        let lights = [
            (live, lamp(Vec3::new(40., 0., -10.), 2., false)),
            (near, lamp(ahead + Vec3::X * 3., 3., true)),
            (far, lamp(ahead + Vec3::X * 9., 3., true)),
            (behind, lamp(Vec3::new(0., 0., 10.), 3., true)),
        ];
        // No receiver: the live light alone.
        assert_eq!(ids(&filled(&lights, &[])), [live]);
        // A cube ahead, 2.5 m from `near`'s centre and out of `far`'s reach;
        // one behind the camera, within `behind`'s, that the view does not
        // hold.
        let receivers = [ahead, Vec3::new(0., 0., 10.)];
        assert_eq!(ids(&filled(&lights, &receivers)), [live, near]);
        // A cube whose near side alone is within `far`'s range: 3.4 m
        // from the light to its centre, 2.9 m to its face.
        let beside = ahead + Vec3::X * 5.6;
        assert_eq!(
            ids(&filled(&lights, &[ahead, beside])),
            [live, near, far],
            "the lights keep their rank"
        );
        // Baked lights alone, none within reach: the best-ranked stays.
        assert_eq!(ids(&filled(&lights[1..], &[])), [near]);
        // A light at or below the opacity cutoff takes no slot, baked or
        // not, receiver or none.
        let faint = Light {
            shadow_opacity: SHADOW_OPACITY_CUTOFF,
            ..lamp(ahead, 3., true)
        };
        assert_eq!(
            ids(&filled(&[(live, lights[0].1), (near, faint)], &[ahead])),
            [live]
        );
    }

    // Plausible defect: a baked light that a receiver comes within reach
    // of waiting a frame for its slot, taking one another light holds, or
    // returning to a slot without restarting it, though its history
    // stopped when it left. The oracle is the slots' rule over the lights
    // `fill` keeps: the light takes the lowest free slot in the frame the
    // receiver arrives, restarting it, and frees it the frame it leaves,
    // the live light's slot unmoved throughout.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_receiver_coming_within_a_baked_lights_reach_gives_it_a_slot_that_restarts() {
        let [live, baked] = [10, 11].map(light);
        let lights = [
            (baked, lamp(Vec3::new(4., 0., -10.), 3., true)),
            (live, lamp(Vec3::new(-4., 0., -10.), 3., false)),
        ];
        let away = Vec3::new(-4., 0., -10.);
        let within_reach = Vec3::new(2., 0., -10.);
        let mut slots = Slots::default();
        let mut frame = |receiver: Vec3| {
            let lights = filled(&lights, &[receiver]);
            slots.assign(None, &lights.local)
        };
        let before = frame(away);
        assert_eq!(slot_of(&before, baked), None);
        assert_eq!(slot_of(&before, live), Some(1));
        let arrived = frame(within_reach);
        assert_eq!(slot_of(&arrived, baked), Some(2));
        assert_eq!(slot_of(&arrived, live), Some(1));
        assert_eq!(arrived.restart, 1 << 2);
        assert_eq!(arrived.baked, 1 << 2);
        assert_eq!(frame(within_reach).restart, 0);
        let left = frame(away);
        assert_eq!(slot_of(&left, baked), None);
        assert_eq!(left.baked, 0);
        let back = frame(within_reach);
        assert_eq!(slot_of(&back, baked), Some(2));
        assert_eq!(back.restart, 1 << 2);
    }

    // Plausible defect: the sphere a receiver is first tested by not
    // holding its surface (a pose that rotates, stretches or shears it, a
    // shader that moves it), so a light within reach of the surface is
    // passed by before the receiver's box is found. The oracle is the
    // posed corners of the grown bounds themselves, in double precision,
    // which every point of the surface lies among.
    #[wasm_bindgen_test(unsupported = test)]
    fn the_sphere_about_a_receiver_holds_its_posed_bounds() {
        let mut state = 0x9e37_79b9_u32;
        let mut next = |low: f32, high: f32| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            low + (high - low) * (state >> 8) as f32 / (1u32 << 24) as f32
        };
        for case in 0..2000 {
            let low = Vec3::new(next(-9., 9.), next(-9., 9.), next(-9., 9.));
            let size = Vec3::new(next(0., 20.), next(0., 20.), next(0., 20.));
            let grow = if case % 2 == 0 { 0. } else { next(0., 3.) };
            let linear = Mat3::from_cols(
                Vec3::new(next(-4., 4.), next(-4., 4.), next(-4., 4.)),
                Vec3::new(next(-4., 4.), next(-4., 4.), next(-4., 4.)),
                Vec3::new(next(-4., 4.), next(-4., 4.), next(-4., 4.)),
            );
            let pose = Mat4::from_translation(Vec3::new(
                next(-2000., 2000.),
                next(-2000., 2000.),
                next(-2000., 2000.),
            )) * Mat4::from_mat3(linear);
            let (centre, radius) = posed_sphere([low, low + size], pose, grow);
            let (low, high) = (low - grow, low + size + grow);
            for corner in 0..8 {
                let point = glam::DVec3::new(
                    f64::from(if corner & 1 == 0 { low.x } else { high.x }),
                    f64::from(if corner & 2 == 0 { low.y } else { high.y }),
                    f64::from(if corner & 4 == 0 { low.z } else { high.z }),
                );
                let posed = pose.as_dmat4().transform_point3(point);
                let distance = posed.distance(centre.as_dvec3());
                assert!(
                    distance <= f64::from(radius),
                    "case {case}: a corner {distance} from the centre of a sphere of radius {radius}"
                );
            }
        }
    }

    // Plausible defects: a slot's baked bit taken from another slot's light,
    // set only when a light takes its slot (so a light whose flag changes
    // keeps its old bit and the trace keeps skipping or tracing the wrong
    // receivers), left set on a freed slot, and a flip that does not
    // restart the slot's history. The oracle is the architecture's rule:
    // each held slot's bit is its light's flag this frame, and a slot whose
    // light kept its place but turned baked or live restarts.
    #[wasm_bindgen_test(unsupported = test)]
    fn each_held_slot_says_whether_its_light_is_baked_this_frame() {
        let mut slots = Slots::default();
        let [a, b, c] = [10, 11, 12].map(light);
        let first = slots.assign(None, &ranked([(a, false), (b, true), (c, false)]));
        assert_eq!(first.baked, 1 << 2);
        let flipped = slots.assign(None, &ranked([(a, false), (b, false), (c, true)]));
        assert_eq!(flipped.baked, 1 << 3);
        assert_eq!(flipped.restart, 1 << 2 | 1 << 3);
        let reranked = slots.assign(None, &ranked([(c, true), (a, false), (b, false)]));
        assert_eq!(reranked.baked, 1 << 3);
        assert_eq!(reranked.restart, 0);
        let left = slots.assign(None, &ranked([(a, false), (b, false)]));
        assert_eq!(left.baked, 0);
        assert_eq!(left.restart, 0);
    }

    // Plausible defects: `SlotLights::fill` ignoring `Material::is_lightmapped()`,
    // `Mesh::atlas_charted`, `baked_lighting_enabled`, or sub-ULP lightmap UVs
    // that quantize to 0 (`pack_lightmap_uv`). The oracle is `takes_baked_lights`
    // in `baked_lighting.wgsl`.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn slot_lights_fill_prunes_baked_lights_reaching_only_baked_static_receivers() {
        let Some((device, queue)) = crate::test_support::device() else {
            return;
        };
        let mut scene = crate::Scene::new(&device, &queue);
        let quad = |center: Vec3, lightmap_uv: [f32; 2]| {
            let mut asset = crate::test_support::cube();
            asset.meshes = vec![crate::asset::CpuMesh {
                vertices: [(-0.4, -0.4), (0.4, -0.4), (0.4, 0.4), (-0.4, 0.4)]
                    .map(|(x, y)| crate::asset::Vertex {
                        position: (center + Vec3::new(x, y, 0.)).to_array(),
                        normal: [0., 0., 1.],
                        uv: [0.5; 2],
                        uv1: [0.; 2],
                        tangent: [0.; 4],
                        color: [1.; 4],
                        lightmap_uv,
                        lightmap_bounds: [0., 0., 1., 1.],
                    })
                    .to_vec(),
                indices: vec![0, 1, 2, 0, 2, 3],
                material: 0,
                deformation: Default::default(),
            }];
            asset
        };
        let place = |scene: &mut crate::Scene, asset, mobility| {
            let ids = scene.add_asset(&device, &queue, asset).unwrap();
            let state = crate::InstanceState {
                model: ids.model,
                pose: Mat4::IDENTITY,
                visible: true,
                capture_visible: true,
            };
            (
                ids.materials[0],
                scene
                    .add_instance(&device, &queue, state, mobility)
                    .unwrap(),
            )
        };
        // Three static receivers in view: lightmapped (x=-3), atlas-charted (x=0),
        // and sub-ULP UV that quantizes to 0 (x=3), plus a live anchor light so
        // the keep-one fallback never masks pruning.
        let (lm_mat, _) = place(
            &mut scene,
            quad(Vec3::new(-3., 0., -5.), [0.; 2]),
            crate::Mobility::Static,
        );
        scene
            .set_lightmap(
                &device,
                &queue,
                &crate::static_lighting::Lightmap {
                    size: [1, 1],
                    uv_scale_offset: [1., 1., 0., 0.],
                    irradiance: vec![[0.2; 3]],
                    directionality: Vec::new(),
                },
                &[lm_mat],
            )
            .unwrap();
        place(
            &mut scene,
            quad(Vec3::new(0., 0., -5.), [0.5, 0.5]),
            crate::Mobility::Static,
        );
        place(
            &mut scene,
            quad(Vec3::new(3., 0., -5.), [1e-7, 0.]),
            crate::Mobility::Static,
        );
        let add_light = |scene: &mut crate::Scene, pos: Vec3, baked: bool| {
            scene
                .add_light(
                    &device,
                    &queue,
                    Light {
                        position: pos,
                        range: 1.0,
                        baked,
                        casts_shadow: true,
                        ..Default::default()
                    },
                )
                .unwrap()
        };
        let live_anchor = add_light(&mut scene, Vec3::new(0., 5., -5.), false);
        let baked_lm = add_light(&mut scene, Vec3::new(-3., 0., -5.), true);
        let baked_atlas = add_light(&mut scene, Vec3::new(0., 0., -5.), true);
        let baked_sub_ulp = add_light(&mut scene, Vec3::new(3., 0., -5.), true);
        let ranked = [live_anchor, baked_lm, baked_atlas, baked_sub_ulp];

        let mut input = crate::FrameInput::new(crate::Camera {
            eye: Vec3::ZERO,
            view: Mat4::IDENTITY,
            projection: crate::perspective(90f32.to_radians(), 2.0, 0.1),
        });
        input.baked_lighting = true;
        let mut values = FrameValues {
            view: bytemuck::Zeroable::zeroed(),
            frame: bytemuck::Zeroable::zeroed(),
        };
        values.view.view = input.camera.view.to_cols_array_2d();
        values.view.projection = input.camera.projection.to_cols_array_2d();
        values.frame.visibility_mask = u32::MAX;
        values.frame.flags = crate::shading::uniforms::FRAME_BAKED_LIGHTING
            | crate::shading::uniforms::FRAME_IRRADIANCE_ATLAS;

        // Baked lighting + atlas active: lightmapped and atlas-charted baked
        // lights are pruned; sub-ULP UV (quantized to 0) keeps its light.
        let mut slots = SlotLights::default();
        slots.fill(&input, &values, &scene, &ranked, true);
        let kept: Vec<LightId> = slots.local.iter().map(|s| s.id).collect();
        assert_eq!(kept, vec![live_anchor, baked_sub_ulp]);

        // Diagnostic layer disable (`baked_lighting_enabled = false`): every
        // static surface evaluates baked lights live, so none are pruned.
        slots.fill(&input, &values, &scene, &ranked, false);
        let kept_disabled: Vec<LightId> = slots.local.iter().map(|s| s.id).collect();
        assert_eq!(
            kept_disabled,
            vec![live_anchor, baked_lm, baked_atlas, baked_sub_ulp]
        );

        // A moving receiver entering the atlas-charted light's range gives it a slot.
        place(
            &mut scene,
            quad(Vec3::new(0., 0., -5.), [0.5, 0.5]),
            crate::Mobility::Moving,
        );
        slots.fill(&input, &values, &scene, &ranked, true);
        let kept_moving: Vec<LightId> = slots.local.iter().map(|s| s.id).collect();
        assert_eq!(kept_moving, vec![live_anchor, baked_atlas, baked_sub_ulp]);
    }
}
