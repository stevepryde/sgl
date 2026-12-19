//! The camera's sprite batches: those with sprites whose bounds meet its
//! clip volume, each with the view depth of its bounds' centre, which
//! places a blended batch among the blended surfaces as Bevy 9d12036's
//! `Transparent3d` key places a mesh (crates/bevy_core_pipeline/src/
//! core_3d/mod.rs; MIT OR Apache-2.0). Built in prepare, beside the blended
//! list, which it splits where a blended batch stands (`blended_depths`).
//! A batch kept its size on screen (`SpriteSizing::Fixed`) is listed where
//! its sprites' positions, grown by the most the view can size them, meet
//! the clip volume (`fixed_seen`, D-174).
use super::ViewData;
use super::culling::clip_intersects;
use crate::Scene;
use crate::content::identity::{Identity, SpriteBatchId};
use crate::content::sprite::SpriteBlend;
use crate::scene::sprites::Anchors;
use crate::shading::uniforms::ViewUniform;
use glam::{Mat4, Vec3};

/// What `fixed_seen` widens the view's image by on each side, in NDC,
/// beyond its bound: room for the rounding of the positions' projection,
/// which the bound takes as exact.
const FIXED_SLACK: f32 = 0.01;

/// One batch the camera draws.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ListedBatch {
    pub id: SpriteBatchId,
    pub masked: bool,
    /// The view-space Z of its bounds' centre (of its sprites' positions
    /// for a batch kept its size on screen): ascending is back to front.
    pub depth: f32,
}

#[derive(Default)]
pub(crate) struct SpriteList {
    /// The masked batches nearest first, then the blended ones back to
    /// front.
    pub batches: Vec<ListedBatch>,
    /// Where the blended ones start in `batches`.
    blended: usize,
    /// What masked batches drew that nothing draws now, meeting the clip
    /// volume: where the masked colour pass marks what they may have left.
    pub footprints: Vec<Mark>,
    /// The blended batches' depths, back to front (`blended_depths`).
    depths: Vec<f32>,
    pub order: Vec<BlendedBatch>,
}
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum BlendedBatch {
    Sprite(usize),
    Glow(usize),
}

/// A footprint to mark.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Mark {
    /// A batch's last submitted sprites, which an edit since replaced
    /// (`Batch::previous`), whether or not the batch is listed now.
    Previous(SpriteBatchId),
    /// A removed or restyled batch's (`Sprites::departed`, by index).
    Departed(usize),
}

impl SpriteList {
    /// Replaces the list with the batches of `scene` that have sprites and
    /// that `view`'s clip volume meets; a batch kept its size on screen by
    /// the reach this view gives its sprites (`fixed_seen`).
    pub fn build(&mut self, scene: &Scene, view: &ViewData, glow: bool) {
        self.batches.clear();
        self.footprints.clear();
        let clip_from_world = Mat4::from_cols_array_2d(&view.uniform.view_projection);
        let seen = |bounds: Option<[Vec3; 2]>| {
            bounds.is_none_or(|bounds| clip_intersects(bounds, clip_from_world))
        };
        for (index, (footprint, _)) in scene.sprites.departed.iter().enumerate() {
            if seen(footprint.bounds) {
                self.footprints.push(Mark::Departed(index));
            }
        }

        let view_from_world = Mat4::from_cols_array_2d(&view.uniform.view);
        for (id, batch) in scene.sprites.batches.iter() {
            let masked = matches!(batch.look.blend, SpriteBlend::Masked { .. });
            if masked
                && batch
                    .previous()
                    .is_some_and(|previous| seen(previous.bounds))
            {
                self.footprints.push(Mark::Previous(id));
            }
            if batch.sprites().is_empty() || batch.group().is_none() {
                continue;
            }
            let centre = match (batch.bounds(), batch.anchors()) {
                (Some(bounds), _) if !clip_intersects(bounds, clip_from_world) => continue,
                (Some([min, max]), _) => (min + max) * 0.5,
                (None, Some(anchors)) if !fixed_seen(&anchors, &view.uniform) => continue,
                (None, Some(anchors)) => anchors.centre,
                // A batch with sprites has one or the other.
                (None, None) => continue,
            };
            self.batches.push(ListedBatch {
                id,
                masked,
                depth: view_from_world.transform_point3(centre).z,
            });
        }
        // Masked batches first, nearest first, as opaque draws are ordered
        // for the depth test; then blended ones back to front. Equal depths
        // keep the scene's order, by index, as listed: a sort that needs
        // no merge buffer (AR-14).
        self.batches.sort_unstable_by(|a, b| {
            b.masked
                .cmp(&a.masked)
                .then(if a.masked {
                    b.depth.total_cmp(&a.depth)
                } else {
                    a.depth.total_cmp(&b.depth)
                })
                .then(Identity::index(a.id).cmp(&Identity::index(b.id)))
        });
        self.blended = self.batches.partition_point(|batch| batch.masked);
        // The same order drives instancing barriers and the actual pass.
        let sprites = &self.batches[self.blended..];
        let batches = &scene.transient.batches;
        self.order.clear();
        self.order
            .extend((0..sprites.len()).map(BlendedBatch::Sprite));
        if glow {
            self.order.extend(
                batches
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| {
                        b.blend == crate::effects::GlowBlend::Blended && !b.range.is_empty()
                    })
                    .map(|(i, _)| BlendedBatch::Glow(i)),
            );
        }
        let depth = |batch: &BlendedBatch| match *batch {
            BlendedBatch::Sprite(i) => sprites[i].depth,
            BlendedBatch::Glow(i) => {
                let [min, max] = batches[i].bounds;
                view_from_world.transform_point3(min * 0.5 + max * 0.5).z
            }
        };
        if self.order.len() > sprites.len() {
            self.order
                .sort_unstable_by(|a, b| depth(a).total_cmp(&depth(b)).then(a.cmp(b)));
        }
        self.depths.clear();
        self.depths.extend(self.order.iter().map(depth));
    }

    pub fn masked(&self) -> &[ListedBatch] {
        &self.batches[..self.blended]
    }

    pub fn blended(&self) -> &[ListedBatch] {
        &self.batches[self.blended..]
    }

    /// The blended batches' depths, back to front: where the blended list
    /// must not merge two draws, so each batch can be drawn between them.
    pub fn blended_depths(&self) -> &[f32] {
        &self.depths
    }
}

/// Whether a sprite of a batch kept its size on screen, standing in
/// `anchors`, may show in the view of `uniform`: false only where no
/// position in the box can put a corner in the clip volume.
///
/// Under an orthographic projection such a sprite has its size in metres
/// (sprite.wgsl's `sprite_corner`), so the box grown by the reach is the
/// test's. Under a perspective one a sprite at view depth d > 0 spans at
/// most `reach`·d from its position, across the view and, axis-locked,
/// along it, and one at or behind the eye has no size. A corner that
/// shows lies at a depth d' <= d(1 + reach) with |x'| <= (1 + o)·d'/|P00|,
/// o the projection's offset from its axis (TAA's jitter with it), and
/// its position within reach·d of it, so the position's NDC x is at most
/// (1 + o)(1 + reach) + |P00|·reach + o from the axis, and likewise in y.
/// The box is tested against those four planes and the eye's, all linear
/// in the position, as `clip_intersects` tests a box. A projection of any
/// other form than a perspective one's (a sheared or mirrored-depth one a
/// game built) lists the batch, as every such batch was.
fn fixed_seen(anchors: &Anchors, uniform: &ViewUniform) -> bool {
    let clip_from_world = Mat4::from_cols_array_2d(&uniform.view_projection);
    let projection = Mat4::from_cols_array_2d(&uniform.projection);
    let [min, max] = anchors.bounds;
    let reach = anchors.reach;
    if projection.z_axis.w == 0. {
        return clip_intersects([min - reach, max + reach], clip_from_world);
    }
    let (x, y, z, w) = (
        projection.x_axis,
        projection.y_axis,
        projection.z_axis,
        projection.w_axis,
    );
    let perspective = x.y == 0.
        && x.w == 0.
        && y.x == 0.
        && y.w == 0.
        && z.w == -1.
        && w.x == 0.
        && w.y == 0.
        && w.w == 0.;
    if !perspective || !reach.is_finite() {
        return true;
    }
    // The widest NDC a position may have on each axis.
    let widest = |scale: f32, offset: f32, jitter: f32| {
        let offset = offset.abs() + 2. * jitter.abs();
        (1. + offset) * (1. + reach) + scale.abs() * reach + offset + FIXED_SLACK
    };
    let wide = [
        widest(x.x, z.x, uniform.jitter[0]),
        widest(y.y, z.y, uniform.jitter[1]),
    ];
    let mut outside = [true; 5];
    for corner in 0..8 {
        let p = Vec3::new(
            [min, max][corner & 1].x,
            [min, max][(corner >> 1) & 1].y,
            [min, max][(corner >> 2) & 1].z,
        );
        let c = clip_from_world * p.extend(1.);
        let planes = [
            c.x + wide[0] * c.w,
            wide[0] * c.w - c.x,
            c.y + wide[1] * c.w,
            wide[1] * c.w - c.y,
        ];
        for (out, plane) in outside.iter_mut().zip(planes) {
            *out &= plane < 0.;
        }
        // No size at or behind the eye.
        outside[4] &= c.w <= 0.;
    }
    !outside.into_iter().any(|out| out)
}
