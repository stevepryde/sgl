//! Immutable populations. Only anchors and transform envelopes stay on the CPU.
use super::{
    Scene, SceneError,
    footprints::Departure,
    models::{Mesh, Model},
};
use crate::shading::{
    culling::{CULL_WORKGROUP as WIDTH, dispatch_side},
    scatter::{ChunkData, Header, ScatterRecord},
};
use crate::{MaterialId, ModelId, ScatterId, ScatterInstance, SurfaceMaterial};
use glam::{Mat4, Vec3, Vec4};
use std::ops::Range;

/// Device-independent, spatially grouped placements of one rigid model.
pub struct ScatterBatch {
    /// The model to install.
    pub model: ModelId,
    /// Shrink about the pivot over this radial interval in metres. None keeps full size.
    pub distance_fade: Option<Range<f32>>,
    /// Include in raster shadow maps. Off by default.
    pub casts_shadows: bool,
    records: Vec<ScatterRecord>,
    chunks: Vec<Chunk>,
    split: u32,
}

/// Exact 320-bit signed fixed-point coordinate in units of `2^-149`.
/// Represents every finite `f32` value and arbitrary sums/differences of
/// `move_origin` shifts without rounding loss.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct ExactF32([u64; 5]);

impl ExactF32 {
    fn from_f32(v: f32) -> Self {
        let bits = v.to_bits();
        let exp = ((bits >> 23) & 0xff) as usize;
        let frac = bits & 0x7f_ffff;
        if exp == 0 && frac == 0 {
            return Self([0; 5]);
        }
        let neg = (bits >> 31) != 0;
        let (mant, shift) = if exp == 0 {
            (u64::from(frac), 0usize)
        } else {
            (u64::from(0x80_0000 | frac), exp - 1)
        };
        let mut limbs = [0u64; 5];
        let limb = shift / 64;
        let bit = shift % 64;
        limbs[limb] = mant << bit;
        if bit != 0 {
            limbs[limb + 1] = mant >> (64 - bit);
        }
        if neg {
            Self(Self::negate(limbs))
        } else {
            Self(limbs)
        }
    }

    fn negate(limbs: [u64; 5]) -> [u64; 5] {
        let mut out = [0u64; 5];
        let mut carry = 1u128;
        for (dst, &src) in out.iter_mut().zip(limbs.iter()) {
            let sum = u128::from(!src) + carry;
            *dst = sum as u64;
            carry = sum >> 64;
        }
        out
    }

    fn add(self, rhs: Self) -> Self {
        let mut out = [0u64; 5];
        let mut carry = 0u128;
        for (dst, (&lhs, &r)) in out.iter_mut().zip(self.0.iter().zip(rhs.0.iter())) {
            let sum = u128::from(lhs) + u128::from(r) + carry;
            *dst = sum as u64;
            carry = sum >> 64;
        }
        Self(out)
    }

    fn add_f32(self, v: f32) -> Self {
        self.add(Self::from_f32(v))
    }

    fn sub(self, rhs: Self) -> Self {
        let mut out = [0u64; 5];
        let mut borrow = 0u128;
        for (dst, (&lhs, &r)) in out.iter_mut().zip(self.0.iter().zip(rhs.0.iter())) {
            let a = u128::from(lhs);
            let b = u128::from(r) + borrow;
            if a >= b {
                *dst = (a - b) as u64;
                borrow = 0;
            } else {
                *dst = ((1u128 << 64) + a - b) as u64;
                borrow = 1;
            }
        }
        Self(out)
    }

    fn sub_f32(self, v: f32) -> Self {
        self.sub(Self::from_f32(v))
    }

    fn lt(self, rhs: Self) -> bool {
        let na = (self.0[4] >> 63) != 0;
        let nb = (rhs.0[4] >> 63) != 0;
        if na != nb {
            return na;
        }
        for i in (0..5).rev() {
            if self.0[i] != rhs.0[i] {
                return self.0[i] < rhs.0[i];
            }
        }
        false
    }

    fn min(self, rhs: Self) -> Self {
        if self.lt(rhs) { self } else { rhs }
    }

    fn max(self, rhs: Self) -> Self {
        if rhs.lt(self) { self } else { rhs }
    }

    fn signum(self) -> i8 {
        if self.0 == [0; 5] {
            0
        } else if (self.0[4] >> 63) != 0 {
            -1
        } else {
            1
        }
    }

    fn round_f32(self) -> f32 {
        let neg = (self.0[4] >> 63) != 0;
        let m = if neg { Self::negate(self.0) } else { self.0 };
        let Some(top) = (0..5).rev().find(|&i| m[i] != 0) else {
            return 0.;
        };
        let bl = top * 64 + (64 - m[top].leading_zeros() as usize);
        let sign = if neg { 0x8000_0000u32 } else { 0 };
        if bl <= 23 {
            return f32::from_bits(sign | (m[0] as u32));
        }
        let shift = bl - 24;
        let mut q = Self::extract_u24(&m, shift);
        if shift > 0 {
            let half_bit = shift - 1;
            let half = ((m[half_bit / 64] >> (half_bit % 64)) & 1) != 0;
            let below = Self::any_below(&m, half_bit);
            if half && (below || (q & 1) == 1) {
                q += 1;
            }
        }
        let mut exp = bl as i32 - 150;
        if q >= 0x100_0000 {
            q >>= 1;
            exp += 1;
        }
        if exp > 127 {
            return f32::from_bits(sign | 0x7f80_0000);
        }
        f32::from_bits(sign | (((exp + 127) as u32) << 23) | (q & 0x7f_ffff))
    }

    fn extract_u24(m: &[u64; 5], shift: usize) -> u32 {
        let limb = shift / 64;
        let bit = shift % 64;
        let lo = m[limb] >> bit;
        let hi = if bit == 0 || limb + 1 >= 5 {
            0
        } else {
            m[limb + 1] << (64 - bit)
        };
        (lo | hi) as u32
    }

    fn any_below(m: &[u64; 5], bit_pos: usize) -> bool {
        let limb = bit_pos / 64;
        let bit = bit_pos % 64;
        if m[..limb].iter().any(|&w| w != 0) {
            return true;
        }
        bit != 0 && (m[limb] & ((1u64 << bit) - 1)) != 0
    }

    fn round_directed(self, toward_pos_inf: bool) -> f32 {
        let neg = (self.0[4] >> 63) != 0;
        let m = if neg { Self::negate(self.0) } else { self.0 };
        let Some(top) = (0..5).rev().find(|&i| m[i] != 0) else {
            return 0.;
        };
        let bl = top * 64 + (64 - m[top].leading_zeros() as usize);
        let sign = if neg { 0x8000_0000u32 } else { 0 };
        if bl <= 23 {
            return f32::from_bits(sign | (m[0] as u32));
        }
        let shift = bl - 24;
        let mut q = Self::extract_u24(&m, shift);
        let round_up_mag = (toward_pos_inf && !neg) || (!toward_pos_inf && neg);
        if round_up_mag && shift > 0 && Self::any_below(&m, shift) {
            q += 1;
        }
        let mut exp = bl as i32 - 150;
        if q >= 0x100_0000 {
            q >>= 1;
            exp += 1;
        }
        if exp > 127 {
            return if self.round_f32().is_finite() {
                f32::from_bits(sign | 0x7f7f_ffff)
            } else {
                f32::from_bits(sign | 0x7f80_0000)
            };
        }
        f32::from_bits(sign | (((exp + 127) as u32) << 23) | (q & 0x7f_ffff))
    }

    fn round_down_f32(self) -> f32 {
        self.round_directed(false)
    }

    fn round_up_f32(self) -> f32 {
        self.round_directed(true)
    }

    /// Split into three non-overlapping IEEE-754 f32 terms plus the exact sign
    /// of the remaining tail `self - hi - lo - lo2`.
    fn split3(self) -> (f32, f32, f32, i8) {
        let hi = self.round_f32();
        if !hi.is_finite() {
            return (hi, 0., 0., 0);
        }
        let r1 = self.sub_f32(hi);
        let lo = r1.round_f32();
        let r2 = r1.sub_f32(lo);
        let lo2 = r2.round_f32();
        let r3 = r2.sub_f32(lo2);
        (hi, lo, lo2, r3.signum())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct ExactVec3([ExactF32; 3]);

impl ExactVec3 {
    pub(crate) fn from_vec3(v: Vec3) -> Self {
        Self([
            ExactF32::from_f32(v.x),
            ExactF32::from_f32(v.y),
            ExactF32::from_f32(v.z),
        ])
    }

    pub(crate) fn sub_vec3(self, v: Vec3) -> Self {
        Self([
            self.0[0].sub_f32(v.x),
            self.0[1].sub_f32(v.y),
            self.0[2].sub_f32(v.z),
        ])
    }

    #[cfg(test)]
    pub(crate) fn round_vec3(self) -> Vec3 {
        Vec3::new(
            self.0[0].round_f32(),
            self.0[1].round_f32(),
            self.0[2].round_f32(),
        )
    }

    fn min(self, rhs: Self) -> Self {
        Self([
            self.0[0].min(rhs.0[0]),
            self.0[1].min(rhs.0[1]),
            self.0[2].min(rhs.0[2]),
        ])
    }

    fn max(self, rhs: Self) -> Self {
        Self([
            self.0[0].max(rhs.0[0]),
            self.0[1].max(rhs.0[1]),
            self.0[2].max(rhs.0[2]),
        ])
    }

    fn round_down_vec3(self) -> Vec3 {
        Vec3::new(
            self.0[0].round_down_f32(),
            self.0[1].round_down_f32(),
            self.0[2].round_down_f32(),
        )
    }

    fn round_up_vec3(self) -> Vec3 {
        Vec3::new(
            self.0[0].round_up_f32(),
            self.0[1].round_up_f32(),
            self.0[2].round_up_f32(),
        )
    }

    fn split3(self) -> (Vec3, Vec3, Vec3, u32) {
        let (hx, lx, l2x, tx) = self.0[0].split3();
        let (hy, ly, l2y, ty) = self.0[1].split3();
        let (hz, lz, l2z, tz) = self.0[2].split3();
        let code = |s: i8| match s {
            1 => 1u32,
            -1 => 2u32,
            _ => 0u32,
        };
        // Pack into a normal f32 bit pattern (exponent 127) so load-time FTZ
        // cannot alter the 6 payload bits.
        let packed = 0x3f80_0000u32 | code(tx) | (code(ty) << 2) | (code(tz) << 4);
        (
            Vec3::new(hx, hy, hz),
            Vec3::new(lx, ly, lz),
            Vec3::new(l2x, l2y, l2z),
            packed,
        )
    }
}

fn mul_up_f32(a: f32, b: f32) -> f32 {
    let prod = f64::from(a) * f64::from(b);
    let f = prod as f32;
    if f.is_finite() && f64::from(f) < prod {
        f.next_up()
    } else {
        f
    }
}

/// Two-step outward world AABB matching GPU raster order: first bound the
/// f32-rounded pivot `RN(anchor ± piv)` outward, then add `±rad_env` outward so
/// vertices transformed from a rounded pivot cannot step outside the footprint.
pub(crate) fn scatter_world_bounds(
    lo_piv: ExactVec3,
    hi_piv: ExactVec3,
    rad_env: Vec3,
) -> [Vec3; 2] {
    let mut lo = Vec3::ZERO;
    let mut hi = Vec3::ZERO;
    for axis in 0..3 {
        let lp = lo_piv.0[axis].round_down_f32();
        let hp = hi_piv.0[axis].round_up_f32();
        lo[axis] = if lp.is_finite() {
            ExactF32::from_f32(lp)
                .sub_f32(rad_env[axis])
                .round_down_f32()
        } else {
            lp
        };
        hi[axis] = if hp.is_finite() {
            ExactF32::from_f32(hp).add_f32(rad_env[axis]).round_up_f32()
        } else {
            hp
        };
    }
    [lo, hi]
}

/// Exact chunk footprint state retained across `move_origin` calls.
/// Keeps both the chunk's live pivot box `(lo_piv, hi_piv)` (for merging
/// repeated edits of the same chunk after rebasing) and the exact shifted
/// submitted bounds `(cov_lo, cov_hi)` so previously submitted coverage never
/// shrinks when a subsequent origin shift cancels earlier pivot rounding.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct ScatterFootprint {
    lo_piv: ExactVec3,
    hi_piv: ExactVec3,
    rad_env: [u32; 3],
    cov_lo: ExactVec3,
    cov_hi: ExactVec3,
}

impl ScatterFootprint {
    fn new(lo_piv: ExactVec3, hi_piv: ExactVec3, rad_env: Vec3) -> (Self, [Vec3; 2]) {
        let bounds = scatter_world_bounds(lo_piv, hi_piv, rad_env);
        (
            Self {
                lo_piv,
                hi_piv,
                rad_env: rad_env.to_array().map(f32::to_bits),
                cov_lo: ExactVec3::from_vec3(bounds[0]),
                cov_hi: ExactVec3::from_vec3(bounds[1]),
            },
            bounds,
        )
    }

    fn rad_env_vec3(&self) -> Vec3 {
        Vec3::from_array(self.rad_env.map(f32::from_bits))
    }

    pub(crate) fn same_chunk(&self, other: &Self) -> bool {
        self.lo_piv == other.lo_piv && self.hi_piv == other.hi_piv && self.rad_env == other.rad_env
    }

    pub(crate) fn bounds(&self) -> [Vec3; 2] {
        let cur = scatter_world_bounds(self.lo_piv, self.hi_piv, self.rad_env_vec3());
        let sub = [self.cov_lo.round_down_vec3(), self.cov_hi.round_up_vec3()];
        [cur[0].min(sub[0]), cur[1].max(sub[1])]
    }

    pub(crate) fn merge(&mut self, other: &Self) -> [Vec3; 2] {
        self.cov_lo = self.cov_lo.min(other.cov_lo);
        self.cov_hi = self.cov_hi.max(other.cov_hi);
        self.bounds()
    }

    pub(crate) fn rebase(&mut self, to: Vec3) -> [Vec3; 2] {
        self.lo_piv = self.lo_piv.sub_vec3(to);
        self.hi_piv = self.hi_piv.sub_vec3(to);
        self.cov_lo = self.cov_lo.sub_vec3(to);
        self.cov_hi = self.cov_hi.sub_vec3(to);
        self.bounds()
    }

    pub(crate) fn fits_origin(&self, to: Vec3) -> bool {
        let mut next = *self;
        let [lo, hi] = next.rebase(to);
        lo.is_finite() && hi.is_finite()
    }
}

pub(crate) struct Chunk {
    anchor: ExactVec3,
    submitted_box: Option<(ExactVec3, ExactVec3)>,
    pending_box: Option<(ExactVec3, ExactVec3)>,
    pub range: Range<u32>,
    pub data: ChunkData,
}
impl Chunk {
    fn exact_pivot_box(&self, radius: f32) -> Option<(ExactVec3, ExactVec3, Vec3)> {
        let piv = Vec4::from(self.data.pivots).truncate();
        let env = Vec4::from(self.data.envelope).truncate();
        let mut lo = [ExactF32([0; 5]); 3];
        let mut hi = [ExactF32([0; 5]); 3];
        let mut rad_env = Vec3::ZERO;
        for axis in 0..3 {
            let re = mul_up_f32(env[axis], radius);
            if !re.is_finite() {
                return None;
            }
            rad_env[axis] = re;
            let p = ExactF32::from_f32(piv[axis]);
            lo[axis] = self.anchor.0[axis].sub(p);
            hi[axis] = self.anchor.0[axis].add(p);
        }
        Some((ExactVec3(lo), ExactVec3(hi), rad_env))
    }
    pub fn bounds(&self, radius: f32) -> [Vec3; 2] {
        let Some((lo, hi, rad_env)) = self.exact_pivot_box(radius) else {
            return [Vec3::INFINITY; 2];
        };
        scatter_world_bounds(lo, hi, rad_env)
    }
}

/// Maximum chunk pivot span in metres before splitting a chunk of fewer than
/// `WIDTH` placements, keeping local `anchor + offset` precision intact across
/// sparse populations and origin rebases.
const MAX_CHUNK_SPAN: f64 = 1024.;

fn f32_exact(v: f32) -> (i128, i32) {
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = (bits & 0x7f_ffff) as i128;
    if exp == 0 && frac == 0 {
        return (0, 0);
    }
    let sign = if (bits >> 31) != 0 { -1i128 } else { 1i128 };
    if exp == 0 {
        (sign * frac, -149)
    } else {
        (sign * ((1i128 << 23) | frac), exp - 150)
    }
}

fn add_shifted(acc: &mut [u64; 14], value: i128, exp: i32) {
    if value == 0 {
        return;
    }
    let shift = (exp + 447) as usize;
    let limb = shift / 64;
    let bit = shift % 64;
    let neg = value < 0;
    let mag = value.unsigned_abs();
    let lo = (mag as u64) << bit;
    let mid_raw = (mag >> 64) as u64;
    let mid = if bit == 0 {
        mid_raw
    } else {
        (mid_raw << bit) | ((mag as u64) >> (64 - bit))
    };
    let hi = if bit == 0 { 0 } else { mid_raw >> (64 - bit) };
    let words = [lo, mid, hi];
    if !neg {
        let mut carry = 0u128;
        for (k, &w) in words.iter().enumerate() {
            let sum = u128::from(acc[limb + k]) + u128::from(w) + carry;
            acc[limb + k] = sum as u64;
            carry = sum >> 64;
        }
        let mut idx = limb + words.len();
        while carry != 0 && idx < acc.len() {
            let sum = u128::from(acc[idx]) + carry;
            acc[idx] = sum as u64;
            carry = sum >> 64;
            idx += 1;
        }
    } else {
        let mut borrow = 0u128;
        for (k, &w) in words.iter().enumerate() {
            let sub = u128::from(w) + borrow;
            let cur = u128::from(acc[limb + k]);
            if cur >= sub {
                acc[limb + k] = (cur - sub) as u64;
                borrow = 0;
            } else {
                acc[limb + k] = ((1u128 << 64) + cur - sub) as u64;
                borrow = 1;
            }
        }
        let mut idx = limb + words.len();
        while borrow != 0 && idx < acc.len() {
            let cur = u128::from(acc[idx]);
            if cur >= borrow {
                acc[idx] = (cur - borrow) as u64;
                borrow = 0;
            } else {
                acc[idx] = ((1u128 << 64) + cur - borrow) as u64;
                borrow = 1;
            }
            idx += 1;
        }
    }
}

fn exact_det_sign(pose: Mat4) -> std::cmp::Ordering {
    let cols = pose.to_cols_array_2d();
    let e = |c: usize, r: usize| f32_exact(cols[c][r]);
    let terms = [
        (1i128, (0, 0), (1, 1), (2, 2)),
        (1, (1, 0), (2, 1), (0, 2)),
        (1, (2, 0), (0, 1), (1, 2)),
        (-1, (2, 0), (1, 1), (0, 2)),
        (-1, (1, 0), (0, 1), (2, 2)),
        (-1, (0, 0), (2, 1), (1, 2)),
    ];
    let mut acc = [0u64; 14];
    for (sign, a, b, c) in terms {
        let (ma, ea) = e(a.0, a.1);
        let (mb, eb) = e(b.0, b.1);
        let (mc, ec) = e(c.0, c.1);
        let prod = sign * ma * mb * mc;
        if prod != 0 {
            add_shifted(&mut acc, prod, ea + eb + ec);
        }
    }
    if (acc[13] >> 63) != 0 {
        std::cmp::Ordering::Less
    } else if acc.iter().any(|&w| w != 0) {
        std::cmp::Ordering::Greater
    } else {
        std::cmp::Ordering::Equal
    }
}

impl ScatterBatch {
    /// Prepare on any thread, before acquiring the scene. Reject empty populations,
    /// projective or singular transforms, and non-finite values.
    pub fn new(model: ModelId, instances: &[ScatterInstance]) -> Result<Self, SceneError> {
        if instances.is_empty() {
            return Err(SceneError::InvalidScatter);
        }
        let count = u32::try_from(instances.len()).map_err(|_| SceneError::DeviceLimit)?;
        let mut order = Vec::with_capacity(instances.len());
        for (i, v) in instances.iter().enumerate() {
            let affine = v.pose.as_dmat4();
            if !v.pose.is_finite()
                || v.pose.row(3) != Vec4::W
                || !affine.inverse().is_finite()
                || !v.pose.inverse().is_finite()
            {
                return Err(SceneError::InvalidPose);
            }
            let sign = exact_det_sign(v.pose);
            if sign == std::cmp::Ordering::Equal {
                return Err(SceneError::InvalidPose);
            }
            if !Vec4::from(v.shader_data).is_finite() {
                return Err(SceneError::InvalidScatter);
            }
            order.push((sign == std::cmp::Ordering::Less, i));
        }
        order.sort_unstable();
        let split = order.partition_point(|x| !x.0) as u32;
        let mut batch = Self {
            model,
            distance_fade: None,
            casts_shadows: false,
            records: Vec::with_capacity(instances.len()),
            chunks: Vec::new(),
            split,
        };
        for range in [0..split, split..count] {
            batch.partition(
                instances,
                &mut order[range.start as usize..range.end as usize],
            )?;
        }
        Ok(batch)
    }

    // Split on the widest pivot axis at a whole workgroup boundary. Equal
    // coordinates keep their input order, including at the split.
    fn partition(
        &mut self,
        values: &[ScatterInstance],
        order: &mut [(bool, usize)],
    ) -> Result<(), SceneError> {
        if order.is_empty() {
            return Ok(());
        }
        let pivot = |i: usize| values[i].pose.w_axis.truncate().as_dvec3();
        let mut lo = pivot(order[0].1);
        let mut hi = lo;
        for &(_, i) in order.iter() {
            lo = lo.min(pivot(i));
            hi = hi.max(pivot(i));
        }
        let width = WIDTH as usize;
        let span = (hi - lo).max_element();
        let anchor = (lo * 0.5 + hi * 0.5).as_vec3().as_dvec3();
        let exact_offsets = order.iter().all(|&(_, i)| {
            let p = pivot(i);
            let off_f32 = (p - anchor).as_vec3();
            let off = off_f32.as_dvec3();
            // Reject subnormal offsets (which WGSL may flush to zero before
            // reconstruction) and verify exact real equality `anchor + off == p`
            // via Knuth TwoSum in f64.
            let normal = off_f32
                .to_array()
                .into_iter()
                .all(|c| c == 0. || c.abs() >= f32::MIN_POSITIVE);
            let s = anchor + off;
            let v = s - anchor;
            let err = (anchor - (s - v)) + (off - v);
            normal && s == p && err == glam::DVec3::ZERO
        });
        if order.len() > width
            || (order.len() > 1 && (span > MAX_CHUNK_SPAN || !span.is_finite() || !exact_offsets))
        {
            let axis = (hi - lo).max_position();
            let mid = if order.len() > width {
                order.len().div_ceil(width) / 2 * width
            } else {
                order.len() / 2
            };
            order.select_nth_unstable_by(mid, |a, b| {
                pivot(a.1)[axis]
                    .total_cmp(&pivot(b.1)[axis])
                    .then(a.1.cmp(&b.1))
            });
            let (l, r) = order.split_at_mut(mid);
            self.partition(values, l)?;
            return self.partition(values, r);
        }
        order.sort_unstable();
        let start = self.records.len() as u32;
        let mut envelope = Vec3::ZERO;
        let mut pivots = Vec3::ZERO;
        for &(_, i) in order.iter() {
            let ScatterInstance {
                mut pose,
                shader_data,
            } = values[i];
            pose.w_axis = (pivot(i) - anchor).as_vec3().extend(1.);
            pivots = pivots.max(pose.w_axis.truncate().abs());
            let rows = std::array::from_fn(|axis| {
                let row = pose.row(axis);
                envelope[axis] = envelope[axis].max(row.truncate().abs().element_sum());
                row.to_array()
            });
            self.records.push(ScatterRecord { rows, shader_data });
        }
        let end = self.records.len() as u32;
        // Outward rounding covers the three-term row sum and multiply-adds.
        let slack = 1. + 8. * f32::EPSILON;
        let anchor_f32 = anchor.as_vec3();
        let data = ChunkData {
            anchor: anchor_f32.extend(f32::from_bits(start)).to_array(),
            pivots: pivots.extend(f32::from_bits(end)).to_array(),
            envelope: (envelope * slack).extend(0.).to_array(),
            anchor_lo: Vec3::ZERO.extend(f32::from_bits(0x3f80_0000)).to_array(),
            anchor_lo2: [0.; 4],
        };
        self.chunks.push(Chunk {
            anchor: ExactVec3::from_vec3(anchor_f32),
            submitted_box: None,
            pending_box: None,
            range: start..end,
            data,
        });
        Ok(())
    }
}
pub(crate) struct Population {
    pub model: ModelId,
    pub casts: bool,
    pub fades: bool,

    pub chunks: Vec<Chunk>,
    pub split: u32,
    pub count: u32,
    pub buffer: wgpu::Buffer,
    pub(super) radius: f32,
    box_version: u64,
    submitted_version: u64,
    pending_version: Option<u64>,
}

pub(super) fn eligible(m: &SurfaceMaterial) -> bool {
    !m.blended()
        && m.outline.is_none()
        && m.planar_reflector.is_none()
        && m.emission_render_texture.is_none()
}

impl Population {
    pub(super) fn mark_bounds(
        &self,
        footprints: &mut super::footprints::Footprints,
        radius: f32,
        group: u32,
    ) {
        for c in &self.chunks {
            let (lo, hi, rad_env) = c.exact_pivot_box(radius).unwrap();
            let (mut sf, _) = ScatterFootprint::new(lo, hi, rad_env);
            for prior in [c.submitted_box, c.pending_box].into_iter().flatten() {
                sf.cov_lo = sf.cov_lo.min(prior.0);
                sf.cov_hi = sf.cov_hi.max(prior.1);
            }
            let bounds = sf.bounds();
            footprints.mark_bounds(Departure {
                reach: 0.,
                pose: Mat4::IDENTITY,
                bounds,
                group,
                scatter_box: Some(sf),
            });
        }
    }

    pub(crate) fn begin_frame(&mut self) {
        if self.submitted_version == self.box_version {
            if self.pending_version.take().is_some() {
                for c in &mut self.chunks {
                    c.pending_box = None;
                }
            }
            return;
        }
        for c in &mut self.chunks {
            let [lo, hi] = c.bounds(self.radius);
            c.pending_box = Some((ExactVec3::from_vec3(lo), ExactVec3::from_vec3(hi)));
        }
        self.pending_version = Some(self.box_version);
    }

    pub(crate) fn finish_frame(&mut self) {
        let Some(version) = self.pending_version.take() else {
            return;
        };
        for c in &mut self.chunks {
            if let Some(pending) = c.pending_box.take() {
                c.submitted_box = Some(pending);
            }
        }
        self.submitted_version = version;
    }

    pub fn sides(&self) -> [(bool, Range<u32>); 2] {
        [(false, 0..self.split), (true, self.split..self.count)]
    }

    pub fn side_chunks(&self, mirrored: bool) -> Range<u32> {
        let front = self.chunks.partition_point(|c| c.range.start < self.split) as u32;
        if mirrored {
            front..self.chunks.len() as u32
        } else {
            0..front
        }
    }
    pub(super) fn check_levels(
        &self,
        limits: &wgpu::Limits,
        model: &Model,
        change: Option<(usize, usize)>,
    ) -> Result<(), SceneError> {
        // Each mesh and handedness binds its own compacted buffer. Both
        // phases and every level have disjoint full-capacity regions.
        let max = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let front_chunks = self.side_chunks(false).len() as u32;
        let back_chunks = self.side_chunks(true).len() as u32;
        let max_chunks = front_chunks.max(back_chunks);
        for (i, m) in model.meshes.iter().enumerate() {
            if !m.scatter_drawable() {
                continue;
            }
            let levels = 1 + change.filter(|x| x.0 == i).map_or(m.lods.len(), |x| x.1) as u64;
            let n = u64::from(self.split.max(self.count - self.split));
            if n * levels * 2 * size_of::<crate::shading::vertex::DrawInstance>() as u64 > max
                || levels * 2 * 16 + u64::from(max_chunks) * 4 > max
                || dispatch_side(max_chunks)
                    .iter()
                    .any(|&d| d > limits.max_compute_workgroups_per_dimension)
            {
                return Err(SceneError::DeviceLimit);
            }
        }
        Ok(())
    }
    pub(super) fn check_radius(&self, radius: f32) -> Result<(), SceneError> {
        if self.chunks.iter().all(|c| {
            let [lo, hi] = c.bounds(radius);
            // The occlusion walk uses the full width of the local box.
            lo.is_finite() && hi.is_finite() && (hi - lo).is_finite()
        }) {
            Ok(())
        } else {
            Err(SceneError::InvalidPose)
        }
    }
    pub fn fits_origin(&self, to: Vec3) -> bool {
        self.chunks.iter().all(|c| {
            let next = c.anchor.sub_vec3(to);
            let (hi, _, _, _) = next.split3();
            let chunk = Chunk {
                anchor: next,
                submitted_box: None,
                pending_box: None,
                range: c.range.clone(),
                data: c.data,
            };
            let [lo_b, hi_b] = chunk.bounds(self.radius);
            let prior_ok =
                [c.submitted_box, c.pending_box]
                    .into_iter()
                    .flatten()
                    .all(|(plo, phi)| {
                        plo.sub_vec3(to).round_down_vec3().is_finite()
                            && phi.sub_vec3(to).round_up_vec3().is_finite()
                    });
            hi.is_finite()
                && lo_b.is_finite()
                && hi_b.is_finite()
                && (hi_b - lo_b).is_finite()
                && prior_ok
        })
    }
    pub fn rebase(&mut self, queue: &wgpu::Queue, to: Vec3) {
        for c in &mut self.chunks {
            c.anchor = c.anchor.sub_vec3(to);
            if let Some((lo, hi)) = &mut c.submitted_box {
                *lo = lo.sub_vec3(to);
                *hi = hi.sub_vec3(to);
            }
            if let Some((lo, hi)) = &mut c.pending_box {
                *lo = lo.sub_vec3(to);
                *hi = hi.sub_vec3(to);
            }
            let (hi, lo, lo2, tail) = c.anchor.split3();
            c.data.anchor = hi.extend(f32::from_bits(c.range.start)).to_array();
            c.data.anchor_lo = lo.extend(f32::from_bits(tail)).to_array();
            c.data.anchor_lo2 = lo2.extend(0.).to_array();
        }
        self.box_version += 1;
        self.upload_chunks(queue)
    }
    fn upload_chunks(&self, queue: &wgpu::Queue) {
        // Bounded stack staging even for a large origin shift.
        for (i, group) in self.chunks.chunks(128).enumerate() {
            let mut data = [self.chunks[0].data; 128];
            for (out, c) in data.iter_mut().zip(group) {
                *out = c.data
            }
            crate::counters::write_buffer(
                queue,
                &self.buffer,
                (size_of::<Header>() + i * 128 * size_of::<ChunkData>()) as u64,
                bytemuck::cast_slice(&data[..group.len()]),
            );
        }
    }
}

impl Mesh {
    pub(crate) fn scatter_drawable(&self) -> bool {
        self.count >= 3 && self.ranges.bounds().is_some()
    }
}

impl Scene {
    pub(crate) fn scatter_radius(&self, mesh: &Mesh, values: SurfaceMaterial) -> f32 {
        self.scatter_level_radius(mesh, values, &mesh.lods)
    }

    pub(super) fn scatter_level_radius(
        &self,
        mesh: &Mesh,
        values: SurfaceMaterial,
        levels: &[crate::lod::MeshLod],
    ) -> f32 {
        let extent = |m: &Mesh| {
            m.ranges
                .bounds()
                .map_or(0., |[a, b]| a.abs().max(b.abs()).max_element())
        };
        levels
            .iter()
            .map(|l| extent(&self.drawn_model(l.model).meshes[l.mesh]))
            .fold(extent(mesh), f32::max)
            + values.shader.map_or(0., |s| s.displacement_bound)
    }

    /// Install a prepared population. It holds its model until removal.
    pub fn add_scatter(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        batch: ScatterBatch,
    ) -> Result<ScatterId, SceneError> {
        let model = self.models.get(batch.model)?;
        if model.deformation.is_some() {
            return Err(SceneError::DeformingModel);
        }
        if !model.meshes.iter().any(Mesh::scatter_drawable)
            || model
                .meshes
                .iter()
                .filter(|m| m.scatter_drawable())
                .any(|m| !eligible(&self.drawn_material(m.material).values))
            || batch
                .distance_fade
                .as_ref()
                .is_some_and(|r| !(r.start >= 0. && r.start < r.end && r.end.is_finite()))
        {
            return Err(SceneError::InvalidScatter);
        }
        let header = Header {
            split: batch.split,
            chunks: batch.chunks.len() as u32,
            fade: batch
                .distance_fade
                .as_ref()
                .map_or([0.; 2], |f| [f.start, f.end]),
        };
        let at = (size_of::<Header>() + batch.chunks.len() * size_of::<ChunkData>()) as u64;
        let bytes = at + batch.records.len() as u64 * size_of::<ScatterRecord>() as u64;
        let limits = device.limits();
        if bytes
            > limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size)
        {
            return Err(SceneError::DeviceLimit);
        }
        let p = Population {
            model: batch.model,
            casts: batch.casts_shadows,
            fades: batch.distance_fade.is_some(),
            chunks: batch.chunks,
            split: batch.split,
            count: batch.records.len() as u32,
            radius: model
                .meshes
                .iter()
                .filter(|m| m.scatter_drawable())
                .map(|m| self.scatter_radius(m, self.drawn_material(m.material).values))
                .fold(0., f32::max),
            box_version: 1,
            submitted_version: 0,
            pending_version: None,
            buffer: crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("scatter placements"),
                    size: bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            ),
        };
        p.check_levels(&limits, model, None)?;
        p.check_radius(p.radius)?;
        crate::counters::write_buffer(queue, &p.buffer, 0, bytemuck::bytes_of(&header));
        p.upload_chunks(queue);
        crate::counters::write_buffer(queue, &p.buffer, at, bytemuck::cast_slice(&batch.records));
        if p.casts {
            self.scatter_casters = super::next_generation();
        }
        let id = self.scatter.insert(p);
        self.mark_scatter(id, None);
        Ok(id)
    }
    /// Release the population. Vacated coverage survives until submission.
    pub fn remove_scatter(&mut self, id: ScatterId) -> Result<(), SceneError> {
        if self.scatter.get(id).is_none() {
            return Err(SceneError::UnknownScatter);
        }
        self.mark_scatter(id, None);
        if self.scatter.remove(id).unwrap().casts {
            self.scatter_casters = super::next_generation();
        }
        Ok(())
    }
    fn mark_scatter(&mut self, id: ScatterId, edit: Option<(MaterialId, SurfaceMaterial)>) {
        let p = self.scatter.get(id).unwrap();
        let mut radius = 0f32;
        for m in self
            .models
            .get(p.model)
            .unwrap()
            .meshes
            .iter()
            .filter(|m| m.scatter_drawable())
        {
            let v = self.materials.get(m.material).unwrap().values;
            let r = self.scatter_radius(m, v);
            radius = radius.max(r);
            let old_r = edit
                .map(|(_, old)| self.scatter_radius(m, old))
                .unwrap_or(r);
            let mut mark = |r, group| p.mark_bounds(&mut self.footprints, r, group);
            if let Some((material, old)) = edit {
                if m.material != material {
                    continue;
                }

                if old.visibility_group != v.visibility_group {
                    mark(old_r, old.visibility_group)
                }
                mark(r.max(old_r), v.visibility_group);
            } else {
                mark(r, v.visibility_group)
            }
        }
        let pop = self.scatter.get_mut(id).unwrap();
        if pop.radius != radius {
            pop.radius = radius;
            pop.box_version += 1;
        }
    }
    pub(super) fn scatter_material_edit(&mut self, id: MaterialId, old: SurfaceMaterial) {
        let users = &self.materials.get(id).unwrap().users;
        let ids: Vec<_> = self
            .scatter
            .iter()
            .filter(|(_, p)| users.contains_key(&p.model))
            .map(|x| x.0)
            .collect();
        for key in ids {
            self.mark_scatter(key, Some((id, old)))
        }
    }
    pub(super) fn scatter_model_edit(&mut self, id: ModelId) {
        let ids: Vec<_> = self
            .scatter
            .iter()
            .filter(|(_, p)| p.model == id)
            .map(|x| x.0)
            .collect();
        for key in ids {
            self.mark_scatter(key, None)
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::{content::identity::Identity, test_support};

    #[test]
    fn spatial_partition_preserves_shear_and_winding() {
        let model = ModelId::issue(1, 1);
        let placements: Vec<_> = (0..197)
            .map(|i| {
                let mut pose = Mat4::from_translation(Vec3::new((i * 97 % 197) as f32, 2., 3.));
                pose.x_axis.x = if i % 3 == 0 { -2. } else { 2. };
                pose.y_axis.x = 0.25;
                ScatterInstance {
                    pose,
                    shader_data: [i as f32, 0., 0., 0.],
                }
            })
            .collect();
        let batch = std::thread::spawn(move || ScatterBatch::new(model, &placements).unwrap())
            .join()
            .unwrap();
        let mut seen = [false; 197];
        for c in &batch.chunks {
            let [lo, hi] = c.bounds(3.);
            for k in c.range.clone() {
                let record = batch.records[k as usize];
                let i = record.shader_data[0] as usize;
                assert!(!std::mem::replace(&mut seen[i], true));
                let original = Vec3::new((i * 97 % 197) as f32, 2., 3.);
                let displaced =
                    original + Vec3::new(if i.is_multiple_of(3) { -1.5 } else { 2.5 }, 2., 3.);
                let transformed = Vec3::from_array(
                    record
                        .rows
                        .map(|row| Vec4::from(row).dot(Vec4::new(1., 2., 3., 1.))),
                ) + c.anchor.round_vec3();
                assert_eq!(transformed, displaced);
                assert_eq!(k >= batch.split, i.is_multiple_of(3));
                for p in [original, displaced] {
                    assert!(p.cmpge(lo).all() && p.cmple(hi).all());
                }
            }
        }
        assert!(seen.into_iter().all(|b| b));
    }

    #[test]
    fn scatter_dependent_columns_are_singular() {
        for pose in [
            Mat4::from_cols(
                Vec4::new(709., 398., 670., 0.),
                Vec4::new(353., 275., 244., 0.),
                Vec4::new(356., 123., 426., 0.),
                Vec4::W,
            ),
            Mat4::from_cols(
                Vec4::new(183_791., 330_027., 419_004., 0.),
                Vec4::new(183_791., 330_027., 419_004., 0.),
                Vec4::new(499_979., 385_088., 415_634., 0.),
                Vec4::W,
            ),
        ] {
            assert!(matches!(
                ScatterBatch::new(ModelId::issue(1, 1), &[ScatterInstance::new(pose)]),
                Err(SceneError::InvalidPose)
            ));
        }
    }

    #[test]
    fn scatter_refuses_overflowing_chunk_span() {
        let Some((d, q)) = test_support::device() else {
            return;
        };
        let mut scene = Scene::new(&d, &q);
        let model = scene.add_asset(&d, &q, test_support::cube()).unwrap().model;
        let huge = [ScatterInstance::new(
            Mat4::from_translation(Vec3::X * 3e38)
                * Mat4::from_scale(Vec3::new(1e38, 1e-18, 1e-18)),
        )];
        let batch = ScatterBatch::new(model, &huge).unwrap();
        assert!(matches!(
            scene.add_scatter(&d, &q, batch),
            Err(SceneError::InvalidPose)
        ));
        // Opposite extreme pivots and sub-f64-ULP sparse pairs split into
        // separate bounded chunks cleanly.
        let placements =
            [-2e38, 2e38].map(|x| ScatterInstance::new(Mat4::from_translation(Vec3::X * x)));
        let split = ScatterBatch::new(model, &placements).unwrap();
        assert_eq!(split.chunks.len(), 2);
        let id = scene.add_scatter(&d, &q, split).unwrap();
        scene.remove_scatter(id).unwrap();
        let tiny_and_far = [2.0f32.powi(-60), 1024.]
            .map(|x| ScatterInstance::new(Mat4::from_translation(Vec3::X * x)));
        let split_tiny = ScatterBatch::new(model, &tiny_and_far).unwrap();
        assert_eq!(split_tiny.chunks.len(), 2);
        assert_eq!(split_tiny.chunks[0].anchor.round_vec3().x, 2.0f32.powi(-60));
        let n = f32::MIN_POSITIVE;
        let sub_pair =
            [n, 2.5 * n].map(|x| ScatterInstance::new(Mat4::from_translation(Vec3::X * x)));
        let split_sub = ScatterBatch::new(model, &sub_pair).unwrap();
        assert_eq!(split_sub.chunks.len(), 2);
        scene.remove_model(model).unwrap();
    }

    #[test]
    fn scatter_rebased_edits_share_footprints() {
        let Some((d, q)) = test_support::device() else {
            return;
        };
        let mut scene = Scene::new(&d, &q);
        let ids = scene.add_asset(&d, &q, test_support::cube()).unwrap();
        let placements: Vec<_> = (0..50_000)
            .map(|x| ScatterInstance::new(Mat4::from_translation(Vec3::X * x as f32)))
            .collect();
        scene
            .add_scatter(&d, &q, ScatterBatch::new(ids.model, &placements).unwrap())
            .unwrap();
        scene.test_frame(&d, &q);
        let id = ids.materials[0];
        let mut m = scene.material(id).unwrap();
        m.base[0] = 0.25;
        scene.set_material(&q, id, m).unwrap();
        assert_eq!(scene.footprints.departure_count(), 782);
        // Two successive 0.1 m origin shifts must keep chunk footprints bit-equal
        // to recomputed f64 anchors, avoiding false overflow past 1,024.
        scene.move_origin(&d, &q, Vec3::X * 0.1).unwrap();
        scene.move_origin(&d, &q, Vec3::X * 0.1).unwrap();
        m.base[0] = 0.5;
        scene.set_material(&q, id, m).unwrap();
        assert!(!scene.footprints.overflowed());
        assert_eq!(scene.footprints.departure_count(), 782);
    }

    #[test]
    fn invalid_content_and_foreign_or_stale_handles_do_not_mutate_a_population() {
        let Some((d, q)) = test_support::device() else {
            return;
        };
        let mut scene = Scene::new(&d, &q);
        let mut other = Scene::new(&d, &q);
        let ids = scene.add_asset(&d, &q, test_support::cube()).unwrap();
        let model = ids.model;
        let new = || ScatterBatch::new(model, &[ScatterInstance::new(Mat4::IDENTITY)]).unwrap();
        assert!(matches!(
            ScatterBatch::new(model, &[]),
            Err(SceneError::InvalidScatter)
        ));
        for pose in [Mat4::ZERO, Mat4::NAN, crate::perspective(1., 1., 0.1)] {
            assert!(matches!(
                ScatterBatch::new(model, &[ScatterInstance::new(pose)]),
                Err(SceneError::InvalidPose)
            ));
        }
        let mut bad = new();
        bad.distance_fade = Some(1.0..1.0);
        assert!(matches!(
            scene.add_scatter(&d, &q, bad),
            Err(SceneError::InvalidScatter)
        ));
        assert!(matches!(
            other.add_scatter(&d, &q, new()),
            Err(SceneError::UnknownModel)
        ));
        let first = scene.add_scatter(&d, &q, new()).unwrap();
        assert!(matches!(
            other.remove_scatter(first),
            Err(SceneError::UnknownScatter)
        ));
        let m = ids.materials[0];
        let v = scene.material(m).unwrap();
        for change in [
            SurfaceMaterial {
                outline: Some(Default::default()),
                ..v
            },
            SurfaceMaterial {
                transmission: 1.,
                ..v
            },
        ] {
            assert!(matches!(
                scene.set_material(&q, m, change),
                Err(SceneError::InvalidScatter)
            ));
        }
        assert!(matches!(
            scene.remove_model(model),
            Err(SceneError::ModelInUse)
        ));
        assert!(matches!(
            scene.set_model(&d, &q, model, crate::PreparedModel::new(vec![]).unwrap()),
            Err(SceneError::ModelInUse)
        ));
        scene.remove_scatter(first).unwrap();
        let second = scene.add_scatter(&d, &q, new()).unwrap();
        assert!(matches!(
            scene.remove_scatter(first),
            Err(SceneError::UnknownScatter)
        ));
        scene.remove_scatter(second).unwrap();
        scene.remove_model(model).unwrap();
    }

    #[test]
    fn a_registration_that_overflows_the_view_keeps_the_prior_lod_users() {
        let Some((_, d, q)) = test_support::counted_device_choosing(|_, limits| {
            limits.max_storage_buffer_binding_size = 4 << 20;
            wgpu::Features::empty()
        }) else {
            return;
        };
        let mut scene = Scene::new(&d, &q);
        let [model, a, b] =
            std::array::from_fn(|_| scene.add_asset(&d, &q, test_support::cube()).unwrap().model);
        let level = |model| crate::lod::MeshLod {
            model,
            mesh: 0,
            max_error: 0.25,
        };
        scene.set_mesh_lods(model, 0, vec![level(a)]).unwrap();
        // The immutable rows and two levels fit, three levels in two
        // visibility phases exceed this device's storage binding limit.
        let placements = vec![ScatterInstance::new(Mat4::IDENTITY); 40_000];
        let make = || ScatterBatch::new(model, &placements).unwrap();
        let id = scene.add_scatter(&d, &q, make()).unwrap();
        assert!(matches!(
            scene.set_mesh_lods(model, 0, vec![level(a), level(b)]),
            Err(SceneError::DeviceLimit)
        ));
        assert!(matches!(scene.remove_model(a), Err(SceneError::ModelInUse)));
        scene.remove_model(b).unwrap();
        scene.remove_scatter(id).unwrap();
        scene
            .set_mesh_lods(model, 0, vec![level(a), level(a)])
            .unwrap();
        assert!(matches!(
            scene.add_scatter(&d, &q, make()),
            Err(SceneError::DeviceLimit)
        ));
        scene.remove_model(model).unwrap();
    }

    #[test]
    fn scatter_does_not_intercept_a_portable_ray() {
        let Some((d, q)) = test_support::device() else {
            return;
        };
        let mut scene = Scene::new(&d, &q);
        let model = scene.add_asset(&d, &q, test_support::cube()).unwrap().model;
        let ordinary = scene
            .add_instance(
                &d,
                &q,
                crate::InstanceState {
                    pose: Mat4::from_translation(-Vec3::Z * 6.),
                    ..crate::InstanceState::new(model)
                },
                crate::Mobility::Static,
            )
            .unwrap();
        let batch = ScatterBatch::new(
            model,
            &[ScatterInstance::new(Mat4::from_translation(-Vec3::Z * 3.))],
        )
        .unwrap();
        scene.add_scatter(&d, &q, batch).unwrap();
        let cfg = crate::settings::Settings::default();
        let mut renderer = crate::TestRenderer::for_test(&d, &q, [64, 64], &cfg);
        let input = crate::FrameInput::new(crate::Camera {
            view: Mat4::IDENTITY,
            projection: crate::perspective(1., 1., 0.1),
            eye: Vec3::ZERO,
        });
        let data = test_support::observe_ray_hits(
            &d,
            &q,
            &mut renderer,
            &mut scene,
            &input,
            &cfg,
            r#"
@group(3) @binding(0) var<storage,read_write> output:array<vec4<f32>>;
@compute @workgroup_size(1) fn observe(){
 let o=vec3(0.1,0.,0.);
 let d=vec3(0.,0.,-1.);
 let hit=scene_decode_hit(scene_trace_nearest(SceneRay(vec4(o,0.),vec4(d,10.)),SCENE_SIDES_AS_RASTER),o,d);
 output[0]=vec4(hit.distance,f32(hit.instance_id),0.,select(0.,1.,hit.hit));
}"#,
            1,
        );
        assert_eq!(data[0], [5.5, ordinary.index() as f32, 0., 1.]);
    }

    #[test]
    fn exact_f32_preserves_multi_step_rebase_and_split3() {
        // Finding 1: 512 - 2^-24 - (-2^-25 + 2^-49) = 512 - 2^-25 - 2^-49.
        // hi = 512, lo = -2^-25, lo2 = -2^-49, tail = 0.
        let a = ExactF32::from_f32(512.)
            .sub_f32(2f32.powi(-24))
            .sub_f32(-2f32.powi(-25) + 2f32.powi(-49));
        let (hi, lo, lo2, tail) = a.split3();
        assert_eq!(hi, 512.);
        assert_eq!(lo, -2f32.powi(-25));
        assert_eq!(lo2, -2f32.powi(-49));
        assert_eq!(tail, 0);
        // Adding off = -511 gives 1 - 2^-25 - 2^-49, strictly below the 1 - 2^-25 tie.
        let reconstructed = a.sub_f32(511.).round_f32();
        assert_eq!(reconstructed, 1. - 2f32.powi(-24));

        // Subnormal exactness: 1.5N - N = 0.5N.
        let n = f32::MIN_POSITIVE;
        let sub = ExactF32::from_f32(1.5 * n).sub_f32(n);
        assert_eq!(sub.split3(), (0.5 * n, 0., 0., 0));
    }
}
