//! SGMM v1. Only the playback blocks survive loading in their wire format.
use super::super::ground::{PLANT, RELEASE};
use super::{
    Arc, Body, FEATURES, Features, HORIZON, MotionDatabase, MotionError, MotionRoot, MotionTake,
    Quat, Vec3, index,
};

const BLOCK: usize = 256;
const HEADER: usize = 20 + FEATURES * 4;
const SCALE: f32 = u16::MAX as f32;
const FIXED: usize = 22; // root, hip and contacts

fn prefix(joints: usize) -> usize {
    (3 + 4 * joints) * 8
}
fn stride(joints: usize) -> usize {
    FIXED + joints.div_ceil(4) + 6 * joints
}

// Joint count is bounded by u16. Check all row products before slicing
// or allocating, including on 32-bit targets.
fn size(joints: usize, rows: usize, takes: usize) -> Option<usize> {
    let tables = HEADER.checked_add(4usize.checked_mul(takes)?)?;
    let ranges = prefix(joints).checked_mul(rows.div_ceil(BLOCK))?;
    tables
        .checked_add(ranges)?
        .checked_add((FEATURES * 4 + stride(joints)).checked_mul(rows)?)
}

fn word(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap())
}
fn uint(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn float(bytes: &[u8], offset: usize) -> f32 {
    f32::from_bits(uint(bytes, offset))
}

pub(super) fn load(bytes: &[u8], joints: usize) -> Option<MotionDatabase> {
    if bytes.len() < HEADER
        || &bytes[..4] != b"SGMM"
        || word(bytes, 4) != 1
        || joints == 0
        || word(bytes, 6) as usize != joints
        || uint(bytes, 16) != 0
    {
        return None;
    }
    let n = uint(bytes, 8) as usize;
    let t = uint(bytes, 12) as usize;
    if t == 0 || t > n || size(joints, n, t)? != bytes.len() {
        return None;
    }
    let weights = std::array::from_fn(|j| float(bytes, 20 + 4 * j));
    if weights.iter().any(|&w| !w.is_finite() || w < 0.) {
        return None;
    }
    let (lengths, rest) = bytes[HEADER..].split_at(4 * t);
    let lengths = lengths.chunks_exact(4).map(|b| uint(b, 0));
    let mut sum = 0u32;
    let mut searchable = false;
    for count in lengths.clone() {
        if count == 0 {
            return None;
        }
        sum = sum.checked_add(count)?;
        searchable |= count > HORIZON as u32;
    }
    if !searchable || sum as usize != n {
        return None;
    }
    let (features, blocks) = rest.split_at(n * FEATURES * 4);
    validate_blocks(blocks, joints, n)?;
    let mut rows = Vec::new();
    rows.try_reserve_exact(n).ok()?;
    for row in features.chunks_exact(FEATURES * 4) {
        rows.push(index::weighted(
            std::array::from_fn(|j| float(row, j * 4)),
            &weights,
        )?);
    }
    let mut owned_blocks = Vec::new();
    owned_blocks.try_reserve_exact(blocks.len()).ok()?;
    owned_blocks.extend_from_slice(blocks);
    let samples = Samples {
        joints,
        blocks: owned_blocks.into(),
    };
    let mut rem = Vec::new();
    rem.try_reserve_exact(n).ok()?;
    rem.extend(lengths.flat_map(|n| (0..n).rev()));
    let remaining: Arc<[u32]> = rem.into();
    let index = Arc::new(index::Index::new(weights, rows, &remaining));
    Some(MotionDatabase {
        samples,
        remaining,
        index,
    })
}

fn row_in_blocks(blocks: &[u8], joints: usize, i: usize) -> Row<'_> {
    let width = stride(joints);
    let header = prefix(joints);
    let start = i / BLOCK * (header + BLOCK * width);
    let (ranges, rows) = blocks[start..].split_at(header);
    let offset = i % BLOCK * width;
    Row {
        ranges,
        data: &rows[offset..offset + width],
        joints,
    }
}

fn validate_blocks(blocks: &[u8], joints: usize, n: usize) -> Option<()> {
    let mut used = vec![0u8; joints];
    for first in (0..n).step_by(BLOCK) {
        let ranges = row_in_blocks(blocks, joints, first).ranges;
        for pair in ranges.chunks_exact(8) {
            let (l, h) = (float(pair, 0), float(pair, 4));
            if l > h || !(h - l).is_finite() {
                return None;
            }
        }
        used.fill(0);
        for i in first..(first + BLOCK).min(n) {
            let row = row_in_blocks(blocks, joints, i);
            if !row.root().finite() || !row.hip().is_finite() {
                return None;
            }
            let tail = joints % 4;
            if tail != 0 && row.data[FIXED + joints / 4] >> (2 * tail) != 0 {
                return None;
            }
            for (j, mask) in used.iter_mut().enumerate() {
                let omitted = row.omitted(j);
                *mask |= 0b1111 ^ (1 << omitted);
                let (_, sum) = row.retained(j, omitted);
                if !sum.is_finite() || sum > 1. {
                    return None;
                }
            }
        }
        for (j, &mask) in used.iter().enumerate() {
            if mask != 0b1111 {
                let unused = (!mask).trailing_zeros() as usize;
                let offset = (3 + 4 * j + unused) * 8;
                if float(ranges, offset) != 0. || float(ranges, offset + 4) != 0. {
                    return None;
                }
            }
        }
    }
    Some(())
}

#[derive(Debug, Clone)]
pub(super) struct Samples {
    pub(super) joints: usize,
    blocks: Arc<[u8]>,
}

impl Samples {
    pub(super) fn row(&self, i: usize) -> Row<'_> {
        row_in_blocks(&self.blocks, self.joints, i)
    }
}

#[derive(Clone, Copy)]
pub(in super::super) struct Row<'a> {
    ranges: &'a [u8],
    data: &'a [u8],
    joints: usize,
}

impl Row<'_> {
    pub(super) fn root(self) -> MotionRoot {
        MotionRoot {
            pos: Vec3::new(float(self.data, 0), 0., float(self.data, 4)),
            yaw: float(self.data, 8),
        }
    }
    pub(in super::super) fn contacts(self) -> [f32; 2] {
        [18, 20].map(|i| word(self.data, i) as f32 / SCALE)
    }
    fn component(self, channel: usize, offset: usize) -> f32 {
        let l = float(self.ranges, channel * 8);
        let h = float(self.ranges, channel * 8 + 4);
        l + (h - l) * (word(self.data, offset) as f32 / SCALE)
    }
    pub(in super::super) fn hip(self) -> Vec3 {
        Vec3::from_array([0, 1, 2].map(|j| self.component(j, 12 + 2 * j)))
    }
    fn omitted(self, j: usize) -> usize {
        ((self.data[FIXED + j / 4] >> (2 * (j % 4))) & 3) as usize
    }
    fn retained(self, j: usize, omitted: usize) -> ([f32; 4], f32) {
        let mut offset = FIXED + self.joints.div_ceil(4) + 6 * j;
        let mut q = [0.; 4];
        let mut sum = 0.;
        for (k, v) in q.iter_mut().enumerate() {
            if k != omitted {
                *v = self.component(3 + 4 * j + k, offset);
                sum += *v * *v;
                offset += 2;
            }
        }
        (q, sum)
    }
    pub(in super::super) fn rotation(self, j: usize) -> Quat {
        let omitted = self.omitted(j);
        let (mut values, sum) = self.retained(j, omitted);
        values[omitted] = (1. - sum).max(0.).sqrt();
        Quat::from_array(values).normalize()
    }
    pub(super) fn body(self, rotations: &mut [[f32; 4]]) -> Body<'_> {
        for (j, q) in rotations.iter_mut().enumerate() {
            *q = self.rotation(j).to_array();
        }
        Body {
            hip: self.hip(),
            rotations,
        }
    }
}

fn canonical(q: [f32; 4]) -> (usize, [f32; 4]) {
    let mut q = Quat::from_array(q).normalize().to_array();
    let mut omit = 0;
    for k in 1..4 {
        if q[k].abs() > q[omit].abs() {
            omit = k;
        }
    }
    if q[omit] < 0. {
        q = q.map(|x| -x);
    }
    (omit, q)
}

fn contact(c: f32) -> u16 {
    let u = (c * SCALE).round() as u16;
    for threshold in [RELEASE, PLANT] {
        if (u as f32 / SCALE > threshold) != (c > threshold) {
            return if c > threshold { u + 1 } else { u - 1 };
        }
    }
    u
}

#[derive(Clone, Copy)]
struct Range(f32, f32);
impl Range {
    const EMPTY: Self = Self(f32::INFINITY, f32::NEG_INFINITY);
    fn include(&mut self, x: f32) {
        self.0 = self.0.min(x);
        self.1 = self.1.max(x);
    }
    fn pack(self, x: f32) -> [u8; 2] {
        let Self(l, h) = self;
        let u = if h == l {
            0
        } else {
            (((x as f64 - l as f64) / (h as f64 - l as f64)) * f64::from(u16::MAX))
                .round()
                .clamp(0., f64::from(u16::MAX)) as u16
        };
        u.to_le_bytes()
    }
}

pub(in super::super) fn encode(
    takes: &[MotionTake],
    rows: &[Features],
    weights: Features,
) -> Result<Vec<u8>, MotionError> {
    use MotionError::InvalidDatabase;
    let joints = takes.first().ok_or(InvalidDatabase)?.joints();
    let j = u16::try_from(joints).map_err(|_| InvalidDatabase)?;
    let n = u32::try_from(rows.len()).map_err(|_| InvalidDatabase)?;
    let t = u32::try_from(takes.len()).map_err(|_| InvalidDatabase)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size(joints, rows.len(), takes.len()).ok_or(InvalidDatabase)?)
        .map_err(|_| InvalidDatabase)?;
    bytes.extend(b"SGMM");
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(j.to_le_bytes());
    bytes.extend(n.to_le_bytes());
    bytes.extend(t.to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(weights.into_iter().flat_map(f32::to_le_bytes));
    for take in takes {
        bytes.extend((take.frames.len() as u32).to_le_bytes());
    }
    for &row in rows {
        index::weighted(row, &weights).ok_or(InvalidDatabase)?;
        bytes.extend(row.into_iter().flat_map(f32::to_le_bytes));
    }
    let mut frames = takes.iter().flat_map(|take| {
        take.frames
            .iter()
            .enumerate()
            .map(move |(i, f)| (f, take.body(i).rotations))
    });
    let mut ranges = vec![Range::EMPTY; 3 + 4 * joints];
    for _ in (0..rows.len()).step_by(BLOCK) {
        ranges.fill(Range::EMPTY);
        for (f, rotations) in frames.clone().take(BLOCK) {
            for (range, x) in ranges.iter_mut().zip(f.hip.to_array()) {
                range.include(x);
            }
            for (joint, &q) in rotations.iter().enumerate() {
                let (omit, values) = canonical(q);
                for (k, x) in values.into_iter().enumerate() {
                    if k != omit {
                        ranges[3 + 4 * joint + k].include(x);
                    }
                }
            }
        }
        for &Range(l, h) in &ranges {
            let pair = if l > h { [0., 0.] } else { [l, h] };
            if !(pair[1] - pair[0]).is_finite() {
                return Err(MotionError::InvalidTake);
            }
            bytes.extend(pair.into_iter().flat_map(f32::to_le_bytes));
        }
        for (f, rotations) in frames.by_ref().take(BLOCK) {
            bytes.extend(
                [f.root.pos.x, f.root.pos.z, f.root.yaw]
                    .into_iter()
                    .flat_map(f32::to_le_bytes),
            );
            for (range, x) in ranges.iter().zip(f.hip.to_array()) {
                bytes.extend(range.pack(x));
            }
            bytes.extend(
                f.contacts
                    .unwrap()
                    .map(contact)
                    .into_iter()
                    .flat_map(u16::to_le_bytes),
            );
            let start = bytes.len();
            bytes.resize(start + joints.div_ceil(4), 0);
            for (joint, &q) in rotations.iter().enumerate() {
                let (omit, values) = canonical(q);
                bytes[start + joint / 4] |= (omit as u8) << (2 * (joint % 4));
                for (k, x) in values.into_iter().enumerate() {
                    if k != omit {
                        bytes.extend(ranges[3 + 4 * joint + k].pack(x));
                    }
                }
            }
        }
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::super::super::MotionFrame;
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test(unsupported = test)]
    fn contact_rounding_preserves_strict_support_decisions() {
        for threshold in [0.32f32, 0.65] {
            for original in [threshold.next_down(), threshold, threshold.next_up()] {
                let decoded = contact(original) as f32 / 65535.;
                assert_eq!(decoded > threshold, original > threshold);
                assert!((decoded - original).abs() <= 1. / 65535.);
            }
        }
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn malformed_databases_are_rejected_before_playback() {
        let frame = MotionFrame {
            root: MotionRoot::default(),
            hip: Vec3::ZERO,
            contacts: Some([0.; 2]),
        };
        let take = MotionTake::new(&[frame; 37], &[Quat::IDENTITY; 37]).unwrap();
        let bytes = encode(&[take], &[[2.; 30]; 37], [1.; 30]).unwrap();
        let rejected = |data: &[u8]| assert!(MotionDatabase::from_bytes(data, 1).is_err());
        for end in [0, 19, 139, 143, bytes.len() - 1] {
            rejected(&bytes[..end]);
        }
        let mut extra = bytes.clone();
        extra.push(0);
        rejected(&extra);
        // One joint, one take. Change independent fields in a valid file.
        let ranges = 144 + 37 * 120;
        let row = ranges + 7 * 8;
        for (offset, value) in [
            (0, 0),
            (4, 2),
            (8, u32::MAX),
            (12, u32::MAX),
            (16, 1),
            (20, (-1f32).to_bits()),
            (20, f32::MAX.to_bits()),
            (140, 36),
            (144, f32::NAN.to_bits()),
            (ranges, 1f32.to_bits()),
            (ranges + 4, f32::INFINITY.to_bits()),
            (row, f32::NAN.to_bits()),
        ] {
            let mut bad = bytes.clone();
            bad[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            rejected(&bad);
        }
        let mut bad = bytes.clone();
        bad[row + 22] |= 4;
        rejected(&bad);
        // A finite, ordered range can still reconstruct an impossible rotation,
        // including one just above unit length (3 * 0.57745^2 = 1.0003455).
        let mut bad = bytes.clone();
        for i in [ranges + 24, ranges + 28] {
            bad[i..i + 4].copy_from_slice(&1.1f32.to_le_bytes());
        }
        rejected(&bad);
        let mut just_over = bytes;
        for channel in 0..3 {
            let offset = ranges + (3 + channel) * 8;
            just_over[offset..offset + 4].copy_from_slice(&0.57745f32.to_le_bytes());
            just_over[offset + 4..offset + 8].copy_from_slice(&0.57745f32.to_le_bytes());
        }
        rejected(&just_over);
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn large_finite_ranges_pack_without_intermediate_overflow() {
        let range = Range(0., 2e34);
        assert_eq!(u16::from_le_bytes(range.pack(1e34)), 32768);
    }
}
