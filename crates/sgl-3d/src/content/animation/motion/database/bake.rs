//! Offline feature preparation from sgl-tech ab71397, build_mm_db.py
//! and prepare.py (MIT, Steve Pryde). No source rig or importer is assumed.
use super::super::{Binding, HORIZONS, IkWorkspace, MotionFoot, MotionTake, Pose, Rig};
use super::{
    FEATURES, FIXED, HORIZON, MotionDatabase, MotionError, Quat, Vec3, trajectory_features,
};

impl MotionDatabase {
    /// Prepare the bytes consumed by [Self::from_bytes] from grounded 60 Hz
    /// performances. Bake once per rig and set of takes, outside the frame loop.
    /// Supply the same joints (hips first) and feet as for the character.
    ///
    /// Give each take continuous heading, a level root at Y=0, and both
    /// support scores on every sample. Only rows with 36 successors can win
    /// a search. Clip order, including any mirrors, determines tie breaking.
    pub fn bake(
        rig: &Rig,
        joints: &[usize],
        feet: [MotionFoot; 2],
        takes: &[MotionTake],
    ) -> Result<Vec<u8>, MotionError> {
        let mut pose = Pose::rest(rig);
        let mut work = IkWorkspace::default();
        let binding = Binding::new(rig, joints, feet, &pose, &mut work)?;
        let mut bytes = vec![0; FEATURES * 4];
        let mut stats = Scales::default();
        let mut samples = Vec::new();
        for take in takes {
            if take.joints() != joints.len() {
                return Err(MotionError::InvalidRig);
            }
            let frames = &take.frames;
            let last = frames.len() - 1;
            // The countdown column is stored as f32 and must remain exact.
            if last > 1 << 24
                || frames
                    .iter()
                    .any(|f| f.root.pos.y != 0. || f.contacts.is_none())
            {
                return Err(MotionError::InvalidTake);
            }
            let width = FIXED + 4 * joints.len();
            let size = width
                .checked_mul(4)
                .and_then(|stride| stride.checked_mul(frames.len()))
                .ok_or(MotionError::InvalidDatabase)?;
            bytes
                .try_reserve(size)
                .map_err(|_| MotionError::InvalidDatabase)?;
            samples.clear();
            for (i, frame) in frames.iter().enumerate() {
                let rotations = take.body(i).rotations.iter().copied().map(Quat::from_array);
                binding.write_pose(&mut pose, rig, frame.hip, rotations);
                samples.push(binding.observe(&pose, rig, frame.hip, feet, &mut work)?);
            }
            for (i, frame) in frames.iter().enumerate() {
                let mut features = [0.; FEATURES];
                let future = HORIZONS.map(|d| frames[(i + d).min(last)].root);
                trajectory_features(frame.root, future, &mut features);
                let prev = i.saturating_sub(1);
                let next = (i + 1).min(last);
                let (a, b) = (frames[prev].root, frames[next].root);
                // Use centred differences in world space (one-sided at
                // endpoints). Difference the roots before adding offsets.
                let inv = frame.root.rotation().inverse();
                let velocity = |p: Vec3, q: Vec3| {
                    let travel = (b.pos - a.pos) + (b.rotation() * q - a.rotation() * p);
                    inv * travel * (60. / (next - prev) as f32)
                };
                for j in 0..2 {
                    let k = 12 + 6 * j;
                    let v = velocity(samples[prev].ankles[j], samples[next].ankles[j]);
                    features[k..k + 3].copy_from_slice(&samples[i].ankles[j].to_array());
                    features[k + 3..k + 6].copy_from_slice(&v.to_array());
                }
                let hip = velocity(samples[prev].hip, samples[next].hip);
                features[24..27].copy_from_slice(&hip.to_array());
                if i > 0 {
                    features[27..].copy_from_slice(&binding.rates(
                        &samples[prev],
                        &samples[i],
                        feet,
                    ));
                }
                if !features.iter().all(|v| v.is_finite()) {
                    return Err(MotionError::InvalidTake);
                }
                if last - i >= HORIZON {
                    stats.include(&features);
                }
                let root = frame.root;
                let row = std::iter::once((last - i) as f32)
                    .chain(features)
                    .chain([root.pos.x, root.pos.z, root.yaw])
                    .chain(frame.hip.to_array())
                    .chain(frame.contacts.unwrap())
                    .chain(take.body(i).rotations.as_flattened().iter().copied());
                bytes.extend(row.flat_map(f32::to_le_bytes));
            }
        }
        for (chunk, weight) in bytes.chunks_exact_mut(4).zip(stats.weights()?) {
            chunk.copy_from_slice(&weight.to_le_bytes());
        }
        Ok(bytes)
    }
}

// Welford's algorithm keeps one set of population moments for all takes.
#[derive(Default)]
struct Scales {
    count: f64,
    mean: [f64; FEATURES],
    m2: [f64; FEATURES],
}
impl Scales {
    fn include(&mut self, row: &[f32; FEATURES]) {
        self.count += 1.;
        for (i, &x) in row.iter().enumerate() {
            let x = f64::from(x);
            let d = x - self.mean[i];
            self.mean[i] += d / self.count;
            self.m2[i] += d * (x - self.mean[i]);
        }
    }
    fn weights(self) -> Result<[f32; FEATURES], MotionError> {
        if self.count == 0. {
            return Err(MotionError::InvalidDatabase);
        }
        let mut out = [0.; FEATURES];
        let deviation = self.m2.map(|v| (v / self.count).sqrt());
        for (group, weight) in [
            (0..12, 2.2),
            (12..15, 1.),
            (15..18, 0.7),
            (18..21, 1.),
            (21..24, 0.7),
            (24..27, 1.),
            (27..30, 0.4),
        ] {
            let mean = deviation[group.clone()].iter().sum::<f64>() / group.len() as f64;
            if mean > 0. {
                out[group].fill(weight / mean);
            }
        }
        for target in out[..12].chunks_exact_mut(4) {
            target[0] *= 1.25;
            target[1] *= 1.25;
        }
        let weights = out.map(|v| v as f32);
        if weights.iter().all(|w| w.is_finite()) {
            Ok(weights)
        } else {
            Err(MotionError::InvalidDatabase)
        }
    }
}
