//! Rig-bound leg and shoe geometry and sole probes.
use super::super::{MotionError, Quat, Rig, TwoBoneIk, Vec3, within};
const PLANE_TOLERANCE: f32 = 0.005;

/// Leg and shoe geometry supplied per character. Shoe coordinates are
/// metres from the ankle, with +Z forward, X across the shoe and Y up.
#[derive(Clone, Copy, Debug)]
pub struct MotionFoot {
    pub leg: TwoBoneIk,
    /// Unit knee flexion axis in the knee parent's local frame. Use the
    /// same signed axis when preparing angular rates for this database.
    pub knee_axis: Vec3,
    /// Rotate shoe vectors into the ankle joint's local coordinates.
    pub ankle_from_shoe: Quat,
    /// Heel, ball and toe material points relative to the ankle.
    pub sole: [Vec3; 3],
    pub half_width: f32,
    /// Desired outsole clearance in metres.
    pub margin: f32,
}

impl MotionFoot {
    pub(in super::super) fn validate(self, rig: &Rig, joints: &[usize]) -> Result<(), MotionError> {
        let leg = self.leg;
        if ![leg.root, leg.mid, leg.tip]
            .iter()
            .all(|i| joints.contains(i))
            || leg.root == joints[0]
            || leg.root == leg.mid
            || leg.tip == leg.mid
            || !within(rig, leg.mid, leg.root)
            || !within(rig, leg.tip, leg.mid)
            || !self.knee_axis.is_normalized()
            || !self.ankle_from_shoe.is_normalized()
            || !(leg.max_reach > 0. && leg.max_reach <= 1.)
            || !self.sole.iter().all(|v| v.is_finite())
            || ![self.half_width, self.margin]
                .iter()
                .all(|x| x.is_finite() && *x >= 0.)
        {
            return Err(MotionError::InvalidRig);
        }
        let mut node = Some(leg.tip);
        for _ in 0..rig.nodes.len() {
            let Some(i) = node else { return Ok(()) };
            let n = rig.nodes.get(i).ok_or(MotionError::InvalidRig)?;
            let s = n.rest.scale;
            if !s.is_finite()
                || s.min_element() <= 0.
                || s.max_element() - s.min_element() > s.max_element() * 1e-5
            {
                return Err(MotionError::InvalidRig);
            }
            node = n.parent;
        }
        if node.is_some() {
            return Err(MotionError::InvalidRig);
        }
        Ok(())
    }

    pub(super) fn lowest(self, rotation: Quat) -> Vec3 {
        self.sole
            .into_iter()
            .min_by(|a, b| (rotation * *a).y.total_cmp(&(rotation * *b).y))
            .unwrap()
    }

    pub(super) fn lowest_along(self, rotation: Quat, up: Vec3) -> Vec3 {
        self.sole
            .into_iter()
            .min_by(|a, b| up.dot(rotation * *a).total_cmp(&up.dot(rotation * *b)))
            .unwrap()
    }
}

impl MotionFoot {
    pub(super) fn probe(
        self,
        point: Vec3,
        boot: Quat,
        gradient: Vec3,
        sample: &mut impl FnMut(Vec3) -> Result<Option<f32>, MotionError>,
    ) -> Result<Option<(f32, Vec3)>, MotionError> {
        let lateral = boot * Vec3::X * self.half_width;
        let mut material = Vec3::ZERO;
        // A pivot can leave the heel and toe on different surfaces.
        // Compare the height of each material point with the ground
        // directly below it, including both edges of a yawed sole.
        let mut nearest = f32::INFINITY;
        for v in self.sole {
            let base = point + boot * v;
            let center = sample(base)?;
            for (side, height) in [
                (0., center),
                (-1., sample(base - lateral)?),
                (1., sample(base + lateral)?),
            ] {
                let Some(h) = height else { continue };
                let gap = base.y + lateral.y * side - h - self.margin;
                if gap < nearest {
                    nearest = gap;
                    // On continuous ground keep the pivot on the shoe's
                    // midline. A raised lip may support only one edge.
                    let raised = center
                        .is_none_or(|y| h - y - gradient.dot(lateral) * side > PLANE_TOLERANCE);
                    material = if raised {
                        v + Vec3::X * (side * self.half_width)
                    } else {
                        v
                    };
                }
            }
        }
        Ok(nearest.is_finite().then_some((nearest, material)))
    }

    pub(super) fn gradient(
        self,
        world: Vec3,
        boot: Quat,
        floor: f32,
        sample: &mut impl FnMut(Vec3) -> Result<Option<f32>, MotionError>,
    ) -> Result<Vec3, MotionError> {
        let forward = (boot * Vec3::Z).with_y(0.).normalize_or_zero();
        let side = Vec3::Y.cross(forward);
        let heel = self.sole[0].z;
        let ball = self.sole[1].z;
        let width = self.half_width;
        if ball - heel < 1e-5 || width < 1e-5 {
            return Ok(Vec3::ZERO);
        }
        let [Some(back), Some(front), Some(left), Some(right)] = [
            sample(world + forward * heel)?,
            sample(world + forward * ball)?,
            sample(world - side * width)?,
            sample(world + side * width)?,
        ] else {
            return Ok(Vec3::ZERO);
        };
        let dz = (front - back) / (ball - heel);
        let dx = (right - left) / (2. * width);
        let gradient = forward * dz + side * dx;
        if !dz.is_finite() || !dx.is_finite() || !gradient.is_finite() {
            return Err(MotionError::InvalidInput);
        }
        // A ledge split across the shoe disagrees with the centre height.
        if (back - heel * dz - floor).abs() > PLANE_TOLERANCE
            || ((left + right) * 0.5 - floor).abs() > PLANE_TOLERANCE
        {
            return Ok(Vec3::ZERO);
        }
        Ok(gradient)
    }
}
