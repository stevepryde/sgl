//! Kaze's rig and presentation from sgl-tech ab71397 (MIT, Steve Pryde).
//! Nothing here selects movement or smooths transitions.
use sgl_3d::{
    animation::*,
    deformation::Rig,
    glam::{Mat4, Quat, Vec3},
    spring_bones::{Collider, ColliderGroup, ColliderShape, Sheet, SpringBones},
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub const DT: f32 = 1. / 60.;
pub const JOINTS: [&str; 22] = [
    "J_Bip_C_Hips",
    "J_Bip_C_Spine",
    "J_Bip_C_Chest",
    "J_Bip_C_UpperChest",
    "J_Bip_C_Neck",
    "J_Bip_C_Head",
    "J_Bip_L_Shoulder",
    "J_Bip_L_UpperArm",
    "J_Bip_L_LowerArm",
    "J_Bip_L_Hand",
    "J_Bip_R_Shoulder",
    "J_Bip_R_UpperArm",
    "J_Bip_R_LowerArm",
    "J_Bip_R_Hand",
    "J_Bip_L_UpperLeg",
    "J_Bip_L_LowerLeg",
    "J_Bip_L_Foot",
    "J_Bip_L_ToeBase",
    "J_Bip_R_UpperLeg",
    "J_Bip_R_LowerLeg",
    "J_Bip_R_Foot",
    "J_Bip_R_ToeBase",
];

pub fn recording() -> Vec<MotionRoot> {
    include_bytes!("path.bin")
        .chunks_exact(12)
        .map(|p| {
            let f = |i: usize| f32::from_le_bytes(p[i..i + 4].try_into().unwrap());
            MotionRoot {
                pos: Vec3::new(f(0), 0., f(4)),
                yaw: f(8),
            }
        })
        .collect()
}

pub fn trajectory(path: &[MotionRoot], i: usize) -> MotionTrajectory {
    MotionTrajectory {
        next: path[i],
        future: [12, 24, 36].map(|h| path[(i.saturating_sub(1) + h).min(path.len() - 1)]),
    }
}

pub fn ease(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

pub struct Kaze {
    pub bones: [usize; JOINTS.len()],
    pub limbs: [TwoBoneIk; 2],
    pub ik: IkWorkspace,
    gaze: [LookAtBone; 4],
    pub gaze_weight: f32,
    blink: usize,
    fun: usize,
    surprised: usize,
    coat: [usize; 10],
    pub springs: SpringBones,
    pub ticks: u64,
}

impl Kaze {
    pub fn new(rig: &mut Rig) -> Result<Self> {
        for name in ["Root", "Armature"] {
            let i = node(rig, name)?;
            if rig.nodes[i].rest.scale.abs_diff_eq(Vec3::ONE, 1e-6) {
                rig.nodes[i].rest.scale = Vec3::ONE;
            }
        }
        let staff = node(rig, "staff_root")?;
        rig.nodes[staff].rest.scale = Vec3::splat(0.0001);
        let rest = Pose::rest(rig);
        let mut bones = [0; JOINTS.len()];
        for (b, name) in bones.iter_mut().zip(JOINTS) {
            *b = node(rig, name)?;
        }
        let mut ik = IkWorkspace::default();
        let gaze = gaze(rig, &rest, &mut ik)?;
        let mut coat = [0; 10];
        for (i, b) in coat.iter_mut().enumerate() {
            *b = node(rig, &format!("coat_{i:02}_01"))?;
        }
        let springs = springs(rig)?;
        let limbs = [14, 18].map(|i| TwoBoneIk::new(bones[i], bones[i + 1], bones[i + 2]));

        Ok(Self {
            bones,
            limbs,
            gaze,
            gaze_weight: 0.77,
            blink: face_morph(rig, "Fcl_EYE_Close")?,
            fun: face_morph(rig, "Fcl_ALL_Fun")?,
            surprised: face_morph(rig, "Fcl_EYE_Surprised")?,
            coat,
            springs,
            ticks: 0,
            ik,
        })
    }
    pub fn feet(&self) -> [MotionFoot; 2] {
        self.limbs.map(|leg| MotionFoot {
            leg,
            knee_axis: Vec3::X,
            ankle_from_shoe: Quat::IDENTITY,
            sole: [
                Vec3::new(0., -0.1165, -0.044),
                Vec3::new(0., -0.1333, 0.125),
                Vec3::new(0., -0.1246, 0.154),
            ],
            half_width: 0.043,
            margin: 0.003,
        })
    }
}

impl CharacterHooks for Kaze {
    fn layers(&mut self, rig: &Rig, pose: &mut Pose, _step: &MotionStep) {
        // Kaze's skirt extends beyond the donor's hips. Apply a common
        // shoulder rest offset in the torso frame for glove clearance.
        for (arm, angle) in [(7, 0.20), (11, -0.20)] {
            let parent = pose
                .node_global(rig, self.bones[arm - 1], &mut self.ik)
                .unwrap()
                .to_scale_rotation_translation()
                .1;
            let q = &mut pose.nodes[self.bones[arm]].rotation;
            *q = parent.inverse() * Quat::from_rotation_z(angle) * parent * *q;
        }
    }
    fn secondary(&mut self, rig: &Rig, pose: &mut Pose, prior: MotionRoot, step: &MotionStep) {
        let m = step.root;
        let t = self.ticks as f32 * DT;
        self.ticks += 1;
        pose.solve_look_at(
            rig,
            &self.gaze,
            Vec3::new(0., 1.34, 3.),
            self.gaze_weight,
            &mut self.ik,
        );
        let weights = &mut pose.morph_weights;
        weights[self.blink] = ease(
            0.095,
            0.015,
            ((t + 0.18 * (1.38 * t).sin()).rem_euclid(3.81) - 2.78).abs(),
        );
        weights[self.fun] = 0.09;
        weights[self.surprised] = 0.14 * (1. - weights[self.blink]);
        let body = Mat4::from_rotation_translation(m.rotation(), m.pos);
        // Drive coat roots from thigh flexion, leaving the free edges to the sheets.
        for side in 0..2 {
            let thigh = self.limbs[side].root;
            let v = pose.nodes[thigh].rotation * pose.nodes[self.limbs[side].mid].translation;
            let flex = v.z.atan2(-v.y).clamp(-1.4, 1.8);
            let weights = if flex > 0. {
                [1., 0.8, 0.25, 0., 0.]
            } else {
                [0., 0., 0.22, 0.66, 0.85]
            };
            for (i, w) in weights.into_iter().enumerate() {
                let bone = self.coat[if side == 0 { i } else { 9 - i }];
                pose.nodes[bone].rotation =
                    Quat::from_rotation_x(-flex * w) * rig.nodes[bone].rest.rotation;
            }
        }
        let hero_vel = ((m.pos - prior.pos) / DT).clamp_length_max(5.);
        let spin = ((m.yaw - prior.yaw) / DT).clamp(-6., 6.);

        let dt = DT;
        let breeze = Vec3::new(
            0.085 * (1.5 * t).sin(),
            0.035 * (3.7 * t).cos(),
            0.065 * (1.1 * t).cos(),
        );
        let back = body.transform_vector3(Vec3::NEG_Z);
        let side = body.transform_vector3(Vec3::X);
        self.springs.step_with_bones(rig, pose, body, dt, |sample| {
            let f = sample.fraction;
            let offset = sample.tail_world - m.pos;
            let radius = Vec3::new(offset.x, 0., offset.z);
            let tangent = Vec3::Y.cross(radius);
            let phase = sample.chain as f32 * 2.4 + offset.y * 0.7;
            let wave = 8.2 * t - f * 8.5 + phase;
            let flutter = side * wave.sin() + Vec3::Y * (wave + 0.25 * sample.bone as f32).cos();
            // The centred spring chains inherit the moving body frame.
            // Account for both translation and yaw in their relative wind.
            let air = breeze
                - hero_vel * 0.26
                - tangent * spin * 0.43
                - sample.velocity_world.clamp_length_max(3.) * 0.08;
            match rig.springs.springs[sample.chain].name.as_deref() {
                Some("Hair") => air * 0.23 + flutter * (0.036 + 0.045 * f),
                Some("lantern") => {
                    breeze * 0.42 - sample.velocity_world.clamp_length_max(3.) * 0.04
                }
                Some("scarf_l" | "scarf_r") => {
                    back * 0.19 + air * (0.73 + 0.37 * f) + flutter * (0.08 + 0.15 * f)
                }
                _ => (air * 0.54 + flutter * 0.09) * (0.3 + 0.7 * f),
            }
        });
    }
}

pub fn node(rig: &Rig, name: &str) -> Result<usize> {
    rig.node_index(name)
        .ok_or_else(|| format!("Expected one hero node named {name}").into())
}

pub fn face_morph(rig: &Rig, name: &str) -> Result<usize> {
    rig.morph_index(node(rig, "Face")?, name)
        .ok_or_else(|| format!("Expected one Face target named {name}").into())
}

fn springs(rig: &mut Rig) -> Result<SpringBones> {
    // Armature is at sole level. Root sits slightly above the floor.
    let root = node(rig, "Armature")?;
    let system = &mut rig.springs;
    let floor = system.collider_groups.len();
    system.collider_groups.push(ColliderGroup {
        name: None,
        colliders: vec![system.colliders.len()],
    });
    system.colliders.push(Collider {
        node: root,
        shape: ColliderShape::Plane {
            offset: Vec3::Y * 0.03,
            normal: Vec3::Y,
        },
    });
    for spring in &mut system.springs {
        let name = spring.name.as_deref();
        if name != Some("Hair") {
            spring.collider_groups.push(floor);
        }
        spring.max_angle = Some(match name {
            Some("Hair") => 0.68,
            Some("scarf_l" | "scarf_r") => 1.40,
            Some("lantern") => 0.85,
            Some(name) if name.starts_with("coat_") => 0.82,
            name => return Err(format!("Unknown hero spring {name:?}").into()),
        });
    }
    // Keep both the centre-back and centre-front vents free.
    let panel = |first| -> Result<Sheet> {
        let mut chains = Vec::new();
        for i in first..first + 5 {
            let name = format!("coat_{i:02}");
            chains.push(
                system
                    .springs
                    .iter()
                    .position(|s| s.name.as_deref() == Some(&name))
                    .ok_or_else(|| format!("Missing coat spring {name}"))?,
            );
        }
        Ok(Sheet {
            chains,
            closed: false,
            stiffness: 0.72,
            shear: true,
        })
    };
    let sheets = [panel(0)?, panel(5)?];
    Ok(SpringBones::from_rig(rig, &sheets)?)
}

fn gaze(rig: &Rig, rest: &Pose, ik: &mut IkWorkspace) -> Result<[LookAtBone; 4]> {
    // Eye joints are splayed in the bind pose. Calibrate both visual
    // axes against the character's forward direction before aiming.
    let mut aim = |name, weight, max_yaw, max_pitch| -> Result<LookAtBone> {
        let node = node(rig, name)?;
        let local = rest
            .node_global(rig, node, ik)
            .ok_or("Invalid gaze joint")?
            .inverse();
        Ok(LookAtBone {
            node,
            weight,
            max_yaw,
            max_pitch,
            forward_local: local.transform_vector3(Vec3::Z),
            up_local: local.transform_vector3(Vec3::Y),
        })
    };
    let gaze = [
        aim("J_Bip_C_Neck", 0.28, 0.58, 0.36)?,
        aim("J_Bip_C_Head", 0.52, 0.58, 0.34)?,
        aim("J_Adj_L_FaceEye", 0.72, 0.23, 0.16)?,
        aim("J_Adj_R_FaceEye", 0.72, 0.23, 0.16)?,
    ];
    Ok(gaze)
}
