// Read the offline output independently and submit it to SGL's public constructors.
#[path = "../../../tests/sgl-3d/fixtures/character/kaze.rs"]
mod kaze;

use sgl_3d::{
    animation::{
        CharacterAnimator, CharacterHooks, MotionDatabase, MotionFrame, MotionRoot, MotionSource,
        MotionTake, MotionWarpTarget, MotionWarpWindow,
    },
    asset::load_slice,
    glam::{Quat, Vec3},
};
use std::{fs, path::PathBuf};

fn read<const N: usize>(data: &mut &[u8]) -> [u8; N] {
    let (head, tail) = data.split_first_chunk().unwrap();
    *data = tail;
    *head
}

fn action(mut data: &[u8]) -> MotionTake {
    assert_eq!(&read::<4>(&mut data), b"SGMT");
    assert_eq!(u16::from_le_bytes(read(&mut data)), 1);
    assert_eq!(u16::from_le_bytes(read(&mut data)), 22);
    let count = u32::from_le_bytes(read(&mut data));
    let window = match u32::from_le_bytes(read(&mut data)) {
        0 => None,
        1 => Some(MotionWarpWindow {
            start: u32::from_le_bytes(read(&mut data)) as usize,
            end: u32::from_le_bytes(read(&mut data)) as usize,
        }),
        _ => panic!("invalid flags"),
    };
    let mut frames = Vec::new();
    let mut rotations = Vec::new();
    for _ in 0..count {
        let mut float = || f32::from_le_bytes(read(&mut data));
        let pos = Vec3::from_array(std::array::from_fn(|_| float()));
        let yaw = float();
        let hip = Vec3::from_array(std::array::from_fn(|_| float()));
        let contacts = match read::<1>(&mut data) {
            [0] => None,
            [1] => Some(std::array::from_fn(|_| f32::from_le_bytes(read(&mut data)))),
            _ => panic!("invalid contact flag"),
        };
        frames.push(MotionFrame {
            root: MotionRoot { pos, yaw },
            hip,
            contacts,
        });
        for _ in 0..22 {
            rotations.push(Quat::from_array(std::array::from_fn(|_| {
                f32::from_le_bytes(read(&mut data))
            })));
        }
    }
    assert!(data.is_empty());
    let take = MotionTake::new(&frames, &rotations).unwrap();
    match window {
        Some(w) => take.with_warp_window(w).unwrap(),
        None => take,
    }
}

struct Destination(MotionRoot);
impl CharacterHooks for Destination {
    fn warp_target(&mut self, _: MotionRoot, _: usize) -> Option<MotionWarpTarget> {
        Some(MotionWarpTarget { root: self.0 })
    }
}

fn main() -> kaze::Result<()> {
    let dir = PathBuf::from(std::env::args_os().nth(1).unwrap());
    let mut rig = load_slice(&fs::read(std::env::args_os().nth(2).unwrap())?)?.rig;
    let mut hero = kaze::Kaze::new(&mut rig)?;
    let db = MotionDatabase::from_bytes(&fs::read(dir.join("locomotion.sgmm"))?, hero.bones.len())?;
    let mut animator = CharacterAnimator::new(&db, &rig, &hero.bones, hero.feet())?;
    let path = kaze::recording();
    let mut step = animator.tick(&rig, path[0], kaze::trajectory(&path, 0), &mut hero)?;
    assert!(matches!(step.source, MotionSource::Locomotion(_)));

    let cast = action(&fs::read(dir.join("cast.sgmt"))?);
    animator.play(&cast)?;
    let mut destination = Destination(step.root);
    destination.0.pos.x += 0.5;
    // On a cut, frame zero aligns with the outgoing locomotion sample.
    for i in 1..=20 {
        step = animator.tick(
            &rig,
            step.root,
            kaze::trajectory(&path, i),
            &mut destination,
        )?;
        assert!(matches!(step.source, MotionSource::Action { frame, .. } if frame == i));
        assert_eq!(step.contacts.is_none(), (5..15).contains(&i));
    }
    assert!(step.root.pos.abs_diff_eq(destination.0.pos, 1e-5));
    Ok(())
}
