// Read the offline output independently and submit it to SGL's public constructors.
#[path = "../../../tests/sgl-3d/fixtures/character/kaze.rs"]
mod kaze;
#[path = "../sgmt.rs"]
mod sgmt;

use sgl_3d::{
    animation::{
        CharacterAnimator, CharacterHooks, MotionDatabase, MotionRoot, MotionSource,
        MotionWarpTarget,
    },
    asset::load_slice,
    glam::Vec3,
};
use std::{fs, path::PathBuf};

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

    let cast = sgmt::action(&fs::read(dir.join("cast.sgmt"))?, hero.bones.len())?;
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
