//! Game-side reader for one SGMT v1 action emitted by compile.py.
use sgl_3d::{
    animation::{MotionFrame, MotionRoot, MotionTake, MotionWarpWindow},
    glam::{Quat, Vec3},
};
use std::{error::Error, io::Read};

fn read<const N: usize>(data: &mut &[u8]) -> std::io::Result<[u8; N]> {
    let mut bytes = [0; N];
    data.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn number(data: &mut &[u8]) -> std::io::Result<f32> {
    Ok(f32::from_le_bytes(read(data)?))
}

fn vector(data: &mut &[u8]) -> std::io::Result<Vec3> {
    Ok(Vec3::new(number(data)?, number(data)?, number(data)?))
}

pub fn action(mut data: &[u8], joints: usize) -> Result<MotionTake, Box<dyn Error>> {
    if &read::<4>(&mut data)? != b"SGMT"
        || u16::from_le_bytes(read(&mut data)?) != 1
        || usize::from(u16::from_le_bytes(read(&mut data)?)) != joints
    {
        return Err("Expected an SGMT v1 action with the bound joint count".into());
    }
    let count = u32::from_le_bytes(read(&mut data)?);
    let window = match u32::from_le_bytes(read(&mut data)?) {
        0 => None,
        1 => Some(MotionWarpWindow {
            start: u32::from_le_bytes(read(&mut data)?) as usize,
            end: u32::from_le_bytes(read(&mut data)?) as usize,
        }),
        _ => return Err("Invalid SGMT warp flag".into()),
    };
    let mut frames = Vec::new();
    let mut rotations = Vec::new();
    for _ in 0..count {
        let root = MotionRoot {
            pos: vector(&mut data)?,
            yaw: number(&mut data)?,
        };
        let hip = vector(&mut data)?;
        let contacts = match read(&mut data)? {
            [0] => None,
            [1] => Some([number(&mut data)?, number(&mut data)?]),
            _ => return Err("Invalid SGMT contact flag".into()),
        };
        frames.push(MotionFrame {
            root,
            hip,
            contacts,
        });
        for _ in 0..joints {
            rotations.push(Quat::from_xyzw(
                number(&mut data)?,
                number(&mut data)?,
                number(&mut data)?,
                number(&mut data)?,
            ));
        }
    }
    if !data.is_empty() {
        return Err("Trailing SGMT data".into());
    }
    let take = MotionTake::new(&frames, &rotations)?;
    Ok(match window {
        Some(w) => take.with_warp_window(w)?,
        None => take,
    })
}
