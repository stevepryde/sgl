// Scene adaptation from sgl-tech Thalassa, MIT, Copyright (c) 2026 Steve Pryde.
// See ../../LICENSE-Thalassa for terms.

use crate::math::Vec3;

pub const DURATION: f32 = 48.0;

#[derive(Clone, Copy)]
pub struct Lens {
    pub eye: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub bank: f32,
    pub fov: f32,
}

impl Lens {
    pub fn direction(self) -> Vec3 {
        Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            -self.yaw.cos() * self.pitch.cos(),
        )
    }
}

// Eye in metres (X, height, distance up fjord), continuous pan, tilt, roll
// and vertical angle of view in degrees. Unwrap the turn beyond the arch.
const KEYS: &[[f32; 8]] = &[
    [0.0, 0.23, 2.19, -0.95, 2.3, -4.2, 0.0, 61.0],
    [2.0, 0.18, 2.19, 0.76, 2.3, -4.2, 0.0, 61.0],
    [5.0, -0.25, 2.09, 3.63, -8.0, -5.0, 0.0, 61.0],
    [7.5, -1.44, 2.27, 7.02, 13.0, -10.0, 0.0, 63.0],
    [10.0, -2.44, 2.65, 10.63, 27.0, -4.0, 0.0, 61.0],
    [12.0, -1.54, 2.56, 13.9, 32.0, -6.0, -2.0, 60.0],
    [14.0, 1.91, 3.81, 19.0, 32.0, -10.0, -3.0, 61.0],
    [16.5, 6.0, 2.63, 24.9, 31.0, 16.0, 1.0, 66.0],
    [19.0, 11.4, 1.46, 34.7, 27.0, 16.0, 4.0, 69.0],
    [21.0, 10.73, 1.81, 40.0, -15.0, 8.0, 5.0, 68.0],
    [22.7, 9.14, 0.45, 42.9, -26.0, 1.0, 2.0, 68.0],
    [24.0, 8.5, 0.045, 44.1, -28.0, 3.0, -2.0, 69.0],
    [24.5, 8.43, 0.038, 44.65, -27.0, 1.5, 0.9, 69.0],
    [25.0, 8.46, -0.064, 45.19, -20.0, -3.0, -1.0, 69.0],
    [26.5, 8.97, -1.94, 47.4, -16.0, -12.0, -2.0, 68.0],
    [28.0, 8.07, -2.64, 51.2, -15.0, -4.0, 1.0, 68.0],
    [30.0, 6.84, -1.38, 56.2, -14.0, 9.0, 2.0, 66.0],
    [31.0, 5.88, 0.02, 59.6, -12.0, 10.0, 1.0, 64.0],
    [33.0, 3.15, 3.7, 67.2, -13.0, 9.0, -3.0, 63.0],
    [36.0, -0.6, 5.7, 81.0, -7.0, 3.0, -4.0, 63.0],
    [38.0, -1.6, 7.4, 99.0, 24.0, 1.0, -6.0, 63.0],
    [40.0, 4.0, 10.4, 122.0, 119.0, -4.0, -7.0, 65.0],
    [42.0, 20.0, 16.0, 144.0, 211.0, 0.0, -1.0, 60.0],
    [45.0, 22.0, 23.5, 161.0, 199.0, -1.0, 0.5, 58.0],
    [48.0, 5.0, 25.8, 169.0, 184.0, -1.5, 0.0, 58.0],
];

pub fn tour(seconds: f32) -> Lens {
    let clamped = seconds.clamp(0.0, DURATION);
    let idx = KEYS
        .partition_point(|key| key[0] <= clamped)
        .clamp(1, KEYS.len() - 1);
    let (k0, k1, k2, k3) = (
        KEYS[idx.saturating_sub(2)],
        KEYS[idx - 1],
        KEYS[idx],
        KEYS[(idx + 1).min(KEYS.len() - 1)],
    );
    let dt = k2[0] - k1[0];
    let u = (clamped - k1[0]) / dt;
    let at = |channel: usize| {
        let m0 = (k2[channel] - k0[channel]) / (k2[0] - k0[0]);
        let m1 = (k3[channel] - k1[channel]) / (k3[0] - k1[0]);
        k1[channel]
            + (k2[channel] - k1[channel]) * u * u * (3.0 - 2.0 * u)
            + dt * u * (1.0 - u) * (m0 * (1.0 - u) - m1 * u)
    };
    Lens {
        eye: Vec3::new(at(1), at(2), -at(3)),
        yaw: at(4).to_radians(),
        pitch: at(5).to_radians(),
        bank: at(6).to_radians(),
        fov: at(7).to_radians(),
    }
}
