// Scene adaptation from sgl-tech Thalassa, MIT, Copyright (c) 2026 Steve Pryde.
// See ../../LICENSE-Thalassa for terms.

use crate::{
    assets::Model,
    math::{Quat, Vec2, Vec3, transform},
};
use sgl_velox::{Instance, Mesh, PointLight};
use std::{
    collections::HashMap,
    f32::consts::{PI, SQRT_2, TAU},
};

pub struct Ground(HashMap<(i32, i32), Vec<[Vec3; 3]>>);

impl Ground {
    #[allow(clippy::cast_possible_truncation)]
    pub fn new(asset: &[Mesh]) -> Self {
        let mut map: HashMap<(i32, i32), Vec<[Vec3; 3]>> = HashMap::new();
        for mesh in asset {
            for tri in mesh.indices.as_chunks::<3>().0 {
                let [v0, v1, v2] = [0, 1, 2].map(|idx| {
                    let [x, height, z] = mesh.vertices[tri[idx] as usize].position;
                    Vec3::new(x, -z, height)
                });
                if (v1 - v0).cross(v2 - v0).z <= 0.000_001 {
                    continue;
                }
                let lo = v0.min(v1).min(v2);
                let hi = v0.max(v1).max(v2);
                for cell_x in lo.x.floor() as i32..=hi.x.floor() as i32 {
                    for cell_y in lo.y.floor() as i32..=hi.y.floor() as i32 {
                        map.entry((cell_x, cell_y)).or_default().push([v0, v1, v2]);
                    }
                }
            }
        }
        Self(map)
    }

    fn footprint(&self, x: f32, y: f32, radius: f32) -> f32 {
        [(radius, 0.0), (-radius, 0.0), (0.0, radius), (0.0, -radius)]
            .into_iter()
            .map(|(dx, dy)| self.height(x + dx, y + dy, 100.0))
            .fold(f32::INFINITY, f32::min)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn height(&self, x: f32, y: f32, ceiling: f32) -> f32 {
        let mut best = -7.0f32;
        if let Some(bucket) = self.0.get(&(x.floor() as i32, y.floor() as i32)) {
            for &[v0, v1, v2] in bucket {
                let (edge0, edge1, rel) = (
                    (v1 - v0).truncate(),
                    (v2 - v0).truncate(),
                    Vec2::new(x, y) - v0.truncate(),
                );
                let det = edge0.perp_dot(edge1);
                let (bary_u, bary_v) = (rel.perp_dot(edge1) / det, edge0.perp_dot(rel) / det);
                if bary_u >= -0.00001 && bary_v >= -0.00001 && bary_u + bary_v <= 1.00001 {
                    let elev = v0.z + (v1.z - v0.z) * bary_u + (v2.z - v0.z) * bary_v;
                    if elev <= ceiling {
                        best = best.max(elev);
                    }
                }
            }
        }
        best
    }
}

#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]
pub fn assemble(
    assets: &[Model],
    ground: &Ground,
) -> (HashMap<&'static str, Vec<Instance>>, Vec<PointLight>) {
    let mut lights = Vec::new();
    let mut poses: HashMap<&'static str, Vec<Instance>> = HashMap::new();
    for name in ["sanctum", "falls"] {
        poses.insert(
            name,
            vec![transform(
                Vec3::splat(1.0),
                Quat::from_rotation_y(0.0),
                Vec3::default(),
                [1.0; 4],
            )],
        );
    }
    let mut base_verts: HashMap<&'static str, Vec<Vec3>> = HashMap::new();
    for model in assets {
        let name = model.name;
        let cutoff = match name {
            "pagoda" => Some(-0.35),
            "palm" | "feather" => Some(-0.10),
            "sedge" => Some(-0.02),
            _ => None,
        };
        if let Some(limit) = cutoff {
            base_verts.insert(
                name,
                model
                    .meshes
                    .iter()
                    .flat_map(|mesh| &mesh.vertices)
                    .map(|vertex| Vec3::from(vertex.position))
                    .filter(|pos| pos.y < limit)
                    .collect(),
            );
        }
    }
    let mut variation_seed = 9137u32;
    let mut variation = || {
        variation_seed = variation_seed
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        (variation_seed >> 8) as f32 / 16_777_216.0
    };
    let mut plant_at = |name: &'static str, x: f32, y: f32, h: f32, s: f32, angle: f32| {
        // Reserve individual leaflets for palms near the route.
        let name = if name == "palm" && x.abs() < 30.0 && y < 125.0 {
            "feather"
        } else {
            name
        };
        let submerged = matches!(name, "fan" | "anemone" | "kelp");
        if (!submerged && h < 0.0) || (submerged && h > -0.48) {
            return;
        }
        if x > 0.0 && x < 7.0 && y > 6.0 && y < 16.0 && matches!(name, "crozier" | "chalice") {
            return;
        }
        let pos = Vec3::new(x, h - (if name == "drape" { 0.0 } else { 0.035 }) * s, -y);
        let mut scale = Vec3::splat(s);
        let mut rotation = Quat::from_rotation_y(angle);
        if submerged || name == "crozier" {
            let tilt = if name == "crozier" { 0.32 } else { 0.24 };
            let yaw = if submerged { 4.8 } else { 1.3 };
            rotation *= Quat::from_rotation_y(yaw * (variation() - 0.5))
                * Quat::from_rotation_x(tilt * (2.0 * variation() - 1.0))
                * Quat::from_rotation_z(tilt * (2.0 * variation() - 1.0));
            scale.x *= 0.72 + 0.54 * variation();
            scale.z *= 0.81 + 0.36 * variation();
            scale.y *= 0.79 + 0.38 * variation();
            // Turn the tallest fiddlehead out towards the opening in the trail.
            if name == "crozier" && x < 0.0 && y < 1.6 {
                rotation = Quat::from_rotation_y(3.91) * Quat::from_rotation_x(-0.13);
                scale.y = s * 1.09;
            }
            if submerged {
                let max_height = match name {
                    "kelp" => 2.24,
                    "fan" => 1.54,
                    _ => 0.53,
                };
                scale = scale.min(Vec3::splat(-h / max_height));
            }
        }
        let mut color = [1.0; 4];
        if submerged {
            let pick = variation();
            let (low_rgb, high_rgb) = match name {
                "fan" if pick < 0.32 => (Vec3::new(0.94, 0.054, 0.31), Vec3::new(0.65, 0.06, 0.58)),
                "fan" => (Vec3::new(0.36, 0.055, 0.98), Vec3::new(0.014, 0.92, 1.0)),
                "anemone" => (Vec3::new(1.0, 0.065, 0.19), Vec3::new(1.0, 0.54, 0.027)),
                _ => (Vec3::new(0.37, 1.05, 2.1), Vec3::new(1.29, 0.74, 0.41)),
            };
            let tint = low_rgb.lerp(high_rgb, variation()) * (0.8 + 0.38 * variation());
            color = tint.v(1.0);
        }
        poses
            .entry(name)
            .or_default()
            .push(transform(scale, rotation, pos, color));
        if matches!(name, "honey" | "ice") && s > 0.82 {
            let rgb = if name == "ice" {
                Vec3::new(0.014, 0.74, 1.0)
            } else {
                Vec3::new(1.0, 0.32, 0.026)
            };
            lights.push(PointLight {
                position: (pos + Vec3::Y * (0.217 * s)).to_array(),
                range: 1.18 * s,
                color: rgb.to_array(),
                intensity: 0.43 * s * s,
                radius: 0.115 * s,
                specular: 0.36,
            });
        }
    };
    for (name, x, y, s, angle) in [
        ("wistaria", -3.82, 4.91, 1.09, 0.0),
        ("orchid", 4.04, 4.79, 1.06, 0.0),
        ("orchid", -4.86, 12.9, 0.91, 0.3),
        ("pagoda", -5.38, 16.03, 0.71, -0.3),
        ("feather", -3.98, 7.52, 1.04, 0.1),
        ("feather", -4.7, 10.36, 0.74, 0.45),
        ("feather", -2.4, 4.43, 0.54, 2.28),
        ("crozier", -2.41, 3.04, 0.89, 0.0),
        ("chalice", -1.68, 2.97, 0.86, 0.0),
        ("rosette", 2.07, 2.59, 1.0, 0.0),
        ("honey", -1.27, 3.03, 0.91, 0.0),
        ("ice", 1.26, 3.44, 0.94, 0.0),
        ("honey", 1.59, 2.92, 0.87, 0.0),
        ("crozier", 2.62, 4.08, 0.84, 1.0),
        ("rosette", -3.86, 9.32, 1.14, 0.0),
        ("chalice", -0.56, 9.68, 1.03, 1.0),
        ("ice", -0.93, 9.63, 1.1, 0.0),
        ("honey", -3.74, 10.13, 1.02, 1.0),
        ("chalice", -3.52, 8.97, 1.11, 0.0),
    ] {
        plant_at(name, x, y, ground.height(x, y, 100.0), s, angle);
    }
    // Keep the hand-placed trail canopy above independent of cliff seating.
    let mut plant = |name: &'static str, x: f32, y: f32, mut s: f32, angle: f32| -> bool {
        let h = ground.height(x, y, 100.0);
        if matches!(name, "pagoda" | "palm" | "orchid" | "wistaria") {
            let effective = if name == "palm" && x.abs() < 30.0 && y < 125.0 {
                "feather"
            } else {
                name
            };
            let tips = base_verts.get(effective).map_or(&[][..], Vec::as_slice);
            // Broad buttresses and palm trunk rims reach beyond center. Try a
            // smaller tree on a narrow shelf before giving the site up entirely.
            for _ in 0..2 {
                let mut low = ground.footprint(x, y, 0.75 * s).min(h);
                if !tips.is_empty() && h - low <= 0.95 {
                    let rotation = Quat::from_rotation_y(angle);
                    for &tip in tips {
                        let offset = rotation * tip * s;
                        low = low.min(ground.height(x + offset.x, y - offset.z, 100.0) - offset.y);
                        if h - low > 0.95 {
                            break;
                        }
                    }
                }
                if h - low <= 0.95 {
                    plant_at(name, x, y, low - 0.12 * s, s, angle);
                    return true;
                }
                s *= 0.66;
            }
            return false;
        }
        plant_at(name, x, y, h, s, angle);
        true
    };
    let mut scatter_seed = 7583u32;
    let mut rand = || {
        scatter_seed = scatter_seed
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        (scatter_seed >> 8) as f32 / 16_777_216.0
    };
    for i in 0..285usize {
        let y = rand() * 18.0 - 2.0;
        let center = -2.45 * (-((y - 10.7) / 4.6).powi(2)).exp();
        let x = center + (1.57 + rand() * 4.82) * if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        let name = [
            "rosette", "crozier", "crozier", "honey", "ice", "chalice", "rosette",
        ][i % 7];
        plant(name, x, y, 0.26 + rand() * 0.56, rand() * TAU);
    }
    for i in 0..210usize {
        let (x, y) = if i < 32 {
            (rand() * 38.0 - 19.0, 78.0 + rand() * 7.0)
        } else if i < 62 {
            (-6.8 - rand() * 7.0, rand() * 17.0)
        } else {
            (
                (17.0 + rand() * 14.0) * if i.is_multiple_of(2) { 1.0 } else { -1.0 },
                rand() * 96.0,
            )
        };
        plant(
            if i.is_multiple_of(3) {
                "palm"
            } else {
                "pagoda"
            },
            x,
            y,
            0.31 + rand() * 0.64,
            rand() * TAU,
        );
    }
    // Thickets follow the crown and shoulders of the sea stacks.
    for (cx, cy, radius) in [
        (-22.0, 118.0, 5.0),
        (27.0, 113.0, 6.0),
        (35.0, 121.0, 4.0),
        (-35.0, 98.0, 12.0),
        (-30.0, 85.0, 12.0),
        (-53.0, 131.0, 4.0),
        (-58.0, 144.0, 5.0),
        (32.0, 81.0, 12.0),
        (32.0, 95.0, 8.0),
        (-33.0, 71.0, 11.0),
        (36.0, 54.0, 13.0),
        (37.0, 30.0, 10.0),
        (-30.0, 52.0, 10.0),
        (-24.0, 24.0, 10.0),
        (0.0, 82.0, 11.0),
        (-13.0, 81.0, 7.0),
        (13.0, 82.0, 7.0),
    ] {
        for j in 0..42u32 {
            let angle = rand() * TAU;
            let reach = radius * rand().sqrt();
            let (x, y) = (cx + reach * angle.cos(), cy + reach * angle.sin());
            let h = ground.height(x, y, 100.0);
            if h < 2.0 || h - ground.height(x + 0.25, y + 0.25, 100.0) > 2.4 {
                continue;
            }
            let name = match j % 7 {
                0 | 1 => "pagoda",
                2 => "palm",
                _ => "sedge",
            };
            let size = if name == "sedge" {
                1.6 + 2.5 * rand()
            } else {
                0.28 + 0.67 * rand()
            };
            plant(name, x, y, size, angle);
        }
    }
    for i in 0..135usize {
        let y = 44.0 + rand() * 18.0;
        let name = ["anemone", "fan", "kelp", "anemone", "fan"][i % 5];
        let clearance = if name == "anemone" { 0.98 } else { 1.25 };
        let offset = clearance + rand() * (2.12 - clearance);
        let x = 10.0 - 0.27 * (y - 44.0) + offset * if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        plant(name, x, y, 0.46 + rand() * 0.54, rand() * 1.4 - 0.7);
    }
    for i in 0..242usize {
        let y = 37.0 + rand() * 31.0;
        let x = 10.0 - 0.27 * (y - 44.0)
            + (1.91 + rand() * 4.32) * if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        let h = ground.height(x, y, 100.0);
        let name = ["fan", "kelp", "anemone", "kelp", "fan"][i % 5];
        plant(
            name,
            x,
            y,
            (0.57 + rand() * 0.69).min(-h * if name == "kelp" { 0.47 } else { 0.81 }),
            rand() * 2.0 - 1.0,
        );
    }
    // Seek exposed ledges by sampling the terrain across the lip.
    for i in 0..2350u32 {
        let side = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        let (x, y) = if i < 630 {
            (rand() * 45.0 - 22.5, 76.0 + rand() * 20.0)
        } else {
            ((14.0 + rand() * 18.0) * side, rand() * 95.0)
        };
        let h = ground.height(x, y, 100.0);
        if h < 0.45 {
            continue;
        }
        let (dx, dy) = if y > 76.0 {
            (0.0, if y > 82.0 { 0.55 } else { -0.55 })
        } else {
            (-side * 0.56, 0.0)
        };
        let drop = h - ground.height(x + dx, y + dy, 100.0);
        if drop > 1.4 {
            plant(
                "drape",
                x,
                y,
                (0.56 + rand() * 1.14).min(drop * 0.43),
                dx.atan2(dy),
            );
            if i.is_multiple_of(2) {
                plant("sedge", x, y, 1.15 + rand() * 1.8, rand() * TAU);
            }
        }
    }
    for i in 0..445u32 {
        let y = rand() * 17.0 - 1.0;
        let center = -2.45 * (-((y - 10.7) / 4.6).powi(2)).exp();
        let x = center + (1.48 + rand() * 4.39) * if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        plant("sedge", x, y, 0.27 + rand() * 0.74, rand() * TAU);
    }
    // The eroded stacks lean away from their bases. Find each summit
    // on the mesh, then scatter a tight crown and a looser skirt.
    let mut summit_trees: Vec<(f32, f32)> = Vec::new();
    for (cx, cy, radius) in [
        (-11.0, 156.0, 4.0),
        (-34.0, 171.0, 10.0),
        (37.0, 182.0, 14.0),
        (11.0, 211.0, 8.0),
        (15.0, 204.0, 5.0),
        (-43.0, 107.0, 7.0),
        (-51.0, 224.0, 14.0),
        (77.0, 173.0, 8.0),
        (-105.0, 108.0, 16.0),
        (-22.0, 118.0, 5.0),
        (27.0, 113.0, 6.0),
        (35.0, 121.0, 4.0),
        (-53.0, 131.0, 4.0),
        (-58.0, 144.0, 5.0),
        (34.0, 69.0, 12.0),
        (32.0, 81.0, 12.0),
        (36.0, 54.0, 13.0),
        (-30.0, 85.0, 12.0),
        (-72.0, 47.0, 26.0),
    ] {
        let mut peak = (cx, cy, ground.height(cx, cy, 100.0));
        for _ in 0..64 {
            let x = cx + (rand() - 0.5) * radius;
            let y = cy + (rand() - 0.5) * radius;
            let h = ground.height(x, y, 100.0);
            if h > peak.2 {
                peak = (x, y, h);
            }
        }
        let attempts = if radius >= 14.0 { 72u32 } else { 38u32 };
        let mut summit_tuft = false;
        for i in 0..attempts {
            let angle = rand() * TAU;
            let reach = radius * rand().powi(2);
            let (x, y) = (peak.0 + reach * angle.cos(), peak.1 + reach * angle.sin());
            let h = ground.height(x, y, 100.0);
            if h < 2.0 {
                continue;
            }
            if (95.0..=185.0).contains(&y) {
                let seaward = y > peak.1;
                let drop = h - ground.height(x, y + if seaward { 0.62 } else { -0.62 }, 100.0);
                if drop > 1.4 {
                    plant(
                        "drape",
                        x,
                        y,
                        (0.43 * drop).min(1.6),
                        if seaward { PI } else { 0.0 },
                    );
                }
            }
            if i.is_multiple_of(3) {
                let size = 1.32 + 2.15 * rand();
                if reach < 0.65 {
                    if summit_tuft {
                        continue;
                    }
                    summit_tuft = true;
                }
                plant("sedge", x, y, size, angle);
            } else {
                let name = if i % 3 == 1 { "pagoda" } else { "palm" };
                let size = 0.36 + 0.53 * rand();
                if summit_trees
                    .iter()
                    .any(|&(tx, ty)| (tx - x).hypot(ty - y) < 0.85)
                {
                    continue;
                }
                if plant(name, x, y, size, angle) {
                    summit_trees.push((x, y));
                }
            }
        }
    }

    // Small reef colonies on both walls, outboard of the camera's
    // leftward entry and the open sand lane through the dive.
    for i in 0..44u32 {
        let y = 39.0 + 25.0 * rand();
        let side = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        let x = 10.0 - 0.27 * (y - 44.0) + side * (2.45 + 1.74 * rand());
        plant(
            if i % 4 < 2 { "fan" } else { "kelp" },
            x,
            y,
            0.64 + rand() * 0.47,
            rand() * 2.0,
        );
        for _ in 0..2 {
            plant(
                "anemone",
                x - side * rand() * 0.53,
                y + rand() * 0.71 - 0.36,
                0.73 + rand() * 0.62,
                rand() * 6.0,
            );
        }
    }
    // Short tufts on the dry, slanted boulder caps, with a single fern
    // silhouetted against the lagoon. Seat sedges by their blade bases so
    // no peripheral grass blades float over the bevelled rock edges.
    let sedge_bases = base_verts.get("sedge").map_or(&[][..], Vec::as_slice);
    for (x, y, angle) in [(4.0, 11.0, 1.4), (6.0, 16.0, 3.8), (3.2, 21.0, 0.6)] {
        for (name, dx, dy, s) in [
            ("sedge", -0.26, 0.08, 1.13),
            ("sedge", 0.23, 0.11, 0.79),
            ("honey", 0.06, -0.24, 0.51),
            (if y > 20.0 { "crozier" } else { "sedge" }, 0.0, 0.0, 0.56),
        ] {
            let (px, py) = (x + dx, y + dy);
            let h = ground.height(px, py, 100.0);
            if h <= 0.25 {
                continue;
            }
            if name == "sedge" {
                let rotation = Quat::from_rotation_y(angle);
                let mut low = h;
                for &base in sedge_bases {
                    let offset = rotation * base * s;
                    low = low.min(ground.height(px + offset.x, py - offset.z, 100.0) - offset.y);
                }
                if low > 0.05 && h - low <= 0.35 {
                    plant_at(name, px, py, low - 0.02 * s, s, angle);
                }
            } else {
                plant_at(name, px, py, h, s, angle);
            }
        }
    }
    // A narrow shaft through the palm. Individual pinnae break up the
    // patch of sunlight on the path below the crown.
    for (x, h, y, power, radius, range, specular, color) in [
        (-1.6, 4.7, 2.0, 84.0, 1.05, 7.2, 1.0, [1.0, 0.81, 0.61]),
        (2.4, 3.55, 3.7, 34.0, 0.91, 5.7, 1.0, [0.69, 0.86, 1.0]),
        (-0.9, 4.18, 7.8, 93.0, 0.93, 7.0, 1.0, [1.0, 0.83, 0.59]),
        (-3.5, 5.6, 13.0, 52.0, 1.6, 7.0, 1.0, [1.0, 0.89, 0.68]),
        (-4.0, 7.9, 61.0, 510.0, 3.4, 25.0, 1.0, [0.78, 0.88, 1.0]),
        // Diffuse bounce from the lagoon and the two inner plunge pools.
        (0.0, 2.5, 81.5, 282.0, 4.8, 20.0, 0.0, [0.39, 0.84, 0.78]),
        (12.6, 3.6, 42.0, 165.0, 3.8, 15.0, 0.0, [0.96, 0.91, 0.66]),
        (-12.5, 3.8, 61.0, 174.0, 3.8, 15.0, 0.0, [0.49, 0.96, 0.76]),
        (9.3, -0.71, 47.7, 49.0, 1.2, 7.0, 0.0, [0.85, 1.0, 0.83]),
        (7.4, -0.92, 54.4, 58.0, 1.2, 7.0, 0.0, [0.96, 1.0, 0.81]),
        (5.7, -0.83, 59.5, 35.0, 1.3, 6.0, 0.0, [0.73, 1.0, 0.88]),
    ] {
        lights.push(PointLight {
            position: [x, h, -y],
            range,
            color,
            intensity: power,
            radius,
            specular,
        });
    }
    (poses, lights)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn coast(ground: &Ground) -> Vec<u8> {
    const COAST_N: usize = 1024;
    const COAST_ORIGIN: Vec2 = Vec2::new(-176.0, -256.0);
    const COAST_STEP: f32 = 320.0 / COAST_N as f32;
    const STRIDE: usize = COAST_N + 2;

    let mut metres = vec![16.0_f32; STRIDE * STRIDE];
    for row in 0..COAST_N {
        let z = COAST_ORIGIN.y + (row as f32 + 0.5) * COAST_STEP;
        for col in 0..COAST_N {
            let x = COAST_ORIGIN.x + (col as f32 + 0.5) * COAST_STEP;
            if ground.height(x, -z, 2.8) >= -0.25 {
                metres[(row + 1) * STRIDE + col + 1] = 0.0;
            }
        }
    }
    let diagonal = COAST_STEP * SQRT_2;
    for _ in 0..2 {
        for row in 1..=COAST_N {
            let row_start = row * STRIDE + 1;
            for idx in row_start..row_start + COAST_N {
                let above = idx - STRIDE;
                let straight = metres[idx - 1].min(metres[above]) + COAST_STEP;
                let corner = metres[above - 1].min(metres[above + 1]) + diagonal;
                metres[idx] = metres[idx].min(straight).min(corner);
            }
        }
        metres.reverse();
    }
    for row in 0..COAST_N {
        let start = (row + 1) * STRIDE + 1;
        metres.copy_within(start..start + COAST_N, row * COAST_N);
    }
    metres[..COAST_N * COAST_N]
        .iter()
        .map(|dist| (dist * 255.0 / 16.0).round() as u8)
        .collect()
}
