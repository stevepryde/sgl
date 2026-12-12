//! The dynamic GI sample (`dynamic_gi_irradiance`) over several cascades
//! whose probes are written by hand (`sample_tests`' fixture): what each
//! cascade gives a receiver follows from where the cascades lie alone, so
//! the sample is held to the architecture's Dynamic diffuse GI computed
//! here in f64 from the placements.
//!
//! Every probe sees eight spacings in every direction and holds one light
//! in every direction, and every probe of a cascade that lights holds the
//! same, so a cascade's own weights cancel and its light is that light.
//! Origins, spacings, fades and receivers are dyadic, so a receiver's
//! lattice coordinates are exact in f32.
use super::sample_tests::{
    Cascade, Class, Probe, Receiver, Sample, UNLIT, lit, normals, sample_stack,
};
use crate::content::dynamic_gi::DynamicGiVolume;
use crate::scene::dynamic_gi::ProbePlacement;
use crate::{Scene, test_support};
use glam::{DVec3, Vec3};

/// Four cascades, the finest first, each within the whole share of the
/// next: lattices of spacings doubling from (1, 0.5, 2), the first three
/// with a fade, the origin the game gave lying off their first probe.
fn placements() -> [ProbePlacement; 4] {
    let placement = |origin, times: f32, probes, scroll, fade| ProbePlacement {
        volume: DynamicGiVolume {
            origin,
            spacing: Vec3::new(1., 0.5, 2.) * times,
            probes,
        },
        scroll,
        fade,
    };
    [
        placement(
            Vec3::ZERO,
            1.,
            [6, 5, 7],
            [0; 3],
            Vec3::new(0.25, -0.375, 0.125),
        ),
        placement(
            Vec3::new(-4.5, -2.5, -8.),
            2.,
            [8; 3],
            [3, 0, 5],
            Vec3::new(-0.25, 0.25, 0.5),
        ),
        placement(
            Vec3::new(-11.5, -6., -22.),
            4.,
            [8; 3],
            [7, 2, 1],
            Vec3::new(0.5, -0.5, -0.125),
        ),
        // The last cascade's fade is not its share's.
        placement(
            Vec3::new(-14., -7., -26.),
            8.,
            [5; 3],
            [1, 4, 2],
            Vec3::new(0.375, 0.25, -0.5),
        ),
    ]
}

/// A cascade's share of a receiver at `position` by where it lies: a
/// `followed` one's whole from a spacing and a half within each face, about
/// the origin the game gave, and none from half a spacing within it; the
/// last's whole within its extent and none a spacing past it.
fn share(placement: &ProbePlacement, followed: bool, position: Vec3) -> f64 {
    let volume = placement.volume;
    let at = (position - volume.origin).as_dvec3() / volume.spacing.as_dvec3();
    let last = DVec3::from_array(volume.probes.map(|n| f64::from(n - 1)));
    let within = if followed {
        let fade = placement.fade.as_dvec3();
        (at - (0.5 + fade)).min(last - 0.5 + fade - at)
    } else {
        1. - (-at).max(at - last)
    };
    within.clamp(DVec3::ZERO, DVec3::ONE).element_product()
}

/// What each of `placements`' cascades takes of a receiver at `position`,
/// `lights[c]` being whether cascade `c`'s probes about it light it: its
/// share of what the finer ones left. With it, what their placement gives
/// them all, whatever their probes hold.
fn weights(placements: &[ProbePlacement], position: Vec3, lights: &[bool]) -> (Vec<f64>, f64) {
    let (mut left, mut unreached) = (1., 1.);
    let weights = placements
        .iter()
        .zip(lights)
        .enumerate()
        .map(|(cascade, (placement, &lights))| {
            let share = share(placement, cascade + 1 < placements.len(), position);
            unreached *= 1. - share;
            if !lights {
                return 0.;
            }
            let take = left * share;
            left -= take;
            take
        })
        .collect();
    (weights, 1. - unreached)
}

/// A static receiver that is no probe ray's hit, seen along its normal.
fn receiver(position: Vec3, normal: Vec3) -> Receiver {
    Receiver {
        position,
        normal,
        view: normal,
        moving: false,
        probe_hit: false,
    }
}

/// `placements`' cascades, each cascade's probes all holding its `probes`.
fn uniform<'a>(placements: &[ProbePlacement], probes: &'a [Probe]) -> Vec<Cascade<'a>> {
    let held = probes.iter().map(|probe| move |_| *probe);
    placements
        .iter()
        .zip(held)
        .map(|(&placement, probe)| Cascade {
            placement,
            probe: Box::leak(Box::new(probe)),
        })
        .collect()
}

fn close(sample: f32, expected: f64, tolerance: f64) -> bool {
    (f64::from(sample) - expected).abs() <= tolerance
}

/// Over a lattice of receivers through all four cascades and past the
/// last, what the sample gives of each cascade is its share of what the
/// finer ones left, s_c (1 - s_0) ... (1 - s_(c-1)), which with the
/// fallback's (1 - s_0) ... (1 - s_3) is the whole. Each cascade's part is
/// read by lighting it alone at 1 among cascades that hold 0.
#[test]
fn cascade_shares_partition_unity() {
    let placements = placements();
    // From past the last cascade's fade on every side, in steps of eleven
    // eighths of the finest spacing, which pass through every eighth of
    // every cascade's fade.
    let step = Vec3::new(1.375, 0.6875, 2.75);
    let first = Vec3::new(-23., -12., -44.);
    let normal = Vec3::new(1., 2., -3.).normalize();
    let receivers: Vec<Receiver> = (0..39)
        .flat_map(|x| (0..39).flat_map(move |y| (0..38).map(move |z| [x, y, z])))
        .map(|at| receiver(first + Vec3::from(at.map(|at| at as f32)) * step, normal))
        .collect();
    let mut parts: Vec<Vec<f64>> = Vec::new();
    for lit_cascade in 0..placements.len() {
        let probes: Vec<Probe> = (0..placements.len())
            .map(|cascade| lit(f32::from(u8::from(cascade == lit_cascade)), 1.))
            .collect();
        let Some(samples) = sample_stack(&uniform(&placements, &probes), &receivers) else {
            return;
        };
        parts.push(
            samples
                .iter()
                .map(|sample| f64::from(sample.light) * f64::from(sample.share))
                .collect(),
        );
        // The share is the same whichever cascade holds the light.
        for (sample, receiver) in samples.iter().zip(&receivers) {
            let (expected, _) = weights(&placements, receiver.position, &[true; 4]);
            assert!(
                close(sample.share, expected.iter().sum(), 1e-6),
                "at {}: {sample:?}, not the share {expected:?} sum to",
                receiver.position
            );
        }
    }
    // Each pair of neighbours blends somewhere, and somewhere no cascade
    // reaches.
    let mut blended = [false; 3];
    let mut unreached = false;
    for (index, receiver) in receivers.iter().enumerate() {
        let (expected, reach) = weights(&placements, receiver.position, &[true; 4]);
        let parts: Vec<f64> = parts.iter().map(|part| part[index]).collect();
        for (cascade, (part, expected)) in parts.iter().zip(&expected).enumerate() {
            assert!(
                (-1e-6..=1. + 1e-6).contains(part) && (part - expected).abs() <= 1e-6,
                "at {}: cascade {cascade} gave {part}, not {expected}",
                receiver.position
            );
        }
        let fallback = 1. - reach;
        let whole = parts.iter().sum::<f64>() + fallback;
        assert!(
            (whole - 1.).abs() <= 1e-6,
            "at {}: {parts:?} and the fallback's {fallback} sum to {whole}",
            receiver.position
        );
        for (pair, blended) in blended.iter_mut().enumerate() {
            *blended |= parts[pair] > 0.05 && parts[pair + 1] > 0.05;
        }
        unreached |= reach == 0.;
    }
    assert!(
        blended == [true; 3] && unreached,
        "{blended:?}, {unreached}"
    );
}

/// Along a line out of the finest cascade's core, through its fade to the
/// second, the second's to the third and past the third's extent, in steps
/// of a sixty-fourth of the finest spacing, the light is the cascades'
/// lights by their weights: it never steps by more than the lights differ
/// times the step, falls from each cascade's light to the next's and never
/// back, and stays between the lights. Likewise along a line where the
/// finest cascade has half its share on another axis.
#[test]
fn a_cascade_boundary_is_continuous_and_monotone() {
    let placements = &placements()[..3];
    // Each cascade's light and sky visibility: the light falls outward and
    // the sky visibility rises.
    let lights = [0.75, 0.5, 0.25];
    let skies = [0.125, 0.5, 1.];
    let probes: Vec<Probe> = lights
        .iter()
        .zip(skies)
        .map(|(&light, sky)| lit(light, sky))
        .collect();
    let step = 1. / 64.;
    // In every cascade's core on y and z; and halfway through the finest's
    // fade on y.
    for (y, finest) in [(1., 1.), (1.3125, 0.5)] {
        let receivers: Vec<Receiver> = (0..=1184)
            .flat_map(|at| {
                let position = Vec3::new(2.5 + at as f32 * step, y, 6.);
                [Vec3::X, Vec3::new(1., 2., -3.).normalize()]
                    .map(|normal| receiver(position, normal))
            })
            .collect();
        let Some(samples) = sample_stack(&uniform(placements, &probes), &receivers) else {
            return;
        };
        let first = weights(placements, receivers[0].position, &[true; 3]).0;
        assert_eq!(first, [finest, 1. - finest, 0.], "the line's start");
        let mut reached = [false; 3];
        for (index, (sample, receiver)) in samples.iter().zip(&receivers).enumerate() {
            let (weights, _) = weights(placements, receiver.position, &[true; 3]);
            let share: f64 = weights.iter().sum();
            if share == 0. {
                assert!(
                    sample.share == 0. && sample.sky == 1.,
                    "past every cascade at {}: {sample:?}",
                    receiver.position
                );
                continue;
            }
            let blend =
                |held: &[f64; 3]| weights.iter().zip(held).map(|(w, l)| w * l).sum::<f64>() / share;
            let (light, sky) = (blend(&lights.map(f64::from)), blend(&skies.map(f64::from)));
            assert!(
                close(sample.light, light, 1e-5)
                    && close(sample.sky, sky, 1e-5)
                    && close(sample.share, share, 1e-5),
                "at {} facing {}: {sample:?}, not light {light} and sky {sky} at share {share}",
                receiver.position,
                receiver.normal
            );
            assert!(
                (0.25 - 1e-6..=0.75 + 1e-6).contains(&sample.light),
                "at {}: {sample:?} is not between the cascades' lights",
                receiver.position
            );
            for (reached, weight) in reached.iter_mut().zip(&weights) {
                *reached |= (weight / share - 1.).abs() <= 1e-9;
            }
            // The receiver a step back along the line, facing the same way.
            let Some(before) = index.checked_sub(2).map(|before| samples[before]) else {
                continue;
            };
            let (fall, rise) = (before.light - sample.light, sample.sky - before.sky);
            assert!(
                (-1e-6..=0.5 * step + 2e-6).contains(&fall)
                    && (-1e-6..=0.875 * step + 2e-6).contains(&rise)
                    && sample.share <= before.share + 1e-6,
                "at {}: {sample:?} a step after {before:?}",
                receiver.position
            );
        }
        assert_eq!(
            reached,
            [finest == 1., true, true],
            "each cascade's light alone"
        );
    }
}

/// A cascade none of whose probes about a receiver lights it takes nothing
/// of it, and the next takes the whole of what it would have: where the
/// finest cascade's probes are not yet blended or inactive, and for a
/// static receiver where they are dormant, the receiver takes the second's
/// light at the second's share, in the finest's core as in its fade. A
/// moving receiver takes dormant probes' light as it does active ones'.
/// Where the last cascade's probes light nothing, what it would have taken
/// is the receiver's fallback's.
#[test]
fn a_cascade_that_lights_nothing_hands_over_whole() {
    let placements = &placements()[..2];
    let (fine, coarse) = (lit(0.75, 0.125), lit(0.25, 0.5));
    // In the finest's core, in its fade on x and on two axes, and past the
    // second's extent by half a spacing.
    let places = [
        Vec3::new(2.5, 1., 6.),
        Vec3::new(4.25, 1., 6.),
        Vec3::new(4.5, 1.3125, 6.),
        Vec3::new(10.5, 1., 6.),
    ];
    let receivers: Vec<Receiver> = places
        .iter()
        .flat_map(|&position| normals().map(|normal| receiver(position, normal)))
        .flat_map(|receiver| [false, true].map(|moving| Receiver { moving, ..receiver }))
        .collect();
    let unlit = |class| Probe { class, ..UNLIT };
    for (what, probes, lights) in [
        (
            "the finest's probes not blended",
            [unlit(Class::Unlit), coarse],
            [[false, true]; 2],
        ),
        (
            "the finest's probes dormant",
            [
                Probe {
                    class: Class::Dormant,
                    ..fine
                },
                coarse,
            ],
            [[false, true], [true, true]],
        ),
        (
            "the last's probes not blended",
            [fine, unlit(Class::Unlit)],
            [[true, false]; 2],
        ),
    ] {
        let Some(samples) = sample_stack(&uniform(placements, &probes), &receivers) else {
            return;
        };
        for (sample, receiver) in samples.iter().zip(&receivers) {
            let lights = lights[usize::from(receiver.moving)];
            let (weights, _) = weights(placements, receiver.position, &lights);
            let share = weights[0] + weights[1];
            let blend = |fine: f32, coarse: f32| {
                (weights[0] * f64::from(fine) + weights[1] * f64::from(coarse)) / share
            };
            let expected = if share > 0. {
                (blend(fine.light, coarse.light), blend(fine.sky, coarse.sky))
            } else {
                (0., 1.)
            };
            assert!(
                close(sample.light, expected.0, 1e-5)
                    && close(sample.sky, expected.1, 1e-5)
                    && close(sample.share, share, 1e-5),
                "{what}, at {} facing {}, moving {}: {sample:?}, not {expected:?} at {share}",
                receiver.position,
                receiver.normal,
                receiver.moving
            );
        }
    }
    // What those expectations are: the second cascade's light whole in the
    // finest's core, where the finest would have taken everything.
    let core = weights(placements, places[0], &[false, true]).0;
    assert_eq!(core, [0., 1.]);
}

/// The receiver is inside both cascades and farther from every probe than
/// the nearer wall recorded by `blocked`. The blocked probes therefore
/// cannot light it. A visible coarse probe can light it through a blocked
/// fine cascade, and an occluded active cascade keeps open-sky fallback out
/// of its covered share even when the coarser cascade is occluded, unlit, or
/// (for static receivers) dormant, while `[UNLIT, visible]` and `[fine, UNLIT]`
/// keep their baseline hand-over across core, fade, moving, and probe hits.
#[test]
fn walls_keep_hidden_probe_light_and_sky_out() {
    let placements = &placements()[..2];
    let visible = lit(0.25, 0.5);
    let fine = lit(0.75, 0.125);
    let blocked = Probe {
        depth: 0.03125,
        ..lit(2., 1.)
    };
    let dormant = Probe {
        class: Class::Dormant,
        ..lit(0.5, 0.75)
    };
    // In the finest cascade's core (s0 = 1) and halfway through its fade (s0 = 0.5),
    // both within the coarse cascade's core (s1 = 1, reach = 1).
    let places = [Vec3::new(2.5, 1., 6.), Vec3::new(4.25, 1., 6.)];
    assert_eq!(share(&placements[0], true, places[0]), 1.);
    assert_eq!(share(&placements[0], true, places[1]), 0.5);
    let receivers: Vec<Receiver> = places
        .into_iter()
        .flat_map(|position| {
            [false, true].into_iter().flat_map(move |moving| {
                [false, true].map(move |probe_hit| Receiver {
                    moving,
                    probe_hit,
                    ..receiver(position, Vec3::Y)
                })
            })
        })
        .collect();

    for (what, probes) in [
        ("[blocked, visible]", [blocked, visible]),
        ("[blocked, blocked]", [blocked, blocked]),
        ("[blocked, UNLIT]", [blocked, UNLIT]),
        ("[blocked, dormant]", [blocked, dormant]),
        ("[UNLIT, visible]", [UNLIT, visible]),
        ("[fine, UNLIT]", [fine, UNLIT]),
    ] {
        let Some(samples) = sample_stack(&uniform(placements, &probes), &receivers) else {
            return;
        };
        for (sample, receiver) in samples.iter().zip(&receivers) {
            let s0 = share(&placements[0], true, receiver.position);
            let s1 = share(&placements[1], false, receiver.position);
            let reach = s0 + (1. - s0) * s1;
            let active = |probe: Probe| {
                probe.class == Class::Active || (probe.class == Class::Dormant && receiver.moving)
            };
            let vis = |probe: Probe| if probe.depth < 0.1 { 0. } else { 1. };
            let mut covered = 0.;
            let mut left = 1.;
            let mut irradiance = 0.;
            let mut sky = 0.;
            for (&probe, s) in probes.iter().zip([s0, s1]) {
                if active(probe) {
                    covered += (1. - covered) * s;
                    let take = left * s * vis(probe);
                    irradiance += f64::from(probe.light) * take;
                    sky += f64::from(probe.sky) * take;
                    left -= take;
                }
            }
            let (expected_light, expected_sky, expected_share) = if receiver.probe_hit {
                (
                    irradiance / reach,
                    (sky + (reach - covered).max(0.)) / reach,
                    reach,
                )
            } else if covered > 0. {
                (irradiance / covered, sky / covered, covered)
            } else {
                (0., 1., 0.)
            };
            assert!(
                close(sample.light, expected_light, 1e-5)
                    && close(sample.sky, expected_sky, 1e-5)
                    && close(sample.share, expected_share, 1e-5),
                "{what} at {} (moving={}, probe_hit={}): got {sample:?}, expected ({expected_light}, {expected_sky}, {expected_share})",
                receiver.position,
                receiver.moving,
                receiver.probe_hit
            );
        }
    }
}

/// A probe ray's hit takes the share the cascades' placement gives it
/// whatever their probes hold, and black at a sky visibility of 1 for what
/// no cascade's probes light: the whole where none does, and the last
/// cascade's part where only the finest's do. Any other receiver keeps its
/// fallback for that part. Past every cascade a hit has no share either.
#[test]
fn a_probe_hit_takes_the_stacks_zero_where_no_cascade_weighs() {
    let placements = &placements()[..2];
    let fine = lit(0.75, 0.125);
    // In the finest's core, halfway through its fade, half a spacing past
    // the second's extent, and past both.
    let places = [
        Vec3::new(2.5, 1., 6.),
        Vec3::new(4.25, 1., 6.),
        Vec3::new(10.5, 1., 6.),
        Vec3::new(40., 1., 6.),
    ];
    let receivers: Vec<Receiver> = places
        .iter()
        .flat_map(|&position| normals().map(|normal| receiver(position, normal)))
        .flat_map(|receiver| {
            [false, true].map(|probe_hit| Receiver {
                probe_hit,
                ..receiver
            })
        })
        .collect();
    for (what, probes, lights) in [
        ("no probe lights", [UNLIT, UNLIT], [false, false]),
        (
            "the finest's probes alone light",
            [fine, UNLIT],
            [true, false],
        ),
    ] {
        let Some(samples) = sample_stack(&uniform(placements, &probes), &receivers) else {
            return;
        };
        for (sample, receiver) in samples.iter().zip(&receivers) {
            let (weights, reach) = weights(placements, receiver.position, &lights);
            let taken = weights[0];
            // A hit's light and sky visibility are over what the placement
            // gives, the part no probe lights black and open to the sky.
            let (share, lit_part) = if receiver.probe_hit {
                (reach, taken)
            } else {
                (taken, taken)
            };
            let expected = if share > 0. {
                (
                    lit_part * f64::from(fine.light) / share,
                    (lit_part * f64::from(fine.sky) + (share - lit_part)) / share,
                )
            } else {
                (0., 1.)
            };
            assert!(
                close(sample.light, expected.0, 1e-5)
                    && close(sample.sky, expected.1, 1e-5)
                    && close(sample.share, share, 1e-5),
                "{what}, at {}, a hit {}: {sample:?}, not {expected:?} at {share}",
                receiver.position,
                receiver.probe_hit
            );
        }
    }
    // What those expectations are, for a hit halfway through the finest's
    // fade: half its light, and the whole share.
    let (weights, reach) = weights(placements, places[1], &[true, false]);
    assert_eq!((weights[0], reach), (0.5, 1.));
}

/// A volume that follows its game's origin scrolls when the origin passes
/// halfway to the next lattice point. Just before and just after that step
/// each receiver takes the same light: the share of a cascade a coarser one
/// follows fades about the origin the game gave, which the step moves by
/// two millionths of a spacing, and the plane of probes that leaves and the
/// one that enters weigh nothing, here holding a light no sample may show.
#[test]
fn a_scroll_step_moves_no_receivers_light() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let [fine, coarse, ..] = placements().map(|placement| placement.volume);
    let mut scene = Scene::new(&device, &queue);
    scene
        .set_dynamic_gi_volumes(&device, &[fine, coarse])
        .unwrap();
    // The finest volume's origin a little short of halfway to its lattice's
    // next point along x, and a little past it.
    let nearly = 1. / 262_144.;
    let mut placed = |along: f32| {
        let moved = DynamicGiVolume {
            origin: fine.origin + Vec3::X * fine.spacing.x * along,
            ..fine
        };
        scene
            .set_dynamic_gi_volumes(&device, &[moved, coarse])
            .unwrap();
        let [Some(fine), Some(coarse), None, None] = scene.dynamic_gi_placements() else {
            panic!("two cascades");
        };
        [fine, coarse]
    };
    let before = placed(0.5 - nearly);
    let after = placed(0.5 + nearly);
    assert_eq!(
        (
            before[0].scroll,
            after[0].scroll,
            before[1],
            after[0].volume.origin
        ),
        (
            [0; 3],
            [1, 0, 0],
            after[1],
            fine.origin + Vec3::X * fine.spacing.x
        ),
        "the step scrolls the finest volume alone, by one spacing"
    );
    let (lights, skies) = ([0.75, 0.25], [0.125, 0.5]);
    let coarse_probe = lit(lights[1], skies[1]);
    // A light no sample may show, on the plane the step is about to drop
    // and on the one it brought in.
    let poison = lit(64., 0.);
    let fine_probe = |plane: u32| {
        move |[x, _, _]: [u32; 3]| {
            if x == plane {
                poison
            } else {
                lit(lights[0], skies[0])
            }
        }
    };
    // Across the finest volume and a spacing past each face, in its core on
    // y and z and halfway through its fade on y.
    let receivers: Vec<Receiver> = [1., 1.3125]
        .into_iter()
        .flat_map(|y| (0..=128).map(move |at| Vec3::new(-1.5 + at as f32 / 16., y, 6.)))
        .flat_map(|position| {
            [Vec3::X, Vec3::NEG_X, Vec3::new(1., 2., -3.).normalize()]
                .map(|normal| receiver(position, normal))
        })
        .collect();
    let sample = |placements: [ProbePlacement; 2], plane| {
        sample_stack(
            &[
                Cascade {
                    placement: placements[0],
                    probe: &fine_probe(plane),
                },
                Cascade {
                    placement: placements[1],
                    probe: &|_| coarse_probe,
                },
            ],
            &receivers,
        )
    };
    let (Some(first), Some(second)) = (sample(before, 0), sample(after, fine.probes[0] - 1)) else {
        return;
    };
    let mut blended = 0;
    for ((first, second), receiver) in first.iter().zip(&second).zip(&receivers) {
        let differs = |pick: fn(&Sample) -> f32| (pick(first) - pick(second)).abs() > 1e-5;
        assert!(
            !differs(|sample| sample.light)
                && !differs(|sample| sample.sky)
                && !differs(|sample| sample.share),
            "at {} facing {}: {first:?} before the step and {second:?} after",
            receiver.position,
            receiver.normal
        );
        // And both are the cascades' lights by where the volumes lie.
        let (weights, _) = weights(&before, receiver.position, &[true; 2]);
        let light = weights[0] * f64::from(lights[0]) + weights[1] * f64::from(lights[1]);
        assert!(
            close(first.light, light, 1e-5) && first.share == 1.,
            "at {}: {first:?}, not {light}",
            receiver.position
        );
        blended += u32::from(weights[0] > 0.05 && weights[1] > 0.05);
    }
    assert!(blended >= 60, "{blended} receivers blend the two cascades");
}

/// A newly uncovered fine cell has a large outlier and a wrong view of
/// the sky. During relocation a covered cell keeps the trusted coarse
/// illumination. Without a coarse estimate it must stay dark, including
/// in the feedback used by the next bounce. Once confirmed, its estimate
/// competes with visible coarse light, and keeps its full strength when
/// the coarse estimate is missing or occluded.
#[test]
fn provisional_light_waits_for_classification_without_admitting_sky() {
    let placements = &placements()[..2];
    let receivers: Vec<_> = [false, true]
        .into_iter()
        .flat_map(|moving| {
            [false, true].map(move |probe_hit| Receiver {
                moving,
                probe_hit,
                ..receiver(Vec3::new(2.5, 1., 6.), Vec3::Y)
            })
        })
        .collect();
    let provisional = Probe {
        class: Class::Provisional,
        ..lit(16., 1.)
    };
    let confirming = Probe {
        class: Class::HalfReady,
        ..lit(1., 1.)
    };
    let coarse = lit(0.25, 0.);
    let hidden = Probe {
        depth: 0.03125,
        ..lit(16., 1.)
    };
    let warming_hidden = Probe {
        class: Class::HalfReady,
        ..hidden
    };
    for (probes, expected, sky) in [
        ([provisional, coarse], 0.25, 0.),
        ([provisional, UNLIT], 0., 0.),
        ([confirming, coarse], 0.625, 0.5),
        ([confirming, UNLIT], 1., 1.),
        ([confirming, hidden], 1., 1.),
        ([hidden, confirming], 1., 1.),
        ([confirming, confirming], 1., 1.),
        ([warming_hidden, UNLIT], 0., 0.),
        ([warming_hidden, hidden], 0., 0.),
        ([lit(1., 1.), coarse], 1., 1.),
    ] {
        let Some(samples) = sample_stack(&uniform(placements, &probes), &receivers) else {
            return;
        };
        for sample in samples {
            assert!(
                sample.share == 1.
                    && (sample.light - expected).abs() < 1e-5
                    && (sample.sky - sky).abs() < 1e-5,
                "{sample:?}: expected {expected}, sky {sky}"
            );
        }
    }
}

/// At the X midpoint between two probe planes, a receiver facing up
/// sees a left/right mirror pair with identical geometry. A half-ready
/// bright neighbour should supply one third of the mixture with a settled
/// dark neighbour. With no competing estimate, the same visible light
/// should retain full intensity, including on a secondary bounce.
#[test]
fn a_warming_neighbour_changes_the_mix_without_dimming_an_isolated_cell() {
    let placement = placements()[0];
    let receivers = [false, true].map(|probe_hit| Receiver {
        probe_hit,
        ..receiver(Vec3::new(2.5, 1., 6.), Vec3::Y)
    });
    for (neighbour, expected) in [(lit(0., 0.), 1. / 3.), (UNLIT, 1.)] {
        let layer = Cascade {
            placement,
            probe: &|[x, _, _]| {
                if x < 3 {
                    neighbour
                } else {
                    Probe {
                        class: Class::HalfReady,
                        ..lit(1., 1.)
                    }
                }
            },
        };
        let Some(samples) = sample_stack(&[layer], &receivers) else {
            return;
        };
        for sample in samples {
            assert!(
                (sample.light - expected).abs() < 1e-5 && (sample.sky - expected).abs() < 1e-5,
                "{sample:?}: expected {expected} for light and sky"
            );
        }
    }
}
