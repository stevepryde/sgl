//! Screen-space indirect light (`Settings::screen_space_indirect`,
//! `FrameInput::screen_space_indirect_radius`) in the scenario harness
//! (`specs/testing.md`, "SGL3D scenario harness"): an emissive wall, red
//! only, beside a white diffuse floor, under black sky with no lights and
//! no GI volume, so whatever reaches the floor is the wall's bounce. Every
//! oracle is the contract's: the floor is exactly black without the pass
//! and in the frames it keeps nothing for (SI-1, SI-2); the bounce keeps
//! the emitter's colour and stays below its radiance times the floor's
//! albedo, however often it bounces; nothing beyond the radius takes any
//! (SI-3, SI-4); and what a source or an occluder leaves behind goes far
//! sooner than the accumulation's capped rate lets it (SI-5, SI-7).
//! Antialiasing is off, so each frame's composite is its own.
//!
//! Coverage: both levels at rest, the first frame, a camera cut, a resize,
//! camera translation with rotation, a moving lit box uncovering what lies
//! behind it, a second diffuse wall that passes the bounce on, the source
//! removed, and a post and an emitter that cross the view and stop, under a
//! still camera and one that follows the post, which leave no wake or
//! trail where they were (SI-7). Not covered yet: an object moving along
//! the view.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;

use scenario::geometry::{Pose, View};
use scenario::image::{Image, Region, centre};
use scenario::rig::{Dump, HALF_STEP, Rig, gpu};
use sgl_3d::asset::{Asset, CpuMesh, Material, Vertex};
use sgl_3d::diagnostics::{self, DiagnosticTarget};
use sgl_3d::glam::Vec3;
use sgl_3d::settings::{Antialiasing, ScreenSpaceIndirect};
use sgl_3d::{InstanceId, InstanceState};

/// A vertical field of view whose half-angle's tangent is 1/2: the floor 3
/// m ahead spans 4 by 3 m.
const VIEW: View = View {
    size: [128, 96],
    fov_y: 0.927_295_2,
    near: 0.05,
};
/// The floor's plane, facing the camera, and the wall's, facing -x.
const FLOOR_Z: f32 = -3.;
const WALL_X: f32 = 0.6;
/// The wall's radiance, red only, and the floor's albedo.
const WALL_RADIANCE: f32 = 1.;
const FLOOR_ALBEDO: f32 = 1.;

/// A quad about `center` spanning `u` and `v` from it each way, facing
/// u × v.
fn face(center: Vec3, u: Vec3, v: Vec3) -> CpuMesh {
    let normal = u.cross(v).normalize();
    CpuMesh {
        vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .map(|(a, b): (f32, f32)| Vertex {
                uv1: [0.0; 2],
                position: (center + u * a + v * b).to_array(),
                normal: normal.to_array(),
                uv: [(a + 1.) / 2., (1. - b) / 2.],
                color: [1.; 4],
                tangent: u.normalize().extend(1.).to_array(),
                lightmap_bounds: [0., 0., 1., 1.],
                lightmap_uv: [0.; 2],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    }
}

/// The six faces of a box about the origin, `half` metres to each side.
fn cube(half: f32) -> Vec<CpuMesh> {
    let [x, y, z] = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| axis * half);
    vec![
        face(x, -z, y),
        face(-x, z, y),
        face(y, x, -z),
        face(-y, x, z),
        face(z, x, y),
        face(-z, -x, y),
    ]
}

/// `meshes` of a fully rough dielectric of `base` colour emitting
/// `emissive`.
fn model(meshes: Vec<CpuMesh>, base: [f32; 3], emissive: [f32; 3]) -> Asset {
    Asset {
        meshes,
        materials: vec![Material {
            name: "screen-space indirect fixture".into(),
            base: [base[0], base[1], base[2], 1.],
            emissive,
            metallic: 0.,
            roughness: 1.,
            ..Material::default()
        }],
        images: Vec::new(),
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    }
}

/// The floor, 4.6 by 6 m, from x = -4 m to the wall.
fn floor() -> Asset {
    model(
        vec![face(
            Vec3::new(-1.7, 0., FLOOR_Z),
            Vec3::X * 2.3,
            Vec3::Y * 3.,
        )],
        [FLOOR_ALBEDO; 3],
        [0.; 3],
    )
}

/// The wall standing on the floor at x = 0.6 m, from the floor to 0.3 m
/// from the camera, black and emitting red alone.
fn wall() -> Asset {
    model(
        vec![face(
            Vec3::new(WALL_X, 0., -1.65),
            Vec3::Z * 1.35,
            Vec3::Y * 3.,
        )],
        [0.; 3],
        [WALL_RADIANCE, 0., 0.],
    )
}

/// The rig over black sky with screen-space indirect light at `level`,
/// holding `models`, each placed at the origin: their instances in order.
fn stage(level: ScreenSpaceIndirect, models: Vec<Asset>) -> Option<(Rig, Vec<InstanceId>)> {
    let gpu = gpu()?;
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    rig.views[0].settings.screen_space_indirect = level;
    let ids = models
        .into_iter()
        .map(|asset| rig.add_model(asset, Pose::at(Vec3::ZERO)))
        .collect();
    Some((rig, ids))
}

/// The pixels where `instance` is the surface, seen in the frame just
/// rendered.
fn surface(rig: &Rig, instance: InstanceId) -> Region {
    rig.read(DiagnosticTarget::SourceId)
        .region_of(diagnostics::source_id(instance))
}

/// The pixels of the frame just rendered, by the camera at `pose`, where
/// the floor (`floor`) is the surface at a point whose distance from the
/// wall lies within `from..to` metres.
fn floor_band(rig: &Rig, floor: InstanceId, pose: Pose, from: f32, to: f32) -> Region {
    let lens = rig.views[0].lens;
    let camera = lens.camera(pose);
    let surface = surface(rig, floor);
    Region::from_fn(lens.size, |pixel| {
        let ray = lens.ray(&camera, centre(pixel));
        let point = pose.position + ray * ((FLOOR_Z - pose.position.z) / ray.z);
        let distance = WALL_X - point.x;
        surface.contains(pixel) && (from..to).contains(&distance)
    })
}

/// The band of floor by the wall, and the band farther out.
const NEAR: (f32, f32) = (0.05, 0.4);
const FAR: (f32, f32) = (1.6, 2.4);

fn mean_red(image: &Image, region: &Region) -> f32 {
    assert!(!region.is_empty(), "a mean over no pixels");
    region.iter().map(|pixel| image.at(pixel)[0]).sum::<f32>() / region.len() as f32
}

/// Asserts `region` of `image` is exactly black.
fn assert_black(image: &Image, region: &Region, what: &str) {
    assert!(!region.is_empty(), "{what}: no pixels");
    for pixel in region.iter() {
        assert_eq!(image.at(pixel)[..3], [0.; 3], "{what}: lit at {pixel:?}");
    }
}

/// Asserts every pixel of `region` of `image` takes the wall's bounce: red
/// above 0, green and blue 0, and at most the wall's radiance times the
/// floor's albedo.
fn assert_bounce(image: &Image, region: &Region, what: &str) {
    assert!(!region.is_empty(), "{what}: no pixels");
    let bound = WALL_RADIANCE * FLOOR_ALBEDO * (1. + HALF_STEP);
    for pixel in region.iter() {
        let [r, g, b, _] = image.at(pixel);
        assert!(r > 0., "{what}: no bounce at {pixel:?}");
        assert_eq!([g, b], [0.; 2], "{what}: another colour at {pixel:?}");
        assert!(r <= bound, "{what}: {r} at {pixel:?} above {bound}");
    }
}

// Plausible defects: the pass lights the floor while off, or its lighting
// takes nothing or the wrong channels, or makes light (a gain, a measure
// past the hemisphere), or its reach fades the wrong way. Oracle: with the
// setting off the floor is exactly black, as nothing else lights it; at
// Low and High, from the third frame, the floor by the wall takes red
// alone, at most the wall's radiance times the floor's albedo, and no less
// on average than the floor farther out.
#[test]
fn a_lit_wall_bounces_onto_the_floor_beside_it_and_nothing_does_when_off() {
    let mut dump = Dump::new("a_lit_wall_bounces_onto_the_floor_beside_it");
    for level in [
        ScreenSpaceIndirect::Off,
        ScreenSpaceIndirect::Low,
        ScreenSpaceIndirect::High,
    ] {
        let Some((mut rig, ids)) = stage(level, vec![floor(), wall()]) else {
            return;
        };
        for frame in 0..3 {
            rig.render(frame);
        }
        let image = rig.read(DiagnosticTarget::Composite);
        dump.image(&format!("{level:?}"), &image);
        let pose = Pose::at(Vec3::ZERO);
        if level == ScreenSpaceIndirect::Off {
            assert_black(&image, &surface(&rig, ids[0]), "off");
            continue;
        }
        let near = floor_band(&rig, ids[0], pose, NEAR.0, NEAR.1);
        let far = floor_band(&rig, ids[0], pose, FAR.0, FAR.1);
        assert_bounce(&image, &near, &format!("{level:?}"));
        let (near, far) = (mean_red(&image, &near), mean_red(&image, &far));
        dump.metric(format!("{level:?} near"), near);
        dump.metric(format!("{level:?} far"), far);
        assert!(
            near >= far,
            "{level:?}: the floor by the wall {near} below {far}"
        );
    }
}

// Plausible defects: bounce radiance leaks across a cut or a resize from an
// invalidated capture, which no longer stands for what is on screen (SI-1,
// SI-2). Oracle: the first frame, the frame of a camera cut and the frame
// after a resize show the floor exactly black (no prior radiance capture),
// and the frame after each shows the bounce.
#[test]
fn the_bounce_is_one_frame_late_and_restarts_on_a_cut_and_a_resize() {
    let Some((mut rig, ids)) = stage(ScreenSpaceIndirect::Low, vec![floor(), wall()]) else {
        return;
    };
    let pose = Pose::at(Vec3::ZERO);
    let mut frame = 0;
    let mut shot = |rig: &mut Rig, cut: bool| {
        rig.views[0].input.camera_cut = cut;
        rig.render(frame);
        frame += 1;
        let image = rig.read(DiagnosticTarget::Composite);
        let floor = surface(rig, ids[0]);
        let near = floor_band(rig, ids[0], pose, NEAR.0, NEAR.1);
        (image, floor, near)
    };
    let (image, floor, _) = shot(&mut rig, false);
    assert_black(&image, &floor, "the first frame");
    let (image, _, near) = shot(&mut rig, false);
    assert_bounce(&image, &near, "the second frame");
    let (image, floor, _) = shot(&mut rig, true);
    assert_black(&image, &floor, "a camera cut");
    let (image, _, near) = shot(&mut rig, false);
    assert_bounce(&image, &near, "after a camera cut");
    rig.views[0].lens = View {
        size: [112, 84],
        ..VIEW
    };
    let (image, floor, _) = shot(&mut rig, false);
    assert_black(&image, &floor, "a resize");
    let (image, _, near) = shot(&mut rig, false);
    assert_bounce(&image, &near, "after a resize");
}

// Plausible defects: previous-frame radiance or temporal history reprojects
// with the wrong motion or camera, so under camera motion the floor takes
// another surface's light or none (SI-2, SI-3). Oracle: with the camera
// moving sideways and back and turning each frame, the wall on screen
// throughout, the floor by the wall takes the bounce, within its bound, on
// every frame after the second.
#[test]
fn the_bounce_stays_under_camera_translation_and_rotation() {
    let Some((mut rig, ids)) = stage(ScreenSpaceIndirect::Low, vec![floor(), wall()]) else {
        return;
    };
    for frame in 0..24 {
        let t = frame as f32;
        let pose = Pose {
            position: Vec3::new(-0.01 * t, 0.005 * t, 0.01 * t),
            yaw: 0.002 * t,
        };
        rig.look(pose);
        rig.render(frame);
        if frame >= 2 {
            let image = rig.read(DiagnosticTarget::Composite);
            let near = floor_band(&rig, ids[0], pose, NEAR.0, NEAR.1);
            assert_bounce(&image, &near, &format!("frame {frame}"));
        }
    }
}

// Plausible defects: history or the lighting's read keeps a moving
// surface's light where it no longer is, so the surface it uncovers takes
// light it never could (SI-3, SI-4). Oracle: a white box by the wall,
// within a 1 m radius of it, takes the wall's bounce, and moves across in
// front of a white backdrop 4 m behind, beyond the radius from both, which
// therefore takes none: the backdrop stays exactly black on every frame,
// the pixels the box uncovers included.
#[test]
fn a_revealed_surface_takes_none_of_what_hid_it() {
    let backdrop = model(
        vec![face(Vec3::new(0., 0., -6.), Vec3::X * 6., Vec3::Y * 5.)],
        [1.; 3],
        [0.; 3],
    );
    let short_wall = model(
        vec![face(
            Vec3::new(WALL_X, 0., -1.5),
            Vec3::Z * 0.5,
            Vec3::Y * 1.,
        )],
        [0.; 3],
        [WALL_RADIANCE, 0., 0.],
    );
    let Some((mut rig, ids)) = stage(ScreenSpaceIndirect::Low, vec![backdrop, short_wall]) else {
        return;
    };
    rig.views[0].input.screen_space_indirect_radius = 1.;
    let box_id = rig.add_model(model(cube(0.15), [1.; 3], [0.; 3]), Pose::at(Vec3::ZERO));
    let mut lit = false;
    for frame in 0..20 {
        let at = Vec3::new(0.35 - 0.05 * frame as f32, 0., -1.5);
        let state = InstanceState {
            pose: Pose::at(at).matrix(),
            ..*rig.scene.instance(box_id).unwrap()
        };
        rig.scene
            .set_instance(&rig.gpu.queue, box_id, state)
            .unwrap();
        rig.render(frame);
        let image = rig.read(DiagnosticTarget::Composite);
        assert_black(&image, &surface(&rig, ids[0]), &format!("frame {frame}"));
        lit |= surface(&rig, box_id)
            .iter()
            .any(|pixel| image.at(pixel)[0] > 0.);
    }
    assert!(lit, "the box never took the wall's bounce");
}

// Plausible defects: the accumulation keeps more than its cap, or a
// variance or similarity test holds a removed source's light, so the
// bounce outlives its source (SI-5); or it lets go only at the cap's rate,
// so a light switched off dims over a quarter of a second (SI-7). Oracle:
// after more than 16 frames at rest the wall is hidden. A plain
// accumulation of 16 frames still shows (15/16)^4, 0.77, of the resting
// bounce in the fifth frame after, the kept result being a frame late: the
// floor by the wall shows under half of that. 65 frames after, it holds at
// most 2%, from the cap alone: (15/16)^64 is 0.016.
#[test]
fn the_bounce_fades_after_its_source_leaves() {
    let Some((mut rig, ids)) = stage(ScreenSpaceIndirect::Low, vec![floor(), wall()]) else {
        return;
    };
    let pose = Pose::at(Vec3::ZERO);
    for frame in 0..20 {
        rig.render(frame);
    }
    let near = floor_band(&rig, ids[0], pose, NEAR.0, NEAR.1);
    let resting = mean_red(&rig.read(DiagnosticTarget::Composite), &near);
    assert!(resting > 0., "no bounce at rest");
    let state = InstanceState {
        visible: false,
        ..*rig.scene.instance(ids[1]).unwrap()
    };
    rig.scene
        .set_instance(&rig.gpu.queue, ids[1], state)
        .unwrap();
    for frame in 20..25 {
        rig.render(frame);
    }
    let soon = mean_red(&rig.read(DiagnosticTarget::Composite), &near);
    for frame in 25..85 {
        rig.render(frame);
    }
    let left = mean_red(&rig.read(DiagnosticTarget::Composite), &near);
    println!("resting {resting}; four gathers after the wall left {soon}; 65 frames after {left}");
    let plain = (15f32 / 16.).powi(4) * resting;
    assert!(
        soon <= 0.5 * plain,
        "{soon} remains four gathers after the wall left; a plain accumulation holds {plain}"
    );
    assert!(
        left <= 0.02 * resting,
        "{left} remains of a resting {resting}"
    );
}

// Plausible defects: the bounce feeds itself: last frame's bounce is part
// of this frame's lit colour (D-65), so a weight that is not a measure, a
// coverage past 1 or a filter that adds light compounds from frame to
// frame between two surfaces that face each other. Oracle: a second wall,
// white and unlit, faces the lit one across the floor, so light passes
// between it and the floor without end. Nothing reflects more than it
// takes and the lit wall's radiance is the most anything gives, so after 48
// frames every pixel of the floor and of the white wall is red alone and at
// most that radiance times the albedo, and the white wall shows some.
#[test]
fn light_that_bounces_again_stays_within_its_source() {
    let facing_wall = model(
        vec![face(
            Vec3::new(-WALL_X, 0., -1.65),
            -Vec3::Z * 1.35,
            Vec3::Y * 3.,
        )],
        [FLOOR_ALBEDO; 3],
        [0.; 3],
    );
    for level in [ScreenSpaceIndirect::Low, ScreenSpaceIndirect::High] {
        let Some((mut rig, ids)) = stage(level, vec![floor(), wall(), facing_wall.clone()]) else {
            return;
        };
        for frame in 0..48 {
            rig.render(frame);
        }
        let image = rig.read(DiagnosticTarget::Composite);
        let bound = WALL_RADIANCE * FLOOR_ALBEDO * (1. + HALF_STEP);
        let mut most = [0f32; 2];
        for (index, id) in [ids[0], ids[2]].into_iter().enumerate() {
            let region = surface(&rig, id);
            assert!(
                !region.is_empty(),
                "{level:?}: surface {index} is out of view"
            );
            for pixel in region.iter() {
                let [r, g, b, _] = image.at(pixel);
                assert_eq!([g, b], [0.; 2], "{level:?}: another colour at {pixel:?}");
                assert!(r <= bound, "{level:?}: {r} at {pixel:?} above {bound}");
                most[index] = most[index].max(r);
            }
        }
        println!(
            "{level:?}: the floor shows at most {}, the white wall {}",
            most[0], most[1]
        );
        assert!(most[1] > 0., "{level:?}: the white wall takes no bounce");
    }
}

/// The ground's height: the camera stands 1.2 m above it and looks along
/// it, as a camera that follows a character does.
const GROUND_Y: f32 = -1.2;
/// A post standing on the ground, a character's leg: its half extents, how
/// far ahead of the camera it walks, and how far it walks across the view
/// each frame, three pixels of the walk's view at its distance.
const POST_HALF: Vec3 = Vec3::new(0.1, 0.45, 0.1);
const POST_Z: f32 = -4.;
const POST_STEP: f32 = 0.125;
/// The frames the post stands before it walks, enough to fill the
/// accumulation's cap of 16, and the frames it then walks.
const POST_REST: u32 = 20;
const POST_WALK: u32 = 16;
/// The walk's view: twice the fixture's, so the post is 5 pixels wide.
const WALK_VIEW: View = View {
    size: [256, 192],
    ..VIEW
};

/// A box about the origin, `half` metres each way along x, y and z.
fn slab(half: Vec3) -> Vec<CpuMesh> {
    let [x, y, z] = [Vec3::X * half.x, Vec3::Y * half.y, Vec3::Z * half.z];
    vec![
        face(x, -z, y),
        face(-x, z, y),
        face(y, x, -z),
        face(-y, x, z),
        face(z, x, y),
        face(-z, -x, y),
    ]
}

/// Where the post stands in `frame` of its walk: at rest, then a step along
/// +x each frame.
fn post_at(frame: u32) -> Vec3 {
    let steps = frame.saturating_sub(POST_REST) as f32;
    Vec3::new(-1. + POST_STEP * steps, GROUND_Y + POST_HALF.y, POST_Z)
}

/// The radiance, red alone, of the post that glows.
const GLOW_RADIANCE: f32 = 4.;

/// What crosses the ground: a dark post under an even ambient light, which
/// shades the ground about it, or a post that glows in the dark, which
/// lights it.
#[derive(Clone, Copy)]
enum Walker {
    Shade,
    Glow,
}

/// A grey ground with `walker`'s post standing on it where `frame` of the
/// walk has it, at the High level: the rig, the ground and the post.
fn walk_stage(walker: Walker, frame: u32) -> Option<(Rig, InstanceId, InstanceId)> {
    let gpu = gpu()?;
    let mut rig = Rig::new(&gpu, WALK_VIEW, Antialiasing::Off, 0.);
    rig.views[0].settings.screen_space_indirect = ScreenSpaceIndirect::High;
    let (base, emissive) = match walker {
        Walker::Shade => {
            let light = &mut rig.views[0].input.hemisphere_light;
            light.sky_color = [1.; 3];
            light.ground_color = [1.; 3];
            light.intensity = 1.;
            ([0.2; 3], [0.; 3])
        }
        Walker::Glow => ([0.; 3], [GLOW_RADIANCE, 0., 0.]),
    };
    let ground = rig.add_model(
        model(
            vec![face(
                Vec3::new(0., GROUND_Y, -6.),
                Vec3::X * 8.,
                -Vec3::Z * 8.,
            )],
            [0.5; 3],
            [0.; 3],
        ),
        Pose::at(Vec3::ZERO),
    );
    let post = rig.add_model(
        model(slab(POST_HALF), base, emissive),
        Pose::at(post_at(frame)),
    );
    Some((rig, ground, post))
}

/// The pixels of the frame just rendered, by the camera at `pose`, where
/// the ground is the surface at a point `includes` takes, given its x and
/// z.
fn ground_where(
    rig: &Rig,
    ground: InstanceId,
    pose: Pose,
    includes: impl Fn(f32, f32) -> bool,
) -> Region {
    let lens = rig.views[0].lens;
    let camera = lens.camera(pose);
    let surface = surface(rig, ground);
    Region::from_fn(lens.size, |pixel| {
        let ray = lens.ray(&camera, centre(pixel));
        let point = pose.position + ray * ((GROUND_Y - pose.position.y) / ray.y);
        surface.contains(pixel) && includes(point.x, point.z)
    })
}

fn mean(image: &Image, region: &Region) -> f32 {
    assert!(!region.is_empty(), "a mean over no pixels");
    region.iter().map(|pixel| image.at(pixel)[0]).sum::<f32>() / region.len() as f32
}

/// A region of the walked frame and the ground, by its x and z, that the
/// standing frame's region is.
type Within<'a> = (&'a Region, &'a dyn Fn(f32, f32) -> bool);

/// What a region of ground shows beside a post that stands still.
struct Standing {
    region: Region,
    /// Its mean over `STILL_FRAMES` frames once settled.
    mean: f32,
    /// How far one of those frames lies from that mean at most.
    noise: f32,
    /// Its mean with the post taken away.
    open: f32,
}

/// The frames a standing view is read over once it has settled.
const STILL_FRAMES: u32 = 16;

/// `walker`'s post standing still where `frame` of the walk has it, seen by
/// the camera at `pose`, with the pixels of `regions` (each already narrowed
/// to the ground the walked frame shows) that are ground here too.
fn standing(
    walker: Walker,
    frame: u32,
    pose: Pose,
    regions: [Within<'_>; 2],
) -> Option<[Standing; 2]> {
    let (mut still, ground, id) = walk_stage(walker, frame)?;
    still.look(pose);
    for frame in 0..POST_REST {
        still.render(frame);
    }
    let regions =
        regions.map(|(shown, includes)| shown.and(&ground_where(&still, ground, pose, includes)));
    let mut frames = Vec::new();
    for frame in POST_REST..POST_REST + STILL_FRAMES {
        still.render(frame);
        let image = still.read(DiagnosticTarget::Composite);
        frames.push([mean(&image, &regions[0]), mean(&image, &regions[1])]);
    }
    // The same view with the post taken away, settled.
    let state = InstanceState {
        visible: false,
        ..*still.scene.instance(id).unwrap()
    };
    still
        .scene
        .set_instance(&still.gpu.queue, id, state)
        .unwrap();
    for frame in 0..2 * POST_REST {
        still.render(POST_REST + STILL_FRAMES + frame);
    }
    let open = still.read(DiagnosticTarget::Composite);
    let mut index = 0;
    Some(regions.map(|region| {
        let values = frames.iter().map(|frame| frame[index]);
        let mean_value = values.clone().sum::<f32>() / STILL_FRAMES as f32;
        let noise = values.map(|v| (v - mean_value).abs()).fold(0., f32::max);
        index += 1;
        Standing {
            open: mean(&open, &region),
            region,
            mean: mean_value,
            noise,
        }
    }))
}

/// `walker`'s post stands `POST_REST` frames, walks `POST_WALK` steps and
/// stands again, under the still camera or the one that follows it, a metre
/// to its right. While screen-space indirect light composes same-frame
/// (SI-2), its fast history (`SCREEN_INDIRECT_FAST_RATE = 0.5`) takes ~1–2
/// frames to clear a vacated band behind a moving occluder or emitter, so
/// the walk's last frame is held against the post standing still at
/// `last - 1`, seen by `last`'s camera: over the ground it left at least
/// two steps before `last - 1`, to a metre behind its path (the depth the
/// search takes a surface to have, SCREEN_INDIRECT_THICKNESS), and over the
/// ground within two steps of it. Three frames after it stops, the ground
/// about it is held against the post standing at `last`.
///
/// Each is held to a share of what the post itself does to the ground about
/// it, its mark: the standing view's difference there from the same view
/// without the post, its shade or its glow. A plain accumulation of 16
/// frames, each showing the post a step on, leaves half of the shade behind
/// it and shows a third to a half less of it about a post that walks or has
/// just stopped (measured with the chart off, D-103): the ground it left is
/// held to a tenth of the mark and the ground about it to a fifth.
fn walk(walker: Walker, follow: bool, label: &str) {
    let last = POST_REST + POST_WALK;
    let Some((mut rig, ground, post)) = walk_stage(walker, 0) else {
        return;
    };
    let mut dump = Dump::new(label);
    let camera = |at: u32| {
        if follow {
            Pose::at(Vec3::new(post_at(at).x + 1., 0., 0.))
        } else {
            Pose::at(Vec3::ZERO)
        }
    };
    let step = |rig: &mut Rig, frame: u32, at: u32| {
        let state = InstanceState {
            pose: Pose::at(post_at(at)).matrix(),
            ..*rig.scene.instance(post).unwrap()
        };
        rig.scene.set_instance(&rig.gpu.queue, post, state).unwrap();
        rig.look(camera(at));
        rig.render(frame);
    };
    for frame in 0..=last {
        step(&mut rig, frame, frame);
    }
    let pose = camera(last);
    let walked = rig.read(DiagnosticTarget::Composite);
    dump.image("walked", &walked);
    let left = post_at(last - 1).x - POST_HALF.x - 2. * POST_STEP;
    let wake = |x: f32, z: f32| {
        (post_at(0).x - POST_HALF.x..left).contains(&x)
            && (POST_Z - POST_HALF.z - 1.0..POST_Z + POST_HALF.z).contains(&z)
    };
    let about = |frame: u32| {
        move |x: f32, z: f32| {
            (x - post_at(frame).x).abs() < POST_HALF.x + 2. * POST_STEP
                && (z - POST_Z).abs() < POST_HALF.z + 2. * POST_STEP
        }
    };
    let (beside, stopped) = (about(last - 1), about(last));
    let shown_wake = ground_where(&rig, ground, pose, wake);
    let shown_beside = ground_where(&rig, ground, pose, beside);
    let Some([wake_still, beside_still]) = standing(
        walker,
        last - 1,
        pose,
        [(&shown_wake, &wake), (&shown_beside, &beside)],
    ) else {
        return;
    };
    let (wake_walked, beside_walked) = (
        mean(&walked, &wake_still.region),
        mean(&walked, &beside_still.region),
    );
    // It stops: three more frames where it stands.
    for frame in last + 1..=last + 3 {
        step(&mut rig, frame, last);
    }
    let stood = rig.read(DiagnosticTarget::Composite);
    dump.image("stood", &stood);
    let shown_stopped = ground_where(&rig, ground, pose, stopped);
    let Some([stopped_still, _]) = standing(
        walker,
        last,
        pose,
        [(&shown_stopped, &stopped), (&shown_stopped, &stopped)],
    ) else {
        return;
    };
    let stopped_stood = mean(&stood, &stopped_still.region);
    let mark = (beside_still.mean - beside_still.open).abs();
    assert!(
        mark > 0.,
        "{label}: the post leaves no mark where it stands"
    );
    for (name, shown, still, share) in [
        ("left behind", wake_walked, &wake_still, 0.1),
        ("about", beside_walked, &beside_still, 0.2),
        ("stopped", stopped_stood, &stopped_still, 0.2),
    ] {
        let delta = shown - still.mean;
        println!(
            "{label}: {name}, {} pixels: shown {shown:.5}, standing {:.5} (its frames within {:.5}), without the post {:.5}: delta {delta:+.5}, {:+.3} of the mark {mark:.5}",
            still.region.len(),
            still.mean,
            still.noise,
            still.open,
            delta / mark
        );
        dump.metric(format!("{name} shown"), shown);
        dump.metric(format!("{name} standing"), still.mean);
        dump.metric(format!("{name} noise"), still.noise);
        dump.metric(format!("{name} open"), still.open);
        assert!(
            delta.abs() <= share * mark,
            "{label}, {name}: {shown} against {} standing, beyond {share} of the post's mark {mark}",
            still.mean
        );
    }
}

// Plausible defects: the accumulation keeps what a moving occluder covered
// where it no longer is, so a walking character trails dark copies of its
// legs (the history held at the cap's rate, the chart blind to a change
// that comes a step at a time), or lets go of a history so readily that
// the ground about the walker never settles. Oracle: `walk`, a tenth of
// the post's own shade on the ground it left and a fifth about it, where a
// plain accumulation leaves half and loses a third.
#[test]
fn a_walking_post_leaves_no_wake_under_a_still_camera() {
    walk(
        Walker::Shade,
        false,
        "a_walking_post_leaves_no_wake_under_a_still_camera",
    );
}

#[test]
fn a_walking_post_leaves_no_wake_under_a_camera_that_follows_it() {
    walk(
        Walker::Shade,
        true,
        "a_walking_post_leaves_no_wake_under_a_camera_that_follows_it",
    );
}

// Plausible defects: a moving emitter's light stays where it was, a smear
// of bounce behind a glowing thing that crosses a dark place, or the ground
// about it never takes its light because every frame restarts. Oracle:
// `walk` with the post glowing under a black sky and no light: the ground
// it left and the ground about it against the post standing still, to a
// tenth and a fifth of the light it gives the ground about it.
#[test]
fn a_moving_emitter_leaves_no_trail_of_light() {
    walk(
        Walker::Glow,
        false,
        "a_moving_emitter_leaves_no_trail_of_light",
    );
}

// Plausible defect: SSIL reprojects the previous frame's kept result into
// the current frame's lighting pass (SI-2 / SI-4). Any pixel uncovered by a
// moving character, limb or weapon fails the depth similarity test against
// the foreground mesh that hid it last frame and falls back to coverage = 0,
// restoring 100% unoccluded sky ambient and stamping a bright cutout
// silhouette of the moving object onto the background.
// Oracle: a diffuse floor beside a dark wall under uniform ambient light,
// crossed by a moving dark foreground bar. On frame N, the exact strip of
// floor uncovered since frame N-1 must match a standing-still reference with
// the bar at its frame-N position (within 20% of the wall's SSIL occlusion
// drop on the mean and 35% on the 95th-percentile error), never jumping to
// unoccluded ambient brightness.
#[test]
fn a_disoccluded_surface_keeps_its_ambient_coverage_with_no_bright_silhouette() {
    let Some(gpu) = gpu() else {
        return;
    };
    let setup = |bar_x: f32| {
        let mut rig = Rig::new(&gpu, WALK_VIEW, Antialiasing::Off, 0.);
        rig.views[0].settings.screen_space_indirect = ScreenSpaceIndirect::High;
        let light = &mut rig.views[0].input.hemisphere_light;
        light.sky_color = [1.; 3];
        light.ground_color = [1.; 3];
        light.intensity = 1.;
        let floor_id = rig.add_model(floor(), Pose::at(Vec3::ZERO));
        let dark_wall = model(
            vec![face(
                Vec3::new(WALL_X, 0., -1.65),
                Vec3::Z * 1.35,
                Vec3::Y * 3.,
            )],
            [0.; 3],
            [0.; 3],
        );
        let _wall_id = rig.add_model(dark_wall, Pose::at(Vec3::ZERO));
        // Thin dark vertical foreground blade (sword/limb) well in front of the
        // floor (z = -1.8 vs floor z = -3.0) so moving sideways cleanly uncovers
        // occluded floor pixels.
        let blade = model(slab(Vec3::new(0.08, 0.9, 0.04)), [0.; 3], [0.; 3]);
        let bar_id = rig.add_model(blade, Pose::at(Vec3::new(bar_x, 0., -1.8)));
        (rig, floor_id, bar_id)
    };

    let start_x = 0.22;
    let end_x = -0.10;

    // 1. Dynamic run: settle with bar at start_x, then move bar to end_x on frame 20.
    let (mut dyn_rig, floor_id, bar_id) = setup(start_x);
    for frame in 0..20 {
        dyn_rig.render(frame);
    }
    let prev_bar = surface(&dyn_rig, bar_id);
    let state = InstanceState {
        pose: Pose::at(Vec3::new(end_x, 0., -1.8)).matrix(),
        ..*dyn_rig.scene.instance(bar_id).unwrap()
    };
    dyn_rig
        .scene
        .set_instance(&dyn_rig.gpu.queue, bar_id, state)
        .unwrap();
    dyn_rig.render(20);
    let dyn_img = dyn_rig.read(DiagnosticTarget::Composite);
    let uncovered = prev_bar.and(&surface(&dyn_rig, floor_id));
    assert!(
        uncovered.len() >= 100,
        "too few uncovered floor pixels to test disocclusion: {}",
        uncovered.len()
    );

    // 2. Standing-still reference with bar at end_x (same exact geometry on frame 20).
    let (mut ref_rig, _, _) = setup(end_x);
    for frame in 0..21 {
        ref_rig.render(frame);
    }
    let ref_img = ref_rig.read(DiagnosticTarget::Composite);

    // 3. Unoccluded reference (SSIL off) to measure the true ambient occlusion drop.
    let (mut off_rig, _, _) = setup(end_x);
    off_rig.views[0].settings.screen_space_indirect = ScreenSpaceIndirect::Off;
    off_rig.render(0);
    let off_img = off_rig.read(DiagnosticTarget::Composite);

    let dyn_mean = mean(&dyn_img, &uncovered);
    let ref_mean = mean(&ref_img, &uncovered);
    let off_mean = mean(&off_img, &uncovered);
    let occlusion_drop = off_mean - ref_mean;
    assert!(
        occlusion_drop > 0.02,
        "wall did not occlude the uncovered floor strip enough to test: off {off_mean:.4}, ref {ref_mean:.4}"
    );
    let mut abs_errs: Vec<f32> = uncovered
        .iter()
        .map(|p| (dyn_img.at(p)[0] - ref_img.at(p)[0]).abs())
        .collect();
    abs_errs.sort_by(f32::total_cmp);
    let p95_err = abs_errs[(abs_errs.len() * 95) / 100];
    let mean_diff = dyn_mean - ref_mean;
    println!(
        "disoccluded strip ({} px): dyn {dyn_mean:.4}, ref {ref_mean:.4}, off {off_mean:.4}, drop {occlusion_drop:.4}, mean_diff {mean_diff:+.4} ({:+.2}x drop), p95_err {p95_err:.4} ({:.2}x drop)",
        uncovered.len(),
        mean_diff / occlusion_drop,
        p95_err / occlusion_drop
    );
    assert!(
        mean_diff.abs() <= 0.20 * occlusion_drop,
        "disoccluded strip shows bright silhouette ghost: mean {dyn_mean:.4} vs standing ref {ref_mean:.4} (unoccluded {off_mean:.4})"
    );
    assert!(
        p95_err <= 0.35 * occlusion_drop,
        "disoccluded strip p95 error {p95_err:.4} exceeds 35% of occlusion drop {occlusion_drop:.4}"
    );
}

// Plausible defect: a small intense HDR emitter flashing above a diffuse floor
// produces sparse single-texel fireflies that the mean-guided à-trous filter
// spreads into bright glowing circular dots all over the floor.
// Oracle: a diffuse floor beneath a small bright yellow HDR box that flashes on
// after 20 dark frames. Across a narrow equidistant floor annulus around the
// box (0.85..=0.95 m, where true Lambertian bounce is radially symmetric and
// smooth), the spatial peak-to-median ratio must stay bounded (`<= 2.2x` on
// the post-flash frames and `<= 1.6x` once settled) while still receiving real
// yellow bounce.
#[test]
fn a_flashing_hdr_emitter_produces_no_bright_dots_on_the_floor() {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut rig = Rig::new(&gpu, WALK_VIEW, Antialiasing::Off, 0.);
    rig.views[0].settings.screen_space_indirect = ScreenSpaceIndirect::High;
    let ground = rig.add_model(
        model(
            vec![face(
                Vec3::new(0., GROUND_Y, -5.),
                Vec3::X * 8.,
                -Vec3::Z * 8.,
            )],
            [0.5; 3],
            [0.; 3],
        ),
        Pose::at(Vec3::ZERO),
    );
    // Small bright HDR emitter floating just above the floor (like a glowing
    // enemy chest/flash).
    let emitter_pos = Vec3::new(0., GROUND_Y + 0.55, -3.6);
    let emitter = rig.add_model(
        model(cube(0.10), [0.; 3], [120., 90., 0.]),
        Pose::at(emitter_pos),
    );
    // Start hidden for 20 frames, then flash visible.
    let mut state = *rig.scene.instance(emitter).unwrap();
    state.visible = false;
    rig.scene
        .set_instance(&rig.gpu.queue, emitter, state)
        .unwrap();
    for frame in 0..20 {
        rig.render(frame);
    }
    state.visible = true;
    rig.scene
        .set_instance(&rig.gpu.queue, emitter, state)
        .unwrap();

    // Narrow floor annulus 0.85..0.95 m from the emitter's foot (in front of
    // it so the camera has an unobstructed view; true 1/(r²+h²)² falloff across
    // this band varies by only ~13% from its median, so any large max/median
    // spike comes purely from bright firefly dots).
    let pose = Pose::at(Vec3::ZERO);
    let annulus = ground_where(&rig, ground, pose, |x, z| {
        let r = ((x - emitter_pos.x).powi(2) + (z - emitter_pos.z).powi(2)).sqrt();
        (0.85..=0.95).contains(&r) && z > emitter_pos.z
    });
    assert!(annulus.len() >= 100, "annulus too small: {}", annulus.len());

    for frame in 20..40 {
        rig.render(frame);
        if frame == 21 || frame == 22 || frame == 39 {
            let img = rig.read(DiagnosticTarget::Composite);
            let mut vals: Vec<f32> = annulus.iter().map(|p| img.at(p)[0]).collect();
            vals.sort_by(f32::total_cmp);
            let median = vals[vals.len() / 2];
            let p99 = vals[(vals.len() * 99) / 100];
            let max = *vals.last().unwrap();
            let ratio = max / median.max(1e-5);
            println!(
                "flash frame {frame}: annulus median {median:.4}, p99 {p99:.4}, max {max:.4}, max/median {ratio:.2}"
            );
            assert!(
                median > 0.002,
                "frame {frame}: floor annulus received no bounce from flashing emitter ({median:.5})"
            );
            let cap = if frame == 39 { 1.6 } else { 2.2 };
            assert!(
                ratio <= cap,
                "frame {frame}: bright firefly dots on floor (max {max:.4} / median {median:.4} = {ratio:.2} > {cap})"
            );
        }
    }
}
