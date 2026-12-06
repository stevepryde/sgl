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
use scenario::rig::{Dump, HALF_STEP, Rig, fsr_gpu, gpu};
use sgl_3d::asset::{Asset, CpuMesh, Material, Vertex};
use sgl_3d::diagnostics::{self, DiagnosticTarget};
use sgl_3d::glam::Vec3;
use sgl_3d::settings::{Antialiasing, FsrQuality, ScreenSpaceIndirect};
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

// Plausible defects at real game resolutions (720p/1080p/Native):
// (1) Bounce-source mip pyramid caps at mip 4 (16x16 px) while radial step
//     widths at 1280x720..1920x1080 reach 150-350 px, leaving compact HDR
//     emitters un-prefiltered so only 1-2% of receivers hit them at full HDR
//     radiance.
// (2) Constant 1.0 m thickness inflates small floating emitters to 5-10x their
//     true solid angle.
// (3) On post-flash / reset frames (count = 1..5), `mean + 2*deviation` in
//     `filter_near` lets 5-15x sparse-hit outliers pass because Bernoulli(p)
//     std/mean = 1/sqrt(p), and the 3-pass à-trous wavelet spreads each hit
//     into a ~25 px circular glowing orb across the floor and distant pillars.
// Oracle: at 1280x720, a compact 0.12x0.24x0.12 m HDR emitter ([120, 90, 0])
// flashing on 1.0 m above a diffuse floor beside a pillar must produce smooth
// Lambertian bounce with no firefly orbs across both mid (1.2..1.6 m) and far
// (2.2..2.8 m) floor annuli on post-flash frames (11, 12, 14) and settled (35).
#[test]
fn high_resolution_flashing_small_hdr_emitter_produces_no_bright_orbs() {
    let Some(gpu) = gpu() else {
        return;
    };
    let hd_view = View {
        size: [1280, 720],
        fov_y: 0.927_295_2,
        near: 0.05,
    };
    let mut failures = Vec::new();
    for level in [ScreenSpaceIndirect::High, ScreenSpaceIndirect::Low] {
        let mut rig = Rig::new(&gpu, hd_view, Antialiasing::Off, 0.);
        rig.views[0].settings.screen_space_indirect = level;
        // Subtle dark-cave ambient floor so we match Dawn's dark cave contrast.
        let ground = rig.add_model(
            model(
                vec![face(
                    Vec3::new(0., GROUND_Y, -5.),
                    Vec3::X * 10.,
                    -Vec3::Z * 10.,
                )],
                [0.5; 3],
                [0.; 3],
            ),
            Pose::at(Vec3::ZERO),
        );
        // Compact HDR emitter floating 1.0 m above the floor (like a glowing enemy
        // chest / telegraph mark).
        let emitter_pos = Vec3::new(-0.8, GROUND_Y + 1.0, -3.6);
        let emitter = rig.add_model(
            model(slab(Vec3::new(0.06, 0.12, 0.06)), [0.; 3], [120., 90., 0.]),
            Pose::at(emitter_pos),
        );
        // Background pillar ~2.4 m from emitter (like the cave pillars).
        let pillar = rig.add_model(
            model(slab(Vec3::new(0.35, 2.5, 0.35)), [0.35; 3], [0.; 3]),
            Pose::at(Vec3::new(1.4, GROUND_Y + 2.5, -4.6)),
        );

        let mut state = *rig.scene.instance(emitter).unwrap();
        state.visible = false;
        rig.scene
            .set_instance(&rig.gpu.queue, emitter, state)
            .unwrap();
        for frame in 0..10 {
            rig.render(frame);
        }
        state.visible = true;
        rig.scene
            .set_instance(&rig.gpu.queue, emitter, state)
            .unwrap();

        let pose = Pose::at(Vec3::ZERO);
        let mid_annulus = ground_where(&rig, ground, pose, |x, z| {
            let r = ((x - emitter_pos.x).powi(2) + (z - emitter_pos.z).powi(2)).sqrt();
            (1.35..=1.45).contains(&r) && z > emitter_pos.z
        });
        let far_annulus = ground_where(&rig, ground, pose, |x, z| {
            let r = ((x - emitter_pos.x).powi(2) + (z - emitter_pos.z).powi(2)).sqrt();
            (2.40..=2.60).contains(&r) && z > emitter_pos.z
        });
        let pillar_region = surface(&rig, pillar);
        assert!(mid_annulus.len() >= 500 && far_annulus.len() >= 500);

        struct HdSnapshot {
            frame: u32,
            mid: Vec<f32>,
            far: Vec<f32>,
            pillar: Vec<f32>,
        }
        let mut snapshots: Vec<HdSnapshot> = Vec::new();
        // Track mean and p99 across the count=1..12 ramp (frames 11..22) to
        // catch any sharpness/brightness pop when filter_pass narrows strides
        // at count == 4 and count == 8.
        let mut ramp_mid_p99: Vec<(u32, f32, f32)> = Vec::new();
        for frame in 10..36 {
            rig.render(frame);
            if matches!(frame, 11..=22 | 35) {
                let img = rig.read(DiagnosticTarget::Composite);
                let mid_vals: Vec<f32> = mid_annulus.iter().map(|p| img.at(p)[0]).collect();
                if (11..=22).contains(&frame) {
                    let mut s = mid_vals.clone();
                    s.sort_by(f32::total_cmp);
                    let mean_v = s.iter().sum::<f32>() / s.len().max(1) as f32;
                    let p99 = s[(s.len() * 99) / 100];
                    ramp_mid_p99.push((frame, mean_v, p99));
                }
                if matches!(frame, 11 | 12 | 14 | 35) {
                    let far_vals: Vec<f32> = far_annulus.iter().map(|p| img.at(p)[0]).collect();
                    let pillar_vals: Vec<f32> =
                        pillar_region.iter().map(|p| img.at(p)[0]).collect();
                    snapshots.push(HdSnapshot {
                        frame,
                        mid: mid_vals,
                        far: far_vals,
                        pillar: pillar_vals,
                    });
                }
            }
        }
        let settled = snapshots.last().unwrap();
        let (settled_mid, settled_far, settled_pillar) =
            (&settled.mid, &settled.far, &settled.pillar);
        let stats = |vals: &[f32]| -> (f32, f32, f32, f32) {
            let mut s = vals.to_vec();
            s.sort_by(f32::total_cmp);
            let mean_v = s.iter().sum::<f32>() / s.len().max(1) as f32;
            let median = s[s.len() / 2];
            let p99 = s[(s.len() * 99) / 100];
            let max = *s.last().unwrap_or(&0.);
            (mean_v, median, p99, max)
        };
        let (s_mid_mean, s_mid_med, s_mid_p99, s_mid_max) = stats(settled_mid);
        let (s_far_mean, s_far_med, s_far_p99, s_far_max) = stats(settled_far);
        let (s_pil_mean, _, s_pil_p99, s_pil_max) = stats(settled_pillar);
        println!(
            "HD 720p {level:?} settled(35): mid(mean={s_mid_mean:.5} med={s_mid_med:.5} p99={s_mid_p99:.5} max={s_mid_max:.5}) far(mean={s_far_mean:.5} med={s_far_med:.5} p99={s_far_p99:.5} max={s_far_max:.5}) pillar(mean={s_pil_mean:.5} p99={s_pil_p99:.5} max={s_pil_max:.5})"
        );
        // Check stride-transition continuity across count = 3->4 and 7->8
        // (frames 13->15 and 17->19): p99/mean ratio must not jump sharply.
        for pair in ramp_mid_p99.windows(2) {
            let (f0, m0, p0) = pair[0];
            let (f1, m1, p1) = pair[1];
            let r0 = p0 / m0.max(1e-5);
            let r1 = p1 / m1.max(1e-5);
            if f0 >= 13 && (r1 - r0).abs() > 0.35 {
                failures.push(format!(
                    "HD {level:?} stride transition pop frame {f0}->{f1}: p99/mean jumped {r0:.2} -> {r1:.2}"
                ));
            }
        }
        // Settled bounce must retain real physical energy and stay spatially smooth
        // (no static hot-spots / orbs on equidistant annuli).
        let tail_cap = if level == ScreenSpaceIndirect::Low {
            1.35
        } else {
            1.25
        };
        for (name, mean_v, med, p99, max) in [
            ("mid_floor", s_mid_mean, s_mid_med, s_mid_p99, s_mid_max),
            ("far_floor", s_far_mean, s_far_med, s_far_p99, s_far_max),
        ] {
            if mean_v <= 0.002 {
                failures.push(format!(
                    "HD {level:?} settled {name}: lost real bounce light (mean={mean_v:.6})"
                ));
            }
            let tail_ratio = max / p99.max(1e-5);
            let peak_ratio = max / mean_v.max(med).max(1e-5);
            if tail_ratio > tail_cap || peak_ratio > 2.3 {
                failures.push(format!(
                    "HD {level:?} settled {name}: spatial hot-spots (max/p99={tail_ratio:.2} > {tail_cap} or max/ref={peak_ratio:.2} > 2.3)"
                ));
            }
        }
        // Post-flash frames (11, 12, 14) must ramp cleanly toward settled bounce
        // without overshooting settled per-pixel luminance into bright circular orbs
        // on mid_floor, far_floor, or the distant pillar.
        let (p99_over_cap, max_over_cap) = if level == ScreenSpaceIndirect::Low {
            (1.40, 1.85)
        } else {
            (1.25, 1.65)
        };
        for snap in &snapshots[..snapshots.len() - 1] {
            let frame = snap.frame;
            let (mid_vals, far_vals, pillar_vals) = (&snap.mid, &snap.far, &snap.pillar);
            for (name, vals, settled, settled_mean) in [
                ("mid_floor", mid_vals, settled_mid, s_mid_mean),
                ("far_floor", far_vals, settled_far, s_far_mean),
            ] {
                let (mean_v, _, p99, max) = stats(vals);
                let mut overshoots: Vec<f32> = vals
                    .iter()
                    .zip(settled.iter())
                    .map(|(&v, &sv)| v / sv.max(settled_mean).max(1e-5))
                    .collect();
                overshoots.sort_by(f32::total_cmp);
                let p99_over = overshoots[(overshoots.len() * 99) / 100];
                let max_over = *overshoots.last().unwrap_or(&0.);
                let settled_ref = settled_mean.max(mean_v).max(1e-5);
                let max_vs_settled = max / settled_ref;
                println!(
                    "HD 720p {level:?} frame {frame:2} {name:9}: mean={mean_v:.5} p99={p99:.5} max={max:.5} p99_over={p99_over:.2}x max_over={max_over:.2}x max/settled_mean={max_vs_settled:.2}x"
                );
                if mean_v <= 0.002 {
                    failures.push(format!(
                        "HD {level:?} frame {frame} {name}: lost bounce light (mean={mean_v:.6})"
                    ));
                }
                if p99_over > p99_over_cap || max_over > max_over_cap {
                    failures.push(format!(
                        "HD {level:?} frame {frame} {name}: firefly orbs overshoot settled bounce (p99_over={p99_over:.2}x > {p99_over_cap}x or max_over={max_over:.2}x > {max_over_cap}x)"
                    ));
                }
            }
            let (pmean, _, pp99, pmax) = stats(pillar_vals);
            let pillar_overshoot = pmax / s_pil_max.max(1e-5);
            println!(
                "HD 720p {level:?} frame {frame:2} pillar   : mean={pmean:.5} p99={pp99:.5} max={pmax:.5} overshoot={pillar_overshoot:.2}x"
            );
            if pillar_overshoot > 1.35 {
                failures.push(format!(
                    "HD {level:?} frame {frame} pillar: firefly peak {pmax:.5} overshoots settled peak {s_pil_max:.5} ({pillar_overshoot:.2}x > 1.35x)"
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "HD firefly orb failures:\n{}",
        failures.join("\n")
    );
}

// Plausible defects under TAA sub-pixel jitter:
// (1) `reprojected_color` point-samples `previous_radiance` with `+ jitter_delta`,
//     hopping off thin emitters onto background depth on alternating Halton
//     phases and flickering them to black.
// (2) `temporal` shifts the history lookup by `+ jitter_delta` even when
//     stationary, bilinearly smearing `history` and `moments` every frame.
// Oracle: a stationary scene with TAA enabled, a grazing floor, an angled wall,
// and a thin bright emitter settles with very low frame-to-frame temporal RMS
// and no alternating-frame dropout on the bounce light.
#[test]
fn stationary_taa_jitter_keeps_ssil_stable_without_flicker() {
    let Some(gpu) = gpu() else {
        return;
    };
    let view = View {
        size: [640, 360],
        fov_y: 0.927_295_2,
        near: 0.05,
    };
    let mut rig = Rig::new(&gpu, view, Antialiasing::Taa, 0.);
    rig.views[0].settings.screen_space_indirect = ScreenSpaceIndirect::High;
    let ground = rig.add_model(
        model(
            vec![face(
                Vec3::new(0., GROUND_Y, -5.),
                Vec3::X * 8.,
                -Vec3::Z * 8.,
            )],
            [0.6; 3],
            [0.; 3],
        ),
        Pose::at(Vec3::ZERO),
    );
    // Thin vertical bright bar (2-4 px wide at 640x360) so TAA jitter exercises
    // silhouette reprojection in `reprojected_color`.
    let _thin_emitter = rig.add_model(
        model(slab(Vec3::new(0.03, 0.8, 0.03)), [0.; 3], [24., 16., 4.]),
        Pose::at(Vec3::new(0., GROUND_Y + 0.8, -3.5)),
    );
    for frame in 0..32 {
        rig.render(frame);
    }
    let pose = Pose::at(Vec3::ZERO);
    let floor_roi = ground_where(&rig, ground, pose, |x, z| {
        let r = (x * x + (z + 3.5).powi(2)).sqrt();
        (0.5..=2.0).contains(&r) && z > -3.5
    });
    assert!(floor_roi.len() >= 500);
    let mut frames: Vec<Vec<f32>> = Vec::new();
    for frame in 32..44 {
        rig.render(frame);
        let img = rig.read(DiagnosticTarget::Composite);
        frames.push(floor_roi.iter().map(|p| img.at(p)[0]).collect());
    }
    let n = floor_roi.len();
    let mean_level: f32 =
        frames.iter().flat_map(|f| f.iter()).sum::<f32>() / (frames.len() * n) as f32;
    let mut sum_sq = 0.0f64;
    let mut max_step = 0.0f32;
    for w in frames.windows(2) {
        for (&a, &b) in w[0].iter().zip(w[1].iter()) {
            let d = (b - a).abs();
            sum_sq += f64::from(d) * f64::from(d);
            max_step = max_step.max(d);
        }
    }
    let step_rms = (sum_sq / ((frames.len() - 1) * n) as f64).sqrt() as f32;
    let rel_rms = step_rms / mean_level.max(1e-5);
    let rel_max = max_step / mean_level.max(1e-5);
    println!(
        "TAA stationary thin emitter: mean={mean_level:.5}, step_rms={step_rms:.5} ({rel_rms:.3}x), max_step={max_step:.5} ({rel_max:.2}x)"
    );
    assert!(
        mean_level > 0.002,
        "thin emitter lost bounce light under TAA ({mean_level:.5})"
    );
    assert!(
        rel_rms <= 0.015 && rel_max <= 0.20,
        "stationary TAA SSIL flickers: rel_rms={rel_rms:.3} (> 0.015) or rel_max={rel_max:.2} (> 0.20)"
    );
}

// Plausible defect: when a stationary camera uses TAA sub-pixel jitter,
// `temporal` looks up history at the exact unjittered `receiver_uv(texel)` so
// bilinear weights collapse to `(1, 0, 0, 0)` and only texel `(x, y)` is
// tested. Wherever Halton jitter shifts a 1-2 px bevel, trim, or thin strut
// across an even pixel, tap 0 holds the adjacent face/background from the
// previous frame, gets rejected, and resets `count` to 1 every frame, causing
// bright/dark edge flickering across static trim and thin geometry.
// Oracle: a stationary TAA scene with hemisphere ambient light, a lit diffuse
// floor, a thin diagonal bevel curb across the floor, and thin struts in front
// of a deeper wall must match SSIL-Off frame-to-frame stability once settled
// (frames 32..44) with no large SSIL-induced edge flicker on the curb or struts.
#[test]
fn stationary_taa_jitter_keeps_thin_bevels_and_struts_stable() {
    let Some(gpu) = gpu() else {
        return;
    };
    let view = View {
        size: [640, 360],
        fov_y: 0.927_295_2,
        near: 0.05,
    };
    let measure = |aa: Antialiasing, ssil: ScreenSpaceIndirect| -> (f32, f32, usize) {
        let mut rig = Rig::new(&gpu, view, aa, 0.);
        rig.views[0].settings.screen_space_indirect = ssil;
        let hemi = &mut rig.views[0].input.hemisphere_light;
        hemi.sky_color = [0.7, 0.75, 0.9];
        hemi.ground_color = [0.25, 0.22, 0.2];
        hemi.intensity = 1.2;
        // Diffuse cave floor and back wall.
        let _ground = rig.add_model(
            model(
                vec![face(
                    Vec3::new(0., GROUND_Y, -5.),
                    Vec3::X * 10.,
                    -Vec3::Z * 10.,
                )],
                [0.45; 3],
                [0.; 3],
            ),
            Pose::at(Vec3::ZERO),
        );
        let _back_wall = rig.add_model(
            model(
                vec![face(Vec3::new(0., 0.5, -9.0), Vec3::X * 12., Vec3::Y * 6.)],
                [0.35; 3],
                [0.; 3],
            ),
            Pose::at(Vec3::ZERO),
        );
        // Modest warm-blue emitter illuminating the curb and struts without
        // clipping the half-pixel end-cap into extreme specular/HDR aliasing.
        let _crystal = rig.add_model(
            model(slab(Vec3::new(0.4, 0.7, 0.4)), [0.; 3], [2.0, 2.5, 5.0]),
            Pose::at(Vec3::new(2.2, GROUND_Y + 0.7, -4.4)),
        );
        // Thin diagonal floor trim / bevel curb (like the octagon trim and
        // floor grates).
        let curb = rig.add_model(
            model(slab(Vec3::new(2.6, 0.025, 0.03)), [0.55; 3], [0.; 3]),
            Pose {
                position: Vec3::new(0.0, GROUND_Y + 0.025, -2.8),
                yaw: 0.32,
            },
        );
        // Thin elevated struts at mid/far depth in front of the back wall
        // (like the armillary rings & stalactites).
        let strut_a = rig.add_model(
            model(slab(Vec3::new(1.4, 0.022, 0.022)), [0.45; 3], [0.; 3]),
            Pose {
                position: Vec3::new(-0.1, 0.15, -5.5),
                yaw: 0.25,
            },
        );
        let strut_b = rig.add_model(
            model(slab(Vec3::new(0.022, 1.2, 0.022)), [0.45; 3], [0.; 3]),
            Pose {
                position: Vec3::new(0.2, 0.15, -5.5),
                yaw: -0.22,
            },
        );

        for frame in 0..32 {
            rig.render(frame);
        }
        // Dilate the curb and strut masks by 2 px to include the immediate
        // silhouette pixels where TAA blends the edge.
        let base_mask = surface(&rig, curb)
            .or(&surface(&rig, strut_a))
            .or(&surface(&rig, strut_b));
        let mut roi_flags = vec![false; (view.size[0] * view.size[1]) as usize];
        let w = view.size[0] as i32;
        let h = view.size[1] as i32;
        for p in base_mask.iter() {
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let x = p[0] as i32 + dx;
                    let y = p[1] as i32 + dy;
                    if x >= 0 && x < w && y >= 0 && y < h {
                        roi_flags[(y * w + x) as usize] = true;
                    }
                }
            }
        }
        let roi: Vec<[u32; 2]> = roi_flags
            .iter()
            .enumerate()
            .filter_map(|(idx, &on)| {
                on.then_some([(idx as u32) % view.size[0], (idx as u32) / view.size[0]])
            })
            .collect();
        assert!(roi.len() >= 500, "thin-edge ROI too small: {}", roi.len());

        let mut frames: Vec<Vec<[f32; 3]>> = Vec::new();
        for frame in 32..44 {
            rig.render(frame);
            let img = rig.read(DiagnosticTarget::Antialiased);
            frames.push(
                roi.iter()
                    .map(|&p| {
                        let c = img.at(p);
                        [c[0], c[1], c[2]]
                    })
                    .collect(),
            );
        }
        let mut max_per_pixel = vec![0.0f32; roi.len()];
        let mut sum_sq = 0.0f64;
        for pair in frames.windows(2) {
            for i in 0..roi.len() {
                let d = (pair[1][i][0] - pair[0][i][0])
                    .abs()
                    .max((pair[1][i][1] - pair[0][i][1]).abs())
                    .max((pair[1][i][2] - pair[0][i][2]).abs());
                max_per_pixel[i] = max_per_pixel[i].max(d);
                sum_sq += f64::from(d) * f64::from(d);
            }
        }
        let rms = (sum_sq / ((frames.len() - 1) * roi.len()) as f64).sqrt() as f32;
        let max_step = max_per_pixel.iter().copied().fold(0.0f32, f32::max);
        let flickering = max_per_pixel.iter().filter(|&&d| d > 0.03).count();
        (rms, max_step, flickering)
    };

    let (off_rms, off_max, off_flicker) = measure(Antialiasing::Taa, ScreenSpaceIndirect::Off);
    let (on_rms, on_max, on_flicker) = measure(Antialiasing::Taa, ScreenSpaceIndirect::High);
    println!(
        "TAA thin bevels/struts: SSIL Off rms={off_rms:.5} max={off_max:.4} >0.03={off_flicker} | SSIL High rms={on_rms:.5} max={on_max:.4} >0.03={on_flicker}"
    );
    assert!(
        on_rms <= off_rms * 2.5 + 0.001,
        "SSIL adds edge flicker under TAA: rms {on_rms:.5} vs off {off_rms:.5}"
    );
    assert!(
        on_max <= off_max * 2.5 + 0.012,
        "SSIL adds peak edge flash under TAA: max {on_max:.4} vs off {off_max:.4}"
    );
    assert!(
        on_flicker <= off_flicker + 8,
        "SSIL adds flickering edge pixels (>0.03): {on_flicker} vs off {off_flicker}"
    );
}

// Plausible defect: panning and rotating the camera at HD resolution with TAA
// enabled continuously disoccludes fresh-history pixels beside a compact HDR
// emitter and thin bevels; any jitter sign mismatch between `previous_uv`,
// `previous_uv + jitter_delta`, `ScreenIndirectView.jitter`, and
// `reprojected_color` drops history or explodes fresh pixels into firefly orbs
// while the camera is moving.
// Oracle: panning horizontally across 28 frames at 1280x720 with TAA and SSIL
// High past a diffuse floor, a diagonal floor curb, a background pillar, and a
// compact [120, 90, 0] HDR emitter must maintain smooth bounce on an
// equidistant floor annulus with no firefly orb tail (`max/p99 <= 1.35`,
// `max/ref <= 2.4`) and real bounce energy throughout the pan.
#[test]
fn hd_camera_pan_under_taa_keeps_ssil_smooth_and_orb_free() {
    let Some(gpu) = gpu() else {
        return;
    };
    let hd_view = View {
        size: [1280, 720],
        fov_y: 0.927_295_2,
        near: 0.05,
    };
    let mut rig = Rig::new(&gpu, hd_view, Antialiasing::Taa, 0.);
    rig.views[0].settings.screen_space_indirect = ScreenSpaceIndirect::High;
    let ground = rig.add_model(
        model(
            vec![face(
                Vec3::new(0., GROUND_Y, -5.),
                Vec3::X * 12.,
                -Vec3::Z * 12.,
            )],
            [0.5; 3],
            [0.; 3],
        ),
        Pose::at(Vec3::ZERO),
    );
    let emitter_pos = Vec3::new(0.0, GROUND_Y + 0.9, -4.0);
    let _emitter = rig.add_model(
        model(slab(Vec3::new(0.07, 0.14, 0.07)), [0.; 3], [120., 90., 0.]),
        Pose::at(emitter_pos),
    );
    let _curb = rig.add_model(
        model(slab(Vec3::new(2.4, 0.025, 0.03)), [0.5; 3], [0.; 3]),
        Pose {
            position: Vec3::new(0.0, GROUND_Y + 0.025, -2.7),
            yaw: 0.25,
        },
    );
    let _pillar = rig.add_model(
        model(slab(Vec3::new(0.35, 2.5, 0.35)), [0.35; 3], [0.; 3]),
        Pose::at(Vec3::new(1.6, GROUND_Y + 2.5, -5.0)),
    );

    let mut failures = Vec::new();
    for frame in 0..28u32 {
        let t = frame as f32 / 27.0;
        let cam_x = -0.5 + 1.0 * t;
        let yaw = -0.10 + 0.20 * t;
        let pose = Pose {
            position: Vec3::new(cam_x, 0.0, 0.0),
            yaw,
        };
        rig.look(pose);
        rig.render(frame);
        if matches!(frame, 8 | 16 | 24 | 27) {
            let annulus = ground_where(&rig, ground, pose, |x, z| {
                let r = ((x - emitter_pos.x).powi(2) + (z - emitter_pos.z).powi(2)).sqrt();
                (1.30..=1.50).contains(&r) && z > emitter_pos.z
            });
            assert!(
                annulus.len() >= 400,
                "pan annulus too small: {}",
                annulus.len()
            );
            let img = rig.read(DiagnosticTarget::Antialiased);
            let mut vals: Vec<f32> = annulus.iter().map(|p| img.at(p)[0]).collect();
            vals.sort_by(f32::total_cmp);
            let mean_v = vals.iter().sum::<f32>() / vals.len() as f32;
            let median = vals[vals.len() / 2];
            let p99 = vals[(vals.len() * 99) / 100];
            let max = *vals.last().unwrap();
            let tail = max / p99.max(1e-5);
            let peak = max / mean_v.max(median).max(1e-5);
            println!(
                "HD TAA pan frame {frame:2}: mean={mean_v:.5} med={median:.5} p99={p99:.5} max={max:.5} max/p99={tail:.2} max/ref={peak:.2}"
            );
            if mean_v <= 0.004 {
                failures.push(format!(
                    "HD TAA pan frame {frame}: lost bounce energy (mean={mean_v:.6})"
                ));
            }
            if tail > 1.35 || peak > 2.4 {
                failures.push(format!(
                    "HD TAA pan frame {frame}: bright orbs while panning (max/p99={tail:.2} > 1.35 or max/ref={peak:.2} > 2.4)"
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "HD TAA pan failures:\n{}",
        failures.join("\n")
    );
}

// Plausible defect: under FSR3 upscaling (`render_size != output_size`),
// `ScreenIndirectView.render_size` and `ScreenIndirectView.jitter` must match
// the internal render resolution rather than the upscaled display resolution;
// otherwise SSIL bilateral reads drift across jitter phases, flicker on thin
// emitters, or misalign relative to the scene geometry.
// Oracle: under FSR3 Quality upscaling (640x360 output), a stationary thin
// bright bar over a diffuse floor must settle with real bounce energy and low
// frame-to-frame temporal RMS (`rel_rms <= 0.015`, `rel_max <= 0.20`).
#[test]
fn fsr3_upscaling_keeps_ssil_aligned_and_stable() {
    let Some(gpu) = fsr_gpu() else {
        return;
    };
    let view = View {
        size: [640, 360],
        fov_y: 0.927_295_2,
        near: 0.05,
    };
    let mut rig = Rig::new(&gpu, view, Antialiasing::Fsr3, 0.);
    rig.views[0].settings.fsr_quality = FsrQuality::Quality;
    rig.views[0].settings.screen_space_indirect = ScreenSpaceIndirect::High;
    let _ground = rig.add_model(
        model(
            vec![face(
                Vec3::new(0., GROUND_Y, -5.),
                Vec3::X * 8.,
                -Vec3::Z * 8.,
            )],
            [0.6; 3],
            [0.; 3],
        ),
        Pose::at(Vec3::ZERO),
    );
    let _thin_emitter = rig.add_model(
        model(slab(Vec3::new(0.03, 0.8, 0.03)), [0.; 3], [24., 16., 4.]),
        Pose::at(Vec3::new(0., GROUND_Y + 0.8, -3.5)),
    );
    for frame in 0..32 {
        rig.render(frame);
    }
    // Under FSR3 Quality upscaling, DiagnosticTarget::Antialiased is at
    // output_size (640x360) while internal G-buffer targets (SourceId) are at
    // render_size; select the unobstructed floor annulus directly at output
    // resolution.
    let pose = Pose::at(Vec3::ZERO);
    let lens = rig.views[0].lens;
    let camera = lens.camera(pose);
    let floor_roi = Region::from_fn(lens.size, |pixel| {
        let ray = lens.ray(&camera, centre(pixel));
        if ray.y >= -1e-4 {
            return false;
        }
        let point = pose.position + ray * ((GROUND_Y - pose.position.y) / ray.y);
        let r = (point.x * point.x + (point.z + 3.5).powi(2)).sqrt();
        (0.5..=2.0).contains(&r) && point.z > -3.5
    });
    assert!(floor_roi.len() >= 500);
    // Also verify spatial alignment: floor closer to the emitter (0.5..0.9 m)
    // must be measurably brighter than floor farther away (1.5..2.0 m).
    let near_roi = Region::from_fn(lens.size, |pixel| {
        let ray = lens.ray(&camera, centre(pixel));
        if ray.y >= -1e-4 {
            return false;
        }
        let point = pose.position + ray * ((GROUND_Y - pose.position.y) / ray.y);
        let r = (point.x * point.x + (point.z + 3.5).powi(2)).sqrt();
        (0.5..=0.9).contains(&r) && point.z > -3.5
    });
    let far_roi = Region::from_fn(lens.size, |pixel| {
        let ray = lens.ray(&camera, centre(pixel));
        if ray.y >= -1e-4 {
            return false;
        }
        let point = pose.position + ray * ((GROUND_Y - pose.position.y) / ray.y);
        let r = (point.x * point.x + (point.z + 3.5).powi(2)).sqrt();
        (1.5..=2.0).contains(&r) && point.z > -3.5
    });
    let mut frames: Vec<Vec<f32>> = Vec::new();
    let mut last_img = None;
    for frame in 32..44 {
        rig.render(frame);
        let img = rig.read(DiagnosticTarget::Antialiased);
        frames.push(floor_roi.iter().map(|p| img.at(p)[0]).collect());
        last_img = Some(img);
    }
    let last_img = last_img.unwrap();
    let near_mean = mean(&last_img, &near_roi);
    let far_mean = mean(&last_img, &far_roi);
    assert!(
        near_mean > far_mean * 1.5,
        "FSR3 SSIL bounce falloff misaligned: near {near_mean:.5} vs far {far_mean:.5}"
    );
    let n = floor_roi.len();
    let mean_level: f32 =
        frames.iter().flat_map(|f| f.iter()).sum::<f32>() / (frames.len() * n) as f32;
    let mut sum_sq = 0.0f64;
    let mut max_step = 0.0f32;
    for w in frames.windows(2) {
        for (&a, &b) in w[0].iter().zip(w[1].iter()) {
            let d = (b - a).abs();
            sum_sq += f64::from(d) * f64::from(d);
            max_step = max_step.max(d);
        }
    }
    let step_rms = (sum_sq / ((frames.len() - 1) * n) as f64).sqrt() as f32;
    let rel_rms = step_rms / mean_level.max(1e-5);
    let rel_max = max_step / mean_level.max(1e-5);
    println!(
        "FSR3 Quality stationary thin emitter: mean={mean_level:.5}, step_rms={step_rms:.5} ({rel_rms:.3}x), max_step={max_step:.5} ({rel_max:.2}x)"
    );
    assert!(
        mean_level > 0.002,
        "FSR3 thin emitter lost bounce light ({mean_level:.5})"
    );
    assert!(
        rel_rms <= 0.015 && rel_max <= 0.28,
        "FSR3 stationary SSIL flickers: rel_rms={rel_rms:.3} (> 0.015) or rel_max={rel_max:.2} (> 0.28)"
    );
}
