//! An instance's material override (`Scene::set_instance_material_override`)
//! as its draws, its pixels, the rays that meet it and the scene's temporal
//! marks take it: observed through real edits, frames and ray hits.
use super::Scene;
use crate::asset::{Asset, CpuMesh, Vertex};
use crate::settings::{Antialiasing, Settings};
use crate::{
    AlphaMode, Backdrop, Camera, FrameInput, InstanceId, InstanceState, MaterialOverride, Mobility,
    ModelId, SceneError, TestRenderer, test_support,
};
use glam::{Mat4, Vec2, Vec3, Vec4Swizzles};

/// A square facing +Z in its model's XY plane, `half` metres from its
/// centre to each side, of one double-sided unlit material: its colour is
/// its base colour plus its emission, under any light.
fn quad(half: f32, base: [f32; 4], emissive: [f32; 3]) -> Asset {
    let mut asset = test_support::cube();
    asset.materials[0].base = base;
    asset.materials[0].emissive = emissive;
    asset.materials[0].unlit = true;
    asset.materials[0].double_sided = true;
    asset.meshes = vec![CpuMesh {
        vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .map(|(x, y)| Vertex {
                uv1: [0.; 2],
                tangent: [1., 0., 0., 1.],
                lightmap_bounds: [0., 0., 1., 1.],
                lightmap_uv: [0.; 2],
                position: [x * half, y * half, 0.],
                normal: [0., 0., 1.],
                uv: [0.; 2],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    }];
    asset
}

fn place(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    scene: &mut Scene,
    model: ModelId,
    position: Vec3,
    mobility: Mobility,
) -> InstanceId {
    let state = InstanceState {
        model,
        pose: Mat4::from_translation(position),
        visible: true,
        capture_visible: true,
    };
    scene.add_instance(device, queue, state, mobility).unwrap()
}

/// The camera at the origin looking down -Z, over a black backdrop.
fn input() -> FrameInput {
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
        eye: Vec3::ZERO,
    });
    input.backdrop = Backdrop::Color([0.; 3]);
    input
}

fn settings() -> Settings {
    Settings {
        antialiasing: Antialiasing::Off,
        bloom: crate::settings::Bloom::Off,
        atmosphere: false,
        ..Settings::default()
    }
}

/// The texel of a `size`-wide square target that `point` lands in.
fn texel(input: &FrameInput, size: u32, point: Vec3) -> usize {
    let clip = input.camera.projection * input.camera.view * point.extend(1.);
    let uv = clip.xy() / clip.w * Vec2::new(0.5, -0.5) + 0.5;
    let at = (uv * size as f32).floor();
    (at.y as u32 * size + at.x as u32) as usize
}

/// The first three channels of the binary16 texel `at`.
fn rgb(texels: &[u8], at: usize) -> [f32; 3] {
    [0, 1, 2].map(|channel| test_support::half(&texels[at * 8 + channel * 2..]))
}

fn assert_rgb(actual: [f32; 3], expected: Vec3, what: &str) {
    assert!(
        (Vec3::from(actual) - expected).abs().max_element() < 2e-3,
        "{what}: {actual:?}, expected {expected}"
    );
}

// Plausible defects (sgl#945): an override giving its instance materials or
// a draw of its own, so a hundred overridden instances are a hundred draws;
// an instance drawn with another's override, or the draw's first; the tint
// or the emission dropped, or the emission scaled by the tint. The oracle
// is the override's contract and the control frame: the camera encodes as
// many draws for the hundred instances overridden as it did for them plain,
// which is one (they are one set: one model, one material), all of them in
// the opaque pass, and each instance's pixel, of an unlit material, is its
// base colour times that instance's tint plus that instance's emission.
#[test]
fn a_hundred_overridden_instances_share_one_draw_each_in_its_own_colour() {
    const SIZE: u32 = 128;
    const BASE: f32 = 0.5;
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let mut scene = Scene::new(&device, &queue);
    let asset = quad(0.12, [BASE, BASE, BASE, 1.], [0.; 3]);
    let model = scene.add_asset(&device, &queue, asset).unwrap().model;
    let placed: Vec<(InstanceId, Vec3)> = (0..100)
        .map(|index| {
            let position = Vec3::new(
                (index % 10) as f32 * 0.4 - 1.8,
                (index / 10) as f32 * 0.4 - 1.8,
                -4.,
            );
            (
                place(gpu, &mut scene, model, position, Mobility::Static),
                position,
            )
        })
        .collect();
    let (input, settings) = (input(), settings());
    let mut renderer = TestRenderer::for_test(&device, &queue, [SIZE; 2], &settings);
    let frame = |renderer: &mut TestRenderer, scene: &mut Scene| {
        let mut frame = renderer.prepare_test_frame(&device, &queue, scene, &input, &settings);
        let fused = renderer.test_fused_supported();
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.encode_test_opaque(&device, &queue, &mut encoder, scene, &mut frame, fused);
        queue.submit([encoder.finish()]);
        scene.finish_open_frame();
        let colors = test_support::read(&device, &queue, renderer.targets().color.texture(), 8);
        (renderer.view.diagnostic_draws(), colors)
    };
    let (plain_draws, plain) = frame(&mut renderer, &mut scene);
    assert_eq!(
        (plain_draws.camera, plain_draws.blended),
        (1, 0),
        "the plain instances are one set's draw"
    );
    let over = |index: usize| MaterialOverride {
        tint: [
            (index % 10 + 1) as f32 / 10.,
            (index / 10 + 1) as f32 / 10.,
            0.5,
        ],
        alpha: 1.,
        emissive: [0., 0., (index % 4) as f32 * 0.25],
    };
    for (index, &(instance, position)) in placed.iter().enumerate() {
        let at = texel(&input, SIZE, position);
        assert_rgb(rgb(&plain, at), Vec3::splat(BASE), "a plain instance");
        scene
            .set_instance_material_override(&queue, instance, Some(over(index)))
            .unwrap();
    }
    let (draws, colors) = frame(&mut renderer, &mut scene);
    assert_eq!(draws, plain_draws, "overridden, they share the same draw");
    for (index, &(_, position)) in placed.iter().enumerate() {
        let over = over(index);
        let expected = BASE * Vec3::from(over.tint) + Vec3::from(over.emissive);
        let at = texel(&input, SIZE, position);
        assert_rgb(rgb(&colors, at), expected, &format!("instance {index}"));
    }
}

// Plausible defects (sgl#945): rays reading an instance's model's materials
// and never its override, so a faded instance still stops rays and shadows
// what is behind it, and a tinted or glowing one is plain in a reflection or
// in global illumination; the fade taken per material, so a plain sibling
// fades too; a masked mesh cut out by its base alpha alone; the fade
// threshold on the wrong side. The oracle is the override's contract and
// glTF's alpha modes: an opaque mesh of an instance whose override's alpha is
// under 0.999 is blended, which no ray stops at and which casts no shadow; a
// masked mesh is a surface where its base alpha times the override's alpha
// reaches its cutoff; and a hit's base colour is its material's times the
// tint, its emission its material's plus the override's, so an unlit hit
// shades as their sum.
//
// Six columns 2 m apart, each a ray down -Z from z = 0 through a front
// square at z = -2 to a back square at z = -4, and a shadow ray over the
// first 3 m.
#[test]
fn rays_take_an_instances_material_override() {
    const BASE: Vec3 = Vec3::new(0.8, 0.6, 0.4);
    const EMISSION: Vec3 = Vec3::new(0.1, 0., 0.);
    const MASKED_ALPHA: f32 = 0.8;
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let mut scene = Scene::new(&device, &queue);
    let base = |alpha| [BASE.x, BASE.y, BASE.z, alpha];
    let plain = quad(0.4, base(1.), EMISSION.to_array());
    let plain = scene.add_asset(&device, &queue, plain).unwrap().model;
    let mut masked = quad(0.4, base(MASKED_ALPHA), EMISSION.to_array());
    masked.materials[0].alpha = AlphaMode::Mask { cutoff: 0.5 };
    let masked = scene.add_asset(&device, &queue, masked).unwrap().model;
    let alpha = |alpha| MaterialOverride {
        alpha,
        ..MaterialOverride::default()
    };
    let lit = MaterialOverride {
        tint: [0.5, 0.25, 1.],
        alpha: 1.,
        emissive: [0., 0.3, 0.6],
    };
    let nearly = MaterialOverride {
        tint: [1., 0.5, 1.],
        alpha: 0.999,
        emissive: [0.; 3],
    };
    // Each column's front square's model and override, and its back
    // square's override.
    let columns = [
        (plain, Some(alpha(0.2)), Some(lit)),
        (plain, None, None),
        (plain, Some(nearly), None),
        (plain, Some(alpha(0.99)), None),
        (masked, Some(alpha(0.5)), None),
        (masked, Some(alpha(0.7)), None),
    ];
    for (column, &(front, front_override, back_override)) in columns.iter().enumerate() {
        let x = column as f32 * 2. - 4.;
        for (model, z, over) in [(front, -2., front_override), (plain, -4., back_override)] {
            let instance = place(
                gpu,
                &mut scene,
                model,
                Vec3::new(x, 0., z),
                Mobility::Static,
            );
            scene
                .set_instance_material_override(&queue, instance, over)
                .unwrap();
        }
    }
    let observation = r#"
@group(3) @binding(0) var<storage,read_write> output:array<vec4<f32>>;
@compute @workgroup_size(1) fn observe() {
 for (var column=0u;column<6u;column++) {
  let origin=vec3(f32(column)*2.-4.,0.,0.);
  let down=vec3(0.,0.,-1.);
  let ray=SceneRay(vec4(origin,0.),vec4(down,100.));
  let hit=scene_decode_hit(scene_trace_nearest(ray,SCENE_SIDES_AS_RASTER),origin,down);
  let unshadowed=scene_segment_visible(origin,down,0.,3.,SCENE_SIDES_SHADOW);
  output[column*4u]=vec4(select(-1.,hit.distance,hit.hit),select(0.,1.,unshadowed),0.,0.);
  if hit.hit {
   let material=scene_material(hit.material_word);
   output[column*4u+1u]=ray_base_color(hit,material);
   output[column*4u+2u]=vec4(ray_emission(hit,material),0.);
   output[column*4u+3u]=vec4(shade_ray_hit(hit,-down,SHADOW_RECEIVER_CAMERA,vec3(0.)),0.);
  }
 }
}
"#;
    let settings = settings();
    let mut renderer = TestRenderer::for_test(&device, &queue, [64; 2], &settings);
    let observed = test_support::observe_ray_hits(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input(),
        &settings,
        observation,
        24,
    );
    // Each column's nearest hit's distance and whether the shadow ray is
    // unoccluded, then the hit's tint, base alpha and added emission.
    let expected = [
        (4., true, Vec3::from(lit.tint), 1., Vec3::from(lit.emissive)),
        (2., false, Vec3::ONE, 1., Vec3::ZERO),
        (2., false, Vec3::from(nearly.tint), 0.999, Vec3::ZERO),
        (4., true, Vec3::ONE, 1., Vec3::ZERO),
        (4., true, Vec3::ONE, 1., Vec3::ZERO),
        (2., false, Vec3::ONE, MASKED_ALPHA * 0.7, Vec3::ZERO),
    ];
    for (column, (distance, unshadowed, tint, alpha, emissive)) in expected.into_iter().enumerate()
    {
        let [found, base, emission, shaded] = [0, 1, 2, 3].map(|word| observed[column * 4 + word]);
        assert!(
            (found[0] - distance).abs() < 1e-3,
            "column {column}: the nearest hit at {}, expected {distance}",
            found[0]
        );
        assert_eq!(
            found[1] == 1.,
            unshadowed,
            "column {column}: whether its first 3 m are unoccluded"
        );
        let what = format!("column {column}'s hit");
        let [r, g, b, a] = base;
        assert_rgb([r, g, b], BASE * tint, &format!("{what}'s base colour"));
        assert!((a - alpha).abs() < 2e-3, "{what}: alpha {a}, not {alpha}");
        let [r, g, b, _] = emission;
        assert_rgb(
            [r, g, b],
            EMISSION + emissive,
            &format!("{what}'s emission"),
        );
        let [r, g, b, _] = shaded;
        assert_rgb(
            [r, g, b],
            BASE * tint + EMISSION + emissive,
            &format!("{what} shaded"),
        );
    }
}

// Plausible defects (sgl#945): a faded instance left in the opaque pass,
// where it writes depth and its alpha does nothing; its tint or emission
// lost on the way to the blended pass; its plain sibling of the same model
// and material faded with it; clearing the override leaving it blended. The
// oracle is glTF's alpha coverage over what lies behind: an unlit surface
// of colour C under an override of alpha a over a background B composes to
// a C + (1 - a) B, C its base colour times the tint plus the emission, and
// writes no depth, while its sibling keeps the opaque pass and its depth,
// near / distance for this projection.
#[test]
fn a_faded_instance_blends_over_what_is_behind_it_and_writes_no_depth() {
    const SIZE: u32 = 64;
    const BASE: Vec3 = Vec3::new(1., 0.5, 0.25);
    const BEHIND: Vec3 = Vec3::new(0.2, 0.4, 0.6);
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let mut scene = Scene::new(&device, &queue);
    let asset = quad(0.4, [BASE.x, BASE.y, BASE.z, 1.], [0.; 3]);
    let model = scene.add_asset(&device, &queue, asset).unwrap().model;
    let places = [Vec3::new(-0.6, 0., -3.), Vec3::new(0.6, 0., -3.)];
    let [faded, sibling] = places.map(|at| place(gpu, &mut scene, model, at, Mobility::Moving));
    let over = MaterialOverride {
        tint: [0.5, 1., 1.],
        alpha: 0.25,
        emissive: [0., 0., 0.2],
    };
    let (input, settings) = (input(), settings());
    let mut renderer = TestRenderer::for_test(&device, &queue, [SIZE; 2], &settings);
    let beauty = crate::view::targets::target(
        &device,
        "what is behind",
        [SIZE; 2],
        crate::shading::gbuffer::COLOR,
    );
    let [at_faded, at_sibling] = places.map(|at| texel(&input, SIZE, at));
    let frame = |renderer: &mut TestRenderer, scene: &mut Scene| {
        let mut frame = renderer.prepare_test_frame(&device, &queue, scene, &input, &settings);
        let fused = renderer.test_fused_supported();
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.encode_test_opaque(&device, &queue, &mut encoder, scene, &mut frame, fused);
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &beauty,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: f64::from(BEHIND.x),
                        g: f64::from(BEHIND.y),
                        b: f64::from(BEHIND.z),
                        a: 1.,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        renderer.encode_test_transparent(&device, &queue, &mut encoder, scene, &frame, &beauty);
        queue.submit([encoder.finish()]);
        scene.finish_open_frame();
        let depths = test_support::read(&device, &queue, renderer.targets().depth.texture(), 4);
        let depth = |at: usize| f32::from_le_bytes(depths[at * 4..at * 4 + 4].try_into().unwrap());
        let colors = test_support::read(&device, &queue, beauty.texture(), 8);
        (
            renderer.view.diagnostic_draws(),
            [at_faded, at_sibling].map(depth),
            [at_faded, at_sibling].map(|at| Vec3::from(rgb(&colors, at))),
        )
    };
    let drawn = 0.1 / 3.;
    let near = |depth: f32, expected: f32| (depth - expected).abs() < 1e-5;
    scene
        .set_instance_material_override(&queue, faded, Some(over))
        .unwrap();
    let (draws, depths, colors) = frame(&mut renderer, &mut scene);
    assert_eq!((draws.camera, draws.blended), (1, 1), "one draw each");
    assert!(
        depths[0] == 0. && near(depths[1], drawn),
        "depths {depths:?}: the faded square writes none, its sibling {drawn}"
    );
    let own = BASE * Vec3::from(over.tint) + Vec3::from(over.emissive);
    let expected = over.alpha * own + (1. - over.alpha) * BEHIND;
    assert!(
        (colors[0] - expected).abs().max_element() < 2e-3,
        "the faded square over the background: {}, expected {expected}",
        colors[0]
    );
    assert!(
        (colors[1] - BEHIND).abs().max_element() < 2e-3,
        "the blended pass draws nothing of its sibling: {}",
        colors[1]
    );
    assert_eq!(
        scene.instance_material_override(sibling).unwrap(),
        None,
        "its sibling has no override"
    );
    // Cleared, it is opaque again.
    scene
        .set_instance_material_override(&queue, faded, None)
        .unwrap();
    let (draws, depths, colors) = frame(&mut renderer, &mut scene);
    assert_eq!((draws.camera, draws.blended), (1, 0), "both in one draw");
    assert!(
        near(depths[0], drawn) && near(depths[1], drawn),
        "depths {depths:?}: both write {drawn}"
    );
    assert!(
        (colors[0] - BEHIND).abs().max_element() < 2e-3,
        "the blended pass draws nothing of it: {}",
        colors[0]
    );
}

/// The instance footprints pending: stood states and stands.
fn pending(scene: &Scene) -> [usize; 2] {
    scene.footprints.pending()
}

// Plausible defects (sgl#945; the register's M-23, M-9 and S-32): an
// override edit leaving the pixels it changes unmarked, so their history
// shows the old tint or the opaque surface a fade removed; one marking the
// whole view, or every instance of the material; a repeated write or an
// edit of a hidden instance marking anything; a fade leaving a static
// instance's shadow in a local light's cache, or a tint redrawing it. The
// oracle is M-23 as this change words it: an override edit marks where the
// instance stands, its opaque and masked meshes as it now draws them; a
// fade's start also marks where its opaque meshes stood, which then mark
// their own coverage as blended surfaces do (M-11) and leave no footprint;
// its end marks where they stand; and S-32: a static edit is recorded for
// what a static instance's casters cast, which a fade changes and a tint
// does not.
#[test]
fn an_override_edit_marks_where_its_instance_stands_and_what_a_fade_uncovers() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let mut scene = Scene::new(&device, &queue);
    let model = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap()
        .model;
    let id = place(gpu, &mut scene, model, Vec3::ZERO, Mobility::Moving);
    let sibling = place(gpu, &mut scene, model, Vec3::X * 4., Mobility::Moving);
    scene.test_frame(&device, &queue);
    let tinted = MaterialOverride {
        tint: [1., 0.2, 0.2],
        ..MaterialOverride::default()
    };
    let faded = |alpha| MaterialOverride { alpha, ..tinted };
    let set = |scene: &mut Scene, id, over| {
        scene
            .set_instance_material_override(&queue, id, over)
            .unwrap();
        let pending = pending(scene);
        scene.test_frame(&device, &queue);
        pending
    };
    assert_eq!(
        set(&mut scene, id, Some(tinted)),
        [0, 1],
        "a tint marks where it stands"
    );
    assert_eq!(
        set(&mut scene, id, Some(tinted)),
        [0, 0],
        "the same override written again marks nothing"
    );
    assert_eq!(
        set(&mut scene, id, Some(faded(0.5))),
        [1, 0],
        "a fade's start marks where its opaque mesh stood; blended, it marks itself"
    );
    assert_eq!(
        set(&mut scene, id, Some(faded(0.25))),
        [0, 0],
        "faded, an edit leaves no footprint"
    );
    assert_eq!(
        set(&mut scene, id, None),
        [0, 1],
        "a fade's end marks where it stands"
    );
    assert_eq!(
        set(&mut scene, id, Some(MaterialOverride::default())),
        [0, 0],
        "an identity override is none"
    );
    assert_eq!(scene.instance_material_override(id).unwrap(), None);
    let mut state = scene.instances.get(id).unwrap().state;
    state.visible = false;
    scene.set_instance(&queue, id, state).unwrap();
    scene.test_frame(&device, &queue);
    assert_eq!(
        set(&mut scene, id, Some(tinted)),
        [0, 0],
        "a hidden instance's edit shows nothing"
    );
    assert!(!scene.rigid_objects_changed(), "nothing view-wide");
    assert_eq!(
        scene.instance_material_override(sibling).unwrap(),
        None,
        "its sibling is plain"
    );

    // A static instance's casters.
    let fixed = place(gpu, &mut scene, model, Vec3::X * 8., Mobility::Static);
    scene.test_frame(&device, &queue);
    let edits = |scene: &mut Scene, over| {
        let before = scene.static_edits.edits();
        scene
            .set_instance_material_override(&queue, fixed, over)
            .unwrap();
        scene.static_edits.edits() - before
    };
    assert_eq!(edits(&mut scene, Some(tinted)), 0, "a tint casts as before");
    assert_eq!(
        edits(&mut scene, Some(faded(0.5))),
        1,
        "a fade casts nothing"
    );
    assert_eq!(edits(&mut scene, Some(faded(0.25))), 0, "nor a deeper one");
    assert_eq!(edits(&mut scene, None), 1, "its end casts again");
    let bounds = *scene.static_edits.pending().last().unwrap();
    assert!(
        bounds[0].cmple(Vec3::new(7.5, -0.5, -0.5)).all()
            && bounds[1].cmpge(Vec3::new(8.5, 0.5, 0.5)).all(),
        "the edit's bounds {bounds:?} hold the unit cube at x = 8"
    );
}

// Plausible defects (sgl#945): a refused override taking effect in part, or
// clearing the one in place; an override lost when its instance is given
// another model, or kept by the model or the material, so the next instance
// of them has it; a removed instance's still read. The oracle is the
// setter's contract: tint and emission finite and nonnegative, alpha finite,
// else `InvalidMaterialFactors` with the instance as it was; the override is
// the instance's until cleared.
#[test]
fn an_override_is_validated_whole_and_stays_its_instances() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let gpu = (&device, &queue);
    let mut scene = Scene::new(&device, &queue);
    let add = |scene: &mut Scene| {
        scene
            .add_asset(&device, &queue, test_support::cube())
            .unwrap()
            .model
    };
    let (model, other) = (add(&mut scene), add(&mut scene));
    let id = place(gpu, &mut scene, model, Vec3::ZERO, Mobility::Moving);
    let kept = MaterialOverride {
        tint: [0.25, 0.5, 2.],
        alpha: 0.4,
        emissive: [3., 0., 0.],
    };
    scene
        .set_instance_material_override(&queue, id, Some(kept))
        .unwrap();
    for refused in [
        MaterialOverride {
            tint: [1., -0.1, 1.],
            ..kept
        },
        MaterialOverride {
            tint: [f32::INFINITY, 1., 1.],
            ..kept
        },
        MaterialOverride {
            emissive: [0., 0., -1.],
            ..kept
        },
        MaterialOverride {
            emissive: [f32::NAN, 0., 0.],
            ..kept
        },
        MaterialOverride {
            alpha: f32::NAN,
            ..kept
        },
        MaterialOverride {
            alpha: f32::INFINITY,
            ..kept
        },
    ] {
        assert!(
            matches!(
                scene.set_instance_material_override(&queue, id, Some(refused)),
                Err(SceneError::InvalidMaterialFactors)
            ),
            "{refused:?} was taken"
        );
        assert_eq!(scene.instance_material_override(id).unwrap(), Some(kept));
    }
    // An alpha outside 0..=1 is taken, and applied clamped.
    for alpha in [-2., 7.] {
        let over = MaterialOverride { alpha, ..kept };
        scene
            .set_instance_material_override(&queue, id, Some(over))
            .unwrap();
        assert_eq!(scene.instance_material_override(id).unwrap(), Some(over));
    }
    scene
        .set_instance_material_override(&queue, id, Some(kept))
        .unwrap();
    // Another model, then back: the override is the instance's.
    let mut state = scene.instances.get(id).unwrap().state;
    for model in [other, model] {
        state.model = model;
        scene.set_instance(&queue, id, state).unwrap();
        assert_eq!(scene.instance_material_override(id).unwrap(), Some(kept));
    }
    let next = place(gpu, &mut scene, model, Vec3::X * 4., Mobility::Moving);
    assert_eq!(scene.instance_material_override(next).unwrap(), None);
    scene.remove_instance(id).unwrap();
    assert!(matches!(
        scene.instance_material_override(id),
        Err(SceneError::UnknownInstance)
    ));
    assert!(matches!(
        scene.set_instance_material_override(&queue, id, Some(kept)),
        Err(SceneError::UnknownInstance)
    ));
}
