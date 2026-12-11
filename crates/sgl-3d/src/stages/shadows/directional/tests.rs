//! Which directional light casts the shadow, and what its cascades shadow,
//! observed in the lit colour of real frames.
use crate::asset::{CpuMesh, Vertex};
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{self, Settings};
use crate::view::cascades::SHADOW_PANCAKE_SIZE;
use crate::{
    Backdrop, Camera, DirectionalLight, DirectionalShadow, FrameInput, InstanceState, Mobility,
    Scene, test_support,
};
use glam::{Mat4, Vec3};

const SIZE: [u32; 2] = [32, 32];

/// A quad facing +Z at `center`, `half` metres from its centre to each side.
fn quad(center: Vec3, half: f32) -> CpuMesh {
    CpuMesh {
        vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .map(|(x, y)| Vertex {
                uv1: [0.0; 2],
                tangent: [0.; 4],
                lightmap_bounds: [0., 0., 1., 1.],
                lightmap_uv: [0.; 2],
                position: (center + Vec3::new(x, y, 0.) * half).to_array(),
                normal: [0., 0., 1.],
                uv: [0.; 2],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    }
}

/// Two cascades out to 10 m.
fn two_cascades() -> DirectionalShadow {
    DirectionalShadow {
        distance: 10.,
        cascades: 2,
    }
}

/// An occluder's place on the receivers' axis, toward a light shining along
/// -Z, 10 m beyond the cascades' pancake: every cascade clamps it to its near
/// plane.
fn beyond_the_pancake() -> Vec3 {
    Vec3::new(0., 0., SHADOW_PANCAKE_SIZE + 10.)
}

/// A light shining along -Z onto the receiver, red or green, with or without
/// a shadow.
fn light(red: bool, shadow: bool) -> Option<DirectionalLight> {
    Some(DirectionalLight {
        direction: Vec3::NEG_Z,
        color: if red { [1., 0., 0.] } else { [0., 1., 0.] },
        illuminance: 1.,
        shadow: shadow.then_some(two_cascades()),
        ..Default::default()
    })
}

// Plausible defects: the shadow goes to a fixed slot rather than the first
// light that has one, to every such light, or to none; a light without one
// is shadowed; a light that is off (zero illuminance, or a direction that does
// not normalise) takes it. The oracle is geometric: an occluder the camera
// does not see covers the receiver from the light, so a shadowed light adds
// nothing there and an unshadowed one lights it. A red and a green light tell
// the slots apart.
#[test]
fn the_first_directional_light_that_casts_takes_the_shadow() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut place = |center, half, visible| {
        let mut asset = test_support::cube();
        asset.meshes = vec![quad(center, half)];
        asset.materials[0].base = [0.8, 0.8, 0.8, 1.];
        asset.materials[0].double_sided = true;
        let model = scene.add_asset(&device, &queue, asset).unwrap().model;
        let state = InstanceState {
            model,
            pose: Mat4::IDENTITY,
            visible,
            capture_visible: true,
        };
        scene
            .add_instance(&device, &queue, state, Mobility::Static)
            .unwrap();
    };
    place(Vec3::new(0., 0., -3.), 1., true);
    // Between the light and the receiver, seen only by the light.
    place(Vec3::new(0., 0., -2.), 1.5, false);
    let camera = Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
        eye: Vec3::ZERO,
    };
    let mut input = FrameInput::new(camera);
    input.backdrop = Backdrop::Color([0.; 3]);
    input.baked_lighting = false;
    let settings = Settings {
        antialiasing: settings::Antialiasing::Off,
        bloom: settings::Bloom::Off,
        atmosphere: false,
        ..Settings::default()
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let output = crate::view::targets::target(
        &device,
        "directional shadow output",
        SIZE,
        crate::shading::gbuffer::COLOR,
    );
    let center = ((SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) * 8) as usize;
    // The lit colour's red and green at the receiver's centre.
    let mut observe = |lights| -> [f32; 2] {
        input.directional_lights = lights;
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            &mut scene,
            &input,
            &settings,
            &output,
            None,
        );
        queue.submit([encoder.finish()]);
        renderer.finish_frame(&mut scene);
        let color = test_support::read(&device, &queue, renderer.targets().color.texture(), 8);
        [0, 2].map(|channel| test_support::half(&color[center + channel..]))
    };
    let dark = observe([None; 2]);
    let lit = |now: f32, before: f32| now > before + 0.01;
    let same = |now: f32, before: f32| (now - before).abs() < 0.001;

    // An unshadowed light reaches the receiver.
    let both_open = observe([light(true, false), light(false, false)]);
    assert!(
        lit(both_open[0], dark[0]) && lit(both_open[1], dark[1]),
        "{both_open:?} against {dark:?}"
    );
    // The second light has a shadow: it alone is shadowed.
    let second = observe([light(true, false), light(false, true)]);
    assert!(
        same(second[0], both_open[0]) && same(second[1], dark[1]),
        "{second:?}: only the green light should be shadowed"
    );
    // Both have one: the first casts it, the second stays unshadowed.
    let first = observe([light(true, true), light(false, true)]);
    assert!(
        same(first[0], dark[0]) && same(first[1], both_open[1]),
        "{first:?}: only the red light should be shadowed"
    );
    // A light that is off casts nothing: the next one with a shadow casts it.
    for off in [
        DirectionalLight {
            illuminance: 0.,
            ..light(true, true).unwrap()
        },
        DirectionalLight {
            direction: Vec3::ZERO,
            ..light(true, true).unwrap()
        },
        DirectionalLight {
            direction: Vec3::NAN,
            ..light(true, true).unwrap()
        },
    ] {
        let after_off = observe([Some(off), light(false, true)]);
        assert!(
            same(after_off[0], dark[0]) && same(after_off[1], dark[1]),
            "{after_off:?}: {off:?} is no light, and the green light should be shadowed"
        );
    }
}

/// A quad facing +Y at `center`, `half` metres from its centre to each side.
fn floor(center: Vec3, half: f32) -> CpuMesh {
    let mut mesh = quad(Vec3::ZERO, half);
    for vertex in &mut mesh.vertices {
        let [x, y, _] = vertex.position;
        vertex.position = (center + Vec3::new(x, 0., -y)).to_array();
        vertex.normal = [0., 1., 0.];
    }
    mesh
}

/// A renderer and an empty scene of white single-sided quads, lit only by
/// the frame's directional lights.
struct Fixture {
    device: wgpu::Device,
    queue: wgpu::Queue,
    scene: Scene,
    renderer: TestRenderer,
    settings: Settings,
    size: [u32; 2],
}

impl Fixture {
    fn new(device: (wgpu::Device, wgpu::Queue), size: [u32; 2]) -> Self {
        Self::with_settings(
            device,
            size,
            Settings {
                antialiasing: settings::Antialiasing::Off,
                bloom: settings::Bloom::Off,
                atmosphere: false,
                ..Settings::default()
            },
        )
    }

    fn with_settings(
        (device, queue): (wgpu::Device, wgpu::Queue),
        size: [u32; 2],
        settings: Settings,
    ) -> Self {
        let renderer = TestRenderer::for_test(&device, &queue, size, &settings);
        let scene = Scene::new(&device, &queue);
        Self {
            device,
            queue,
            scene,
            renderer,
            settings,
            size,
        }
    }

    /// Adds `mesh` as a static instance the camera sees when `visible`; the
    /// light always does.
    fn place(&mut self, mesh: CpuMesh, visible: bool) -> crate::InstanceId {
        self.place_asset(Self::white(mesh), visible)
    }

    /// `mesh` with a white single-sided material.
    fn white(mesh: CpuMesh) -> crate::asset::Asset {
        let mut asset = test_support::cube();
        asset.meshes = vec![mesh];
        asset.materials[0].base = [0.8, 0.8, 0.8, 1.];
        asset.materials[0].metallic = 0.;
        asset.materials[0].double_sided = false;
        asset
    }

    /// Adds `asset` as a static instance the camera sees when `visible`; the
    /// light always does.
    fn place_asset(&mut self, asset: crate::asset::Asset, visible: bool) -> crate::InstanceId {
        let (device, queue) = (&self.device, &self.queue);
        let model = self.scene.add_asset(device, queue, asset).unwrap().model;
        let state = InstanceState {
            model,
            pose: Mat4::IDENTITY,
            visible,
            capture_visible: true,
        };
        self.scene
            .add_instance(device, queue, state, Mobility::Static)
            .unwrap()
    }

    /// Whether the light sees `instance`.
    fn cast(&mut self, instance: crate::InstanceId, casts: bool) {
        let mut state = *self.scene.instance(instance).unwrap();
        state.capture_visible = casts;
        self.scene
            .set_instance(&self.queue, instance, state)
            .unwrap();
    }

    /// The lit colour's red at each of `pixels` in a frame of `input`.
    fn observe(&mut self, input: &FrameInput, pixels: &[[u32; 2]]) -> Vec<f32> {
        let (device, queue) = (&self.device, &self.queue);
        let output = crate::view::targets::target(
            device,
            "shadow output",
            self.size,
            crate::shading::gbuffer::COLOR,
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        self.renderer.render(
            device,
            queue,
            &mut encoder,
            &mut self.scene,
            input,
            &self.settings,
            &output,
            None,
        );
        queue.submit([encoder.finish()]);
        self.renderer.finish_frame(&mut self.scene);
        let color = test_support::read(device, queue, self.renderer.targets().color.texture(), 8);
        pixels
            .iter()
            .map(|&[x, y]| test_support::half(&color[((y * self.size[0] + x) * 8) as usize..]))
            .collect()
    }
}

/// A frame from the origin looking along -Z, lit only by `light`.
fn frame(light: DirectionalLight) -> FrameInput {
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
        eye: Vec3::ZERO,
    });
    input.backdrop = Backdrop::Color([0.; 3]);
    input.baked_lighting = false;
    input.directional_lights[0] = Some(light);
    input
}

// Plausible defects: a cascade's casters culled against its near plane, or
// clipped there by the rasterizer, so that a caster between the light and
// the part of the view the cascade covers casts nothing into it. Bevy draws
// directional casters with unclipped depth, emulated in the shader where
// the device lacks DEPTH_CLIP_CONTROL, and culls them without the near
// plane. The oracle is geometric: the light shines along the camera's view
// onto a receiver ahead, and an occluder behind the camera, beyond the
// cascades' pancake toward the light, covers it from the light.
#[test]
fn casters_between_the_light_and_a_cascade_cast_into_it() {
    for (label, without) in [
        ("unclipped depth", wgpu::Features::empty()),
        (
            "emulated unclipped depth",
            wgpu::Features::DEPTH_CLIP_CONTROL,
        ),
    ] {
        let Some(device) = test_support::device_without(without) else {
            return;
        };
        let native = device
            .0
            .features()
            .contains(wgpu::Features::DEPTH_CLIP_CONTROL);
        if native != without.is_empty() {
            eprintln!("skipping {label}: the adapter has no DEPTH_CLIP_CONTROL");
            continue;
        }
        let mut fixture = Fixture::new(device, SIZE);
        fixture.place(quad(Vec3::new(0., 0., -5.), 1.), true);
        let occluder = fixture.place(quad(beyond_the_pancake(), 1.5), false);
        let input = frame(DirectionalLight {
            direction: Vec3::NEG_Z,
            color: [1.; 3],
            illuminance: 1.,
            shadow: Some(two_cascades()),
            ..Default::default()
        });
        let center = [[SIZE[0] / 2, SIZE[1] / 2]];
        let shadowed = fixture.observe(&input, &center)[0];
        fixture.cast(occluder, false);
        let lit = fixture.observe(&input, &center)[0];
        assert!(
            lit > 0.05 && shadowed < 0.01 * lit,
            "{label}: the receiver is {shadowed} with the occluder and {lit} without"
        );
    }
}

// Plausible defects: a masked material's casters drawn whole (no discard),
// discarding other texels than the material cuts out (UV, vertex colour or
// cutoff taken wrongly), or the masked casters' unclipped depth missing. The
// oracle is geometric: the light shines along the camera's view, and an
// occluder the camera does not see, beyond the cascades' pancake toward the
// light, its base map cut out over its left half, covers the receiver. Behind its cut-out half the receiver is as lit as it
// is without the occluder; behind its opaque half it is dark.
#[test]
fn masked_casters_shadow_with_their_opaque_texels_only() {
    for (label, without) in [
        ("unclipped depth", wgpu::Features::empty()),
        (
            "emulated unclipped depth",
            wgpu::Features::DEPTH_CLIP_CONTROL,
        ),
    ] {
        let Some(device) = test_support::device_without(without) else {
            return;
        };
        let native = device
            .0
            .features()
            .contains(wgpu::Features::DEPTH_CLIP_CONTROL);
        if native != without.is_empty() {
            eprintln!("skipping {label}: the adapter has no DEPTH_CLIP_CONTROL");
            continue;
        }
        let mut fixture = Fixture::new(device, SIZE);
        fixture.place(quad(Vec3::new(0., 0., -5.), 2.), true);
        // The occluder's U runs along +X: its left half is cut out.
        let mut occluder = quad(beyond_the_pancake(), 1.5);
        for (vertex, uv) in
            occluder
                .vertices
                .iter_mut()
                .zip([[0., 1.], [1., 1.], [1., 0.], [0., 0.]])
        {
            vertex.uv = uv;
        }
        let occluder =
            fixture.place_asset(test_support::masked(Fixture::white(occluder), 0.5), false);
        let input = frame(DirectionalLight {
            direction: Vec3::NEG_Z,
            color: [1.; 3],
            illuminance: 1.,
            shadow: Some(two_cascades()),
            ..Default::default()
        });
        // The receiver at x = -0.6 and +0.6 m, behind U = 0.3 and 0.7.
        let pixels = [[12, SIZE[1] / 2], [19, SIZE[1] / 2]];
        let masked = fixture.observe(&input, &pixels);
        fixture.cast(occluder, false);
        let lit = fixture.observe(&input, &pixels);
        assert!(
            lit[0] > 0.05 && (masked[0] - lit[0]).abs() < 0.01 * lit[0],
            "{label}: behind the cut-out half the receiver is {} with the occluder and {} without",
            masked[0],
            lit[0]
        );
        assert!(
            lit[1] > 0.05 && masked[1] < 0.01 * lit[1],
            "{label}: behind the opaque half the receiver is {} with the occluder and {} without",
            masked[1],
            lit[1]
        );
    }
}

// Plausible defects: a cascade not drawn, drawn into or sampled from another
// layer, taken for the wrong view depths, or a shadow beyond its distance.
// The oracle is geometric: receivers facing the camera along the light at
// depths in each cascade, each covered from the light by a smaller occluder
// the camera does not see, are dark where covered and lit without the
// occluders, except one beyond the shadow distance, which stays lit.
#[test]
fn every_cascade_shadows_its_part_of_the_view() {
    let Some(device) = test_support::device() else {
        return;
    };
    const SIZE: [u32; 2] = [64, 64];
    let mut fixture = Fixture::new(device, SIZE);
    let shadow = DirectionalShadow {
        distance: 200.,
        cascades: 4,
    };
    let input = frame(DirectionalLight {
        direction: Vec3::NEG_Z,
        color: [1.; 3],
        illuminance: 1.,
        shadow: Some(shadow),
        ..Default::default()
    });
    // Depths in cascades 0 to 3 (bounds 20, 40, 100 and 200 m) and beyond the
    // distance, each at its own place across the view.
    let receivers = [
        (3., -0.35),
        (25., -0.15),
        (70., 0.05),
        (160., 0.25),
        (230., 0.42),
    ];
    let tan = 0.5f32.tan();
    let mut pixels = Vec::new();
    let mut occluders = Vec::new();
    for (depth, across) in receivers {
        fixture.place(
            quad(Vec3::new(across * depth, 0., -depth), 0.06 * depth),
            true,
        );
        let occluder = quad(Vec3::new(across * depth, 0., -0.85 * depth), 0.03 * depth);
        occluders.push(fixture.place(occluder, false));
        let x = (across / tan * 0.5 + 0.5) * SIZE[0] as f32;
        pixels.push([x as u32, SIZE[1] / 2]);
    }
    let shadowed = fixture.observe(&input, &pixels);
    for occluder in occluders {
        fixture.cast(occluder, false);
    }
    let lit = fixture.observe(&input, &pixels);
    for (index, (depth, _)) in receivers.iter().enumerate() {
        let (shadowed, lit) = (shadowed[index], lit[index]);
        assert!(lit > 0.05, "the receiver {depth} m away is unlit: {lit}");
        if *depth < shadow.distance {
            assert!(
                shadowed < 0.01 * lit,
                "the receiver {depth} m away is {shadowed} with its occluder and {lit} without"
            );
        } else {
            assert!(
                (shadowed - lit).abs() < 0.001 * lit,
                "the receiver beyond the shadow distance is shadowed: {shadowed} against {lit}"
            );
        }
    }
}

// Plausible defect: a change of shadow quality that leaves lit group 0
// binding the old cascades. The oracle is geometric, as above: on the first
// frame at each quality, the receiver is dark while an occluder the camera
// does not see covers it from the light, and as lit as without it while it
// casts nothing; the occluder comes and goes with each change, so cascades
// kept from the last quality show it where it no longer is.
#[test]
fn cascades_follow_a_change_of_shadow_quality() {
    let Some(device) = test_support::device() else {
        return;
    };
    let mut fixture = Fixture::new(device, SIZE);
    fixture.place(quad(Vec3::new(0., 0., -5.), 1.), true);
    let occluder = fixture.place(quad(Vec3::new(0., 0., -4.), 0.5), false);
    let input = frame(DirectionalLight {
        direction: Vec3::NEG_Z,
        color: [1.; 3],
        illuminance: 1.,
        shadow: Some(two_cascades()),
        ..Default::default()
    });
    let center = [[SIZE[0] / 2, SIZE[1] / 2]];
    fixture.cast(occluder, false);
    let lit = fixture.observe(&input, &center)[0];
    assert!(lit > 0.05, "the receiver is unlit: {lit}");
    for (quality, casts) in [
        (settings::ShadowQuality::Low, true),
        (settings::ShadowQuality::High, false),
        (settings::ShadowQuality::Low, false),
        (settings::ShadowQuality::High, true),
    ] {
        fixture.settings.shadow_quality = quality;
        fixture.cast(occluder, casts);
        let seen = fixture.observe(&input, &center)[0];
        if casts {
            assert!(
                seen < 0.01 * lit,
                "{quality:?}: the receiver is {seen} behind the occluder and {lit} without"
            );
        } else {
            assert!(
                (seen - lit).abs() < 0.01 * lit,
                "{quality:?}: the receiver is {seen} without the occluder, {lit} before"
            );
        }
    }
}

// Ray hits have no camera depth, so they take the first cascade whose map
// holds them. Plausible defects: a hit takes the cascade of its camera view
// depth, which may not hold it (a hit behind the camera has negative depth
// and the nearest cascade lies ahead), and is left unshadowed. The oracle is
// geometric: an occluder above a point 10 m behind the camera, beyond the
// map of cascade 0 (which reaches about 6 m behind), covers it from a light
// shining down, observed through the shading function ray hits call.
#[test]
fn ray_hits_take_the_cascade_that_holds_them() {
    let Some(device) = test_support::device() else {
        return;
    };
    let mut fixture = Fixture::new(device, SIZE);
    let occluder = fixture.place(floor(Vec3::new(0., 3., 10.), 1.), false);
    let input = frame(DirectionalLight {
        direction: Vec3::NEG_Y,
        color: [1.; 3],
        illuminance: 1.,
        shadow: Some(DirectionalShadow {
            distance: 200.,
            cascades: 4,
        }),
        ..Default::default()
    });
    let observe = |fixture: &mut Fixture| -> [f32; 2] {
        let (device, queue) = (&fixture.device, &fixture.queue);
        let prepared = fixture.renderer.prepare_test_frame(
            device,
            queue,
            &mut fixture.scene,
            &input,
            &fixture.settings,
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        fixture.renderer.encode_test_shadows(
            device,
            queue,
            &mut encoder,
            &fixture.scene,
            &prepared,
            None,
        );
        queue.submit([encoder.finish()]);
        let observed = observe_shadow(
            device,
            queue,
            &fixture.renderer,
            &fixture.scene,
            // The point behind the camera as a ray hit and, for contrast, as
            // the camera's surface.
            "output[0]=vec4(directional_shadow_visibility(0u,vec3(0.,0.,10.),vec3(0.,1.,0.),vec2(0.),SHADOW_RECEIVER_CAPTURE),\
             directional_shadow_visibility(0u,vec3(0.,0.,10.),vec3(0.,1.,0.),vec2(0.),SHADOW_RECEIVER_CAMERA),0.,0.);",
        );
        fixture.scene.finish_open_frame();
        [observed[0], observed[1]]
    };
    let [hit, camera] = observe(&mut fixture);
    fixture.cast(occluder, false);
    let [open, _] = observe(&mut fixture);
    assert!(
        hit < 0.01 && open > 0.99,
        "a hit behind the camera is {hit} under the occluder and {open} without"
    );
    // The camera's selection by view depth does not hold this point.
    assert!(camera > 0.99, "{camera}");
}

// A cascade's map records a caster up to the shadow's pancake toward the
// light beyond its slice at the caster's own depth (Godot's pancake), so
// the metres between a point and its occluder can be read from the map.
// Plausible defects: the near plane left on the slice, so such a caster is
// clamped to it and the occluder reads as the near plane; the margin moved
// away from the light; the depth scale not following the wider range. The
// oracle is geometric: under a light shining straight down, a floor the
// camera does not see, above the top of the nearest cascades' slices
// (cascade 0 tops out about 11 m up), lies exactly as far above each
// point as its height difference.
#[test]
fn casters_within_the_pancake_keep_their_own_depth() {
    let Some(device) = test_support::device() else {
        return;
    };
    let mut fixture = Fixture::new(device, SIZE);
    const HEIGHT: f32 = 12.;
    fixture.place(floor(Vec3::new(0., HEIGHT, -110.), 120.), false);
    let input = frame(DirectionalLight {
        direction: Vec3::NEG_Y,
        color: [1.; 3],
        illuminance: 1.,
        shadow: Some(DirectionalShadow {
            distance: 200.,
            cascades: 4,
        }),
        ..Default::default()
    });
    // (view depth, height): points in cascades 0, 0, 1 and 2, in view.
    let points = [(0.3, 0.), (3., 1.), (30., 5.), (60., 0.)];
    let (device, queue) = (&fixture.device, &fixture.queue);
    let prepared = fixture.renderer.prepare_test_frame(
        device,
        queue,
        &mut fixture.scene,
        &input,
        &fixture.settings,
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    fixture.renderer.encode_test_shadows(
        device,
        queue,
        &mut encoder,
        &fixture.scene,
        &prepared,
        None,
    );
    queue.submit([encoder.finish()]);
    let positions = points
        .iter()
        .map(|(depth, height)| format!("vec3(0.,{height:?},{:?})", -depth))
        .collect::<Vec<_>>()
        .join(",");
    // The metres from each point to the occluder its cascade's map records
    // over it: the depth difference over the projection's depth per metre.
    let statement = format!(
        "var points=array<vec3<f32>,4>({positions});\n\
         var metres=vec4(0.);\n\
         for(var i=0;i<4;i++) {{\n\
          let point=points[i];\n\
          let cascade=get_cascade_index((view.view*vec4(point,1.)).z);\n\
          let local=world_to_directional_light_local(cascade,vec4(point,1.));\n\
          let texel=vec2<i32>(local.xy*vec2<f32>(textureDimensions(directional_shadow_map)));\n\
          let occluder=textureLoad(directional_shadow_map,texel,i32(cascade),0);\n\
          let clip=frame.shadow_cascades[cascade].clip_from_world;\n\
          metres[i]=(occluder-local.z)/length(vec3(clip[0].z,clip[1].z,clip[2].z));\n\
         }}\n\
         output[0]=metres;"
    );
    let metres = observe_shadow(device, queue, &fixture.renderer, &fixture.scene, &statement);
    fixture.scene.finish_open_frame();
    for ((depth, height), metres) in points.into_iter().zip(metres) {
        let expected = HEIGHT - height;
        assert!(
            (metres - expected).abs() < 0.01,
            "the floor reads {metres} m above the point {depth} m away, not {expected}"
        );
    }
}

/// The share of the shadowed directional light that reaches each of
/// `points` in the fog (`SHADOW_RECEIVER_MEDIUM`), in a frame of `input`.
fn medium_light(fixture: &mut Fixture, input: &FrameInput, points: &[Vec3]) -> Vec<f32> {
    let (device, queue) = (&fixture.device, &fixture.queue);
    let prepared = fixture.renderer.prepare_test_frame(
        device,
        queue,
        &mut fixture.scene,
        input,
        &fixture.settings,
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    fixture.renderer.encode_test_shadows(
        device,
        queue,
        &mut encoder,
        &fixture.scene,
        &prepared,
        None,
    );
    queue.submit([encoder.finish()]);
    let observed = points
        .chunks(4)
        .flat_map(|chunk| {
            let mut calls = chunk
                .iter()
                .map(|point| {
                    format!(
                        "directional_shadow_visibility(0u,vec3({:?},{:?},{:?}),vec3(0.),vec2(0.),SHADOW_RECEIVER_MEDIUM)",
                        point.x, point.y, point.z
                    )
                })
                .collect::<Vec<_>>();
            calls.resize(4, "0.".into());
            observe_shadow(
                device,
                queue,
                &fixture.renderer,
                &fixture.scene,
                &format!("output[0]=vec4({});", calls.join(",")),
            )
            .into_iter()
            .take(chunk.len())
        })
        .collect();
    fixture.scene.finish_open_frame();
    observed
}

// The fog takes Godot's fog tap: the light fades by exp(-INV_FOG_FADE * the
// metres a point lies behind its occluder), INV_FOG_FADE being 10.
// Plausible defects: the depth difference taken the wrong way round, scaled
// by the cascade's depth per metre instead of its metres per unit of depth,
// or offset toward the light as a surface's is; a cascade or layer that does
// not hold the point; a shadow beyond the shadow distance. The oracle is
// that formula over the geometry: a light shining straight down onto a
// floor the camera does not see, and points in each cascade's part of the
// view a known distance below or above it.
#[test]
fn the_fog_fades_the_light_by_the_metres_behind_its_occluder() {
    let Some(device) = test_support::device() else {
        return;
    };
    let mut fixture = Fixture::new(device, SIZE);
    const HEIGHT: f32 = 1.;
    fixture.place(floor(Vec3::new(0., HEIGHT, -110.), 120.), false);
    let shadow = DirectionalShadow {
        distance: 200.,
        cascades: 4,
    };
    let input = frame(DirectionalLight {
        direction: Vec3::NEG_Y,
        color: [1.; 3],
        illuminance: 1.,
        shadow: Some(shadow),
        ..Default::default()
    });
    // (view depth, metres below the floor): points in cascades 0 to 3
    // (bounds 20, 40, 100 and 200 m), one above the floor and one beyond the
    // shadow distance.
    let points = [
        (3., 0.02),
        (30., 0.05),
        (70., 0.1),
        (150., 0.2),
        (30., -0.05),
        (220., 0.2),
    ];
    let positions: Vec<Vec3> = points
        .iter()
        .map(|&(depth, below)| Vec3::new(0., HEIGHT - below, -depth))
        .collect();
    let observed = medium_light(&mut fixture, &input, &positions);
    for ((depth, below), observed) in points.into_iter().zip(observed) {
        let expected = if depth < shadow.distance && below > 0. {
            (-10. * below).exp()
        } else {
            1.
        };
        assert!(
            (observed - expected).abs() < 2e-3,
            "a point {depth} m away and {below} m below the floor receives {observed} of the light, not {expected}"
        );
    }
}

// The fog's fade is measured from a caster within the cascade's pancake,
// not from the cascade's near plane (#67). Plausible defects: the cascade
// fitted tightly to its slice, so a caster toward the light from it is
// recorded at the near plane, the fog just behind that plane receives most
// of the light however far the caster is, and a point between the plane and
// the caster is unshadowed. The oracle is Godot's fade over the geometry:
// light shining straight down onto a floor 5 m above the top of cascade 0's
// slice (about 8.2 m up at the default shadow's 15.09 m first far bound)
// reaches points in cascade 0 as exp(-10 x their metres below the floor),
// essentially none at the top of the view; and a floor 20 m up, with the
// sun behind and above the camera, leaves none in the fog just in front of
// the camera.
#[test]
fn the_fog_fades_from_casters_within_the_pancake() {
    let Some(device) = test_support::device() else {
        return;
    };
    let shadow = DirectionalShadow::default();
    let light = |direction| DirectionalLight {
        direction,
        color: [1.; 3],
        illuminance: 1.,
        shadow: Some(shadow),
        ..Default::default()
    };
    let tan = 0.5f32.tan();
    // Godot's first split of the default shadow seen from a 0.1 m near
    // plane: 0.1 m + 0.1 x 149.9 m.
    let top = 15.09 * tan;

    let mut fixture = Fixture::new(device, SIZE);
    let height = top + 5.;
    fixture.place(floor(Vec3::new(0., height, -110.), 120.), false);
    // (view depth, metres below the floor): two points of cascade 0 above
    // the view, just below the floor, and one at the top of the view near
    // the cascade's far bound.
    let points = [(3., 0.05), (3., 0.1), (15., height - 15. * tan + 0.01)];
    let positions: Vec<Vec3> = points
        .iter()
        .map(|&(depth, below)| Vec3::new(0., height - below, -depth))
        .collect();
    let observed = medium_light(&mut fixture, &frame(light(Vec3::NEG_Y)), &positions);
    for ((depth, below), observed) in points.into_iter().zip(observed) {
        let expected = (-10. * below).exp();
        assert!(
            (observed - expected).abs() < 2e-3,
            "a point {depth} m away and {below} m below a floor 5 m above cascade 0 receives {observed} of the light, not {expected}"
        );
    }

    let Some(device) = test_support::device() else {
        return;
    };
    let mut fixture = Fixture::new(device, SIZE);
    fixture.place(floor(Vec3::new(0., 20., 0.), 60.), false);
    let depths = [0.15, 0.2, 0.3, 0.5];
    let positions: Vec<Vec3> = depths
        .iter()
        .map(|&depth| Vec3::new(0., 0., -depth))
        .collect();
    let observed = medium_light(
        &mut fixture,
        &frame(light(Vec3::new(0., -1., -1.))),
        &positions,
    );
    for (depth, observed) in depths.into_iter().zip(observed) {
        assert!(
            observed < 1e-3,
            "the fog {depth} m in front of the camera, under a floor 20 m up, receives {observed} of the light"
        );
    }
}

/// Runs `statement` in a compute shader over the shading library with the
/// camera's lit group 0, and returns the `vec4` it writes to `output[0]`.
fn observe_shadow(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &TestRenderer,
    scene: &Scene,
    statement: &str,
) -> [f32; 4] {
    let source = format!(
        "{}\n@group(3) @binding(0) var<storage,read_write> output:array<vec4<f32>>;\n\
         @compute @workgroup_size(1) fn observe() {{\n {statement}\n}}\n",
        crate::shading::lit_compute_library()
    );
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("shadow observation"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("shadow observation"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("shadow observation"),
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow observation"),
                bind_group_layouts: &[
                    Some(renderer.test_lit_layout()),
                    Some(scene.scene_layout()),
                    None,
                    Some(&layout),
                ],
                immediate_size: 0,
            }),
        ),
        module: &shader,
        entry_point: Some("observe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let output = crate::scene::buffer(
        device,
        "shadow observation",
        &[0; 16],
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shadow observation readback"),
        size: 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("shadow observation"),
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: output.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, renderer.test_camera_lit(), &[]);
        pass.set_bind_group(1, &scene.scene_group, &[]);
        pass.set_bind_group(3, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 16);
    queue.submit([encoder.finish()]);
    let (send, receive) = std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |result| {
        send.send(result).unwrap()
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    receive.recv().unwrap().unwrap();
    bytemuck::cast_slice::<u8, f32>(&readback.get_mapped_range(..).unwrap())
        .try_into()
        .unwrap()
}

/// A double-sided leaf facing the camera, 3 m before it, that passes all
/// the light it diffuses through to its other side.
fn leaf() -> crate::asset::Asset {
    let mut leaf = Fixture::white(quad(Vec3::new(0., 0., -3.), 2.));
    let material = &mut leaf.materials[0];
    material.double_sided = true;
    material.diffuse_transmission = 1.;
    material.diffuse_transmission_color = [1.; 3];
    leaf
}

/// The leaf's lit colour at the centre of `fixture`'s frame, lit from behind
/// by a light of `illuminance` shining along `direction` with or without its
/// cascades, with or without `occluder`, behind the leaf, in the light's
/// sight.
fn lit_from_behind(
    fixture: &mut Fixture,
    occluder: crate::InstanceId,
    direction: Vec3,
    shadow: bool,
    occluded: bool,
    illuminance: f32,
) -> f32 {
    fixture.cast(occluder, occluded);
    let light = DirectionalLight {
        direction,
        color: [1., 0., 0.],
        illuminance,
        shadow: shadow.then_some(two_cascades()),
        ..Default::default()
    };
    let centre = [fixture.size[0] / 2, fixture.size[1] / 2];
    fixture.observe(&frame(light), &[centre])[0]
}

// Plausible defects: a light behind a surface that passes diffuse light
// through takes the shadow its own side takes (here the leaf's own, which
// covers the side facing away from the light), none at all, or one offset
// toward the surface's own side; or a light its own side sees none of is
// dropped before the other side takes it, under the cascades or under the
// ray-traced shadows' mask, which holds the camera surface's own side
// alone. The oracle is geometric: a light shines on the back of a
// double-sided leaf the camera faces; behind it, an occluder the camera does
// not see covers the leaf from the light or is moved out of the light's
// sight. The leaf takes the light through it as the unshadowed light gives
// it where nothing covers its back, and none where the occluder does: from
// the directional light, and from a point light, which the scene lights'
// loop shades.
#[test]
fn a_leaf_lit_from_behind_takes_its_back_side_s_shadow() {
    let mut fixtures = Vec::new();
    if let Some(device) = test_support::device() {
        fixtures.push(("cascades", Fixture::new(device, SIZE)));
    }
    if let Some(device) = test_support::ray_tracing_device(|limits| limits) {
        let settings = Settings {
            antialiasing: settings::Antialiasing::Off,
            bloom: settings::Bloom::Off,
            atmosphere: false,
            hardware_ray_tracing: true,
            ray_traced_shadows: true,
            ..Settings::default()
        };
        fixtures.push((
            "ray-traced shadows",
            Fixture::with_settings(device, SIZE, settings),
        ));
    }
    for (label, mut fixture) in fixtures {
        fixture.place_asset(leaf(), true);
        let mut occluder = Fixture::white(quad(Vec3::new(0., 0., -6.), 3.));
        occluder.materials[0].double_sided = true;
        let occluder = fixture.place_asset(occluder, false);
        let dark = lit_from_behind(&mut fixture, occluder, Vec3::Z, false, false, 0.);
        let unshadowed = lit_from_behind(&mut fixture, occluder, Vec3::Z, false, false, 1.);
        let open = lit_from_behind(&mut fixture, occluder, Vec3::Z, true, false, 1.);
        let covered = lit_from_behind(&mut fixture, occluder, Vec3::Z, true, true, 1.);
        assert!(
            unshadowed > dark + 0.01,
            "{label}: the leaf lit through takes {unshadowed}, unlit {dark}"
        );
        assert!(
            (open - unshadowed).abs() < 0.001,
            "{label}: nothing covers the leaf's back: {open}, unshadowed {unshadowed}"
        );
        assert!(
            (covered - dark).abs() < 0.001,
            "{label}: the occluder covers the leaf's back: {covered}, unlit {dark}"
        );
        // A light behind the leaf at 70° from its normal, where the lookup's
        // offset along the normal outweighs the depth offset toward the light
        // in the leaf's own depth.
        let grazing = Vec3::new(70f32.to_radians().sin(), 0., 70f32.to_radians().cos());
        let unshadowed = lit_from_behind(&mut fixture, occluder, grazing, false, false, 1.);
        let open = lit_from_behind(&mut fixture, occluder, grazing, true, false, 1.);
        assert!(
            unshadowed > dark + 0.01 && (open - unshadowed).abs() < 0.001,
            "{label}: a grazing light behind the leaf: {open}, unshadowed {unshadowed}, unlit {dark}"
        );
        // A point light behind the occluder, through the scene lights' loop.
        let (device, queue) = (fixture.device.clone(), fixture.queue.clone());
        let point = |casts_shadow: bool, intensity: f32| crate::Light {
            position: Vec3::new(0., 0., -9.),
            color: [1., 0., 0.],
            intensity,
            range: 20.,
            casts_shadow,
            ..Default::default()
        };
        let light = fixture
            .scene
            .add_light(&device, &queue, point(false, 0.))
            .unwrap();
        let mut point_lit = |casts_shadow: bool, occluded: bool, intensity: f32| {
            fixture
                .scene
                .set_light(&queue, light, point(casts_shadow, intensity))
                .unwrap();
            lit_from_behind(&mut fixture, occluder, Vec3::Z, false, occluded, 0.)
        };
        let unshadowed = point_lit(false, false, 50.);
        let open = point_lit(true, false, 50.);
        let covered = point_lit(true, true, 50.);
        assert!(
            unshadowed > dark + 0.01,
            "{label}: the leaf lit through by a point light takes {unshadowed}, unlit {dark}"
        );
        assert!(
            (open - unshadowed).abs() < 0.001,
            "{label}: nothing covers the leaf's back from the point light: {open}, unshadowed {unshadowed}"
        );
        assert!(
            (covered - dark).abs() < 0.001,
            "{label}: the occluder covers the leaf's back from the point light: {covered}, unlit {dark}"
        );
    }
}

impl Fixture {
    /// Adds `asset` at `pose` as a static instance the camera sees when
    /// `visible`, the light always; its identities.
    fn place_posed(
        &mut self,
        asset: crate::asset::Asset,
        pose: Mat4,
        visible: bool,
    ) -> crate::AssetIds {
        let (device, queue) = (&self.device, &self.queue);
        let ids = self.scene.add_asset(device, queue, asset).unwrap();
        let state = InstanceState {
            model: ids.model,
            pose,
            visible,
            capture_visible: true,
        };
        self.scene
            .add_instance(device, queue, state, Mobility::Static)
            .unwrap();
        ids
    }

    /// Material `id`'s values with `change` made.
    fn edit_material(
        &mut self,
        id: crate::MaterialId,
        change: impl FnOnce(&mut crate::SurfaceMaterial),
    ) {
        let mut values = self.scene.material(id).unwrap();
        change(&mut values);
        self.scene.set_material(&self.queue, id, values).unwrap();
    }

    /// The lit colour's red, green and blue at `pixel` in a frame of `input`.
    fn observe_rgb(&mut self, input: &FrameInput, pixel: [u32; 2]) -> [f32; 3] {
        let (device, queue) = (&self.device, &self.queue);
        let output = crate::view::targets::target(
            device,
            "shadow output",
            self.size,
            crate::shading::gbuffer::COLOR,
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        self.renderer.render(
            device,
            queue,
            &mut encoder,
            &mut self.scene,
            input,
            &self.settings,
            &output,
            None,
        );
        queue.submit([encoder.finish()]);
        self.renderer.finish_frame(&mut self.scene);
        let color = test_support::read(device, queue, self.renderer.targets().color.texture(), 8);
        let at = ((pixel[1] * self.size[0] + pixel[0]) * 8) as usize;
        [0, 2, 4].map(|channel| test_support::half(&color[at + channel..]))
    }
}

/// A light shining along +Z onto the back of what faces the camera, with
/// the cascades where `shadow`.
fn from_behind(shadow: bool) -> FrameInput {
    frame(DirectionalLight {
        direction: Vec3::Z,
        color: [1.; 3],
        illuminance: 1.,
        shadow: shadow.then_some(two_cascades()),
        ..Default::default()
    })
}

// Plausible defects: a volume's thickness ignored, so a surface that passes
// light through takes the light behind it at its own face, where the
// volume's far side shadows it (Bevy 9d12036 places the transmitted lobe
// the thickness behind the surface, pbr_functions.wesl 377–378); or the
// thickness taken toward the surface's own side. The oracle is geometric: a
// leaf facing the camera, 0.5 m before the far face of its slab, lit from
// behind by a light with cascades. At thickness 0 the far face covers the
// leaf's own point from the light, which then takes none of it; at the
// slab's thickness the transmitted lobe lies on the far face and takes all
// the light an unshadowed light gives.
#[test]
fn a_volume_passes_light_through_from_its_far_side() {
    let Some(device) = test_support::device() else {
        return;
    };
    let mut fixture = Fixture::new(device, SIZE);
    let ids = fixture.place_posed(leaf(), Mat4::IDENTITY, true);
    let mut far = Fixture::white(quad(Vec3::new(0., 0., -3.5), 2.));
    far.materials[0].double_sided = true;
    fixture.place_posed(far, Mat4::IDENTITY, false);
    let centre = [SIZE[0] / 2, SIZE[1] / 2];
    let lit = |fixture: &mut Fixture, thickness: f32, shadow: bool, illuminance: f32| {
        fixture.edit_material(ids.materials[0], |m| m.thickness = thickness);
        let mut input = from_behind(shadow);
        input.directional_lights[0].as_mut().unwrap().illuminance = illuminance;
        fixture.observe_rgb(&input, centre)[0]
    };
    let dark = lit(&mut fixture, 0.5, true, 0.);
    let unshadowed = lit(&mut fixture, 0.5, false, 1.);
    let thin = lit(&mut fixture, 0., true, 1.);
    let thick = lit(&mut fixture, 0.5, true, 1.);
    assert!(unshadowed > dark + 0.01, "{unshadowed}, unlit {dark}");
    assert!(
        (thin - dark).abs() < 0.001,
        "thickness 0: the slab's far face covers the leaf: {thin}, unlit {dark}"
    );
    assert!(
        (thick - unshadowed).abs() < 0.001,
        "the slab's thickness: the lobe lies on the far face: {thick}, unshadowed {unshadowed}"
    );
}

// Plausible defects: light passed through a volume not attenuated over its
// thickness, the thickness taken in the mesh's units, or scaled by the pose
// along the normal alone, or per axis. The oracle is KHR_materials_volume's
// Beer-Lambert law, the attenuation colour c over the attenuation distance
// d, c^(x / d) on each channel, with x the thickness in the world as the
// Khronos glTF Sample Renderer 0686eb2 takes it for diffuse transmission:
// times the mean of the pose's axis scales (pbr.frag 174–177). A leaf posed
// (1, 1, 4) at thickness 0.25 has x = 0.5 m; it passes c^0.5 of what the
// same leaf passes without attenuation. The bound is binary16 storage.
#[test]
fn a_volume_attenuates_the_light_it_passes_through() {
    let Some(device) = test_support::device() else {
        return;
    };
    let mut fixture = Fixture::new(device, SIZE);
    let mut leaf = leaf();
    for vertex in &mut leaf.meshes[0].vertices {
        vertex.position[2] = 0.;
    }
    let pose =
        Mat4::from_translation(Vec3::new(0., 0., -3.)) * Mat4::from_scale(Vec3::new(1., 1., 4.));
    let ids = fixture.place_posed(leaf, pose, true);
    let color = [0.5, 0.8, 1.];
    let centre = [SIZE[0] / 2, SIZE[1] / 2];
    let lit = |fixture: &mut Fixture, distance: f32| {
        fixture.edit_material(ids.materials[0], |m| {
            m.thickness = 0.25;
            m.attenuation_color = color;
            m.attenuation_distance = distance;
        });
        fixture.observe_rgb(&from_behind(false), centre)
    };
    let clear = lit(&mut fixture, f32::INFINITY);
    let attenuated = lit(&mut fixture, 1.);
    for channel in 0..3 {
        let expected = clear[channel] * color[channel].powf(0.5);
        assert!(
            clear[channel] > 0.01
                && (attenuated[channel] - expected).abs() <= 2e-3 * clear[channel],
            "{attenuated:?} attenuated, {clear:?} clear, Beer-Lambert's {expected} on channel {channel}"
        );
    }
}

/// `mesh` placed as a static instance the light sees and the camera does
/// not, with a white single-sided material of `alpha` drawn through the
/// test shader (`test_support::TEST_SHADER`) with `params`, whose vertices
/// move at most `bound`: its material and its instance.
fn place_shaded(
    fixture: &mut Fixture,
    mesh: CpuMesh,
    alpha: crate::AlphaMode,
    (params, bound): (test_support::TestShaderParams, f32),
) -> (crate::MaterialId, crate::InstanceId) {
    let (device, queue) = (&fixture.device, &fixture.queue);
    let shader = test_support::add_test_shader(&mut fixture.scene);
    let mut asset = Fixture::white(mesh);
    asset.materials[0].alpha = alpha;
    let ids = fixture.scene.add_asset(device, queue, asset).unwrap();
    test_support::set_shader(&mut fixture.scene, queue, ids.materials[0], (shader, bound));
    test_support::set_test_params(&mut fixture.scene, queue, ids.materials[0], params);
    let state = InstanceState {
        visible: false,
        ..InstanceState::new(ids.model)
    };
    let instance = fixture
        .scene
        .add_instance(device, queue, state, Mobility::Static)
        .unwrap();
    (ids.materials[0], instance)
}

// Plausible defects: a material's shader not applied to its casters, so its
// shadow stays where its rest geometry is, or a GPU-built cascade culling
// its casters by their rest bounds. The oracle is geometric: the light
// shines along the camera's view onto a receiver ahead; an occluder beyond
// the cascades' pancake lies 40 m aside at rest, outside every cascade,
// and the shader moves it 40 m back over the receiver. With a displacement
// bound of 40 its shadow covers the receiver; with one of 0 the cascades
// cull it where it rests, as they do without the shader.
#[test]
fn a_shaders_casters_cast_where_its_vertex_function_moves_them() {
    let Some(device) = test_support::device() else {
        return;
    };
    let mut fixture = Fixture::new(device, SIZE);
    fixture.place(quad(Vec3::new(0., 0., -5.), 1.), true);
    let rest = beyond_the_pancake() + Vec3::X * 40.;
    let moved = test_support::TestShaderParams {
        direction: [-1., 0., 0.],
        lift: 40.,
        ..Default::default()
    };
    let (material, _) = place_shaded(
        &mut fixture,
        quad(rest, 1.5),
        crate::AlphaMode::Opaque,
        (moved, 0.),
    );
    let input = frame(DirectionalLight {
        direction: Vec3::NEG_Z,
        color: [1.; 3],
        illuminance: 1.,
        shadow: Some(two_cascades()),
        ..Default::default()
    });
    let center = [[SIZE[0] / 2, SIZE[1] / 2]];
    let at_bound = |fixture: &mut Fixture, bound: f32| {
        let mut values = fixture.scene.material(material).unwrap();
        values.shader = values.shader.map(|shader| crate::MaterialShader {
            displacement_bound: bound,
            ..shader
        });
        fixture
            .scene
            .set_material(&fixture.queue, material, values)
            .unwrap();
        fixture.observe(&input, &center)[0]
    };
    let culled = at_bound(&mut fixture, 0.);
    let shadowed = at_bound(&mut fixture, 40.);
    assert!(
        culled > 0.05 && shadowed < 0.01 * culled,
        "the receiver is {shadowed} with the occluder moved over it and {culled} with it culled at rest"
    );
}

// Plausible defects: a shader's masked casters cutting out what the
// material's record and maps cut out rather than what its surface function
// does, or drawn whole, or its surface function not given the material's
// parameters or the instance's data there. The oracle is geometric, as for
// masked casters: an occluder the camera does not see, beyond the pancake,
// covers the receiver, and its shader cuts it out where its world x is
// negative, by its parameters or by its instance's data. Behind its cut-out
// half the receiver is as lit as it is without the occluder; behind its
// other half it is dark.
#[test]
fn a_shaders_masked_casters_take_its_coverage() {
    for (label, without, cut_by_instance) in [
        ("unclipped depth", wgpu::Features::empty(), false),
        (
            "emulated unclipped depth",
            wgpu::Features::DEPTH_CLIP_CONTROL,
            false,
        ),
        ("cut by instance data", wgpu::Features::empty(), true),
    ] {
        let Some(device) = test_support::device_without(without) else {
            return;
        };
        let native = device
            .0
            .features()
            .contains(wgpu::Features::DEPTH_CLIP_CONTROL);
        if native != without.is_empty() {
            eprintln!("skipping {label}: the adapter has no DEPTH_CLIP_CONTROL");
            continue;
        }
        let mut fixture = Fixture::new(device, SIZE);
        fixture.place(quad(Vec3::new(0., 0., -5.), 2.), true);
        let cutting = test_support::TestShaderParams {
            cutting: if cut_by_instance { 0. } else { 1. },
            ..Default::default()
        };
        let (_, occluder) = place_shaded(
            &mut fixture,
            quad(beyond_the_pancake(), 1.5),
            crate::AlphaMode::Mask { cutoff: 0.5 },
            (cutting, 0.),
        );
        if cut_by_instance {
            fixture
                .scene
                .set_instance_shader_data(&fixture.queue, occluder, [0., 0., 1., 0.])
                .unwrap();
        }
        let input = frame(DirectionalLight {
            direction: Vec3::NEG_Z,
            color: [1.; 3],
            illuminance: 1.,
            shadow: Some(two_cascades()),
            ..Default::default()
        });
        // The receiver at x = -0.6 and +0.6 m.
        let pixels = [[12, SIZE[1] / 2], [19, SIZE[1] / 2]];
        let masked = fixture.observe(&input, &pixels);
        fixture.cast(occluder, false);
        let lit = fixture.observe(&input, &pixels);
        assert!(
            lit[0] > 0.05 && (masked[0] - lit[0]).abs() < 0.01 * lit[0],
            "{label}: behind the cut-out half the receiver is {} with the occluder and {} without",
            masked[0],
            lit[0]
        );
        assert!(
            lit[1] > 0.05 && masked[1] < 0.01 * lit[1],
            "{label}: behind the kept half the receiver is {} with the occluder and {} without",
            masked[1],
            lit[1]
        );
    }
}

/// The height of the soft-shadow tests' floor: 0.5 m below the camera, so
/// their receivers `SOFT_DEPTH` ahead are in view.
const SOFT_FLOOR: f32 = -0.5;
/// How far ahead of the camera the soft-shadow tests' receivers lie: in the
/// first cascade, before its blend into the second (`soft_shadow`).
const SOFT_DEPTH: f32 = 1.4;

/// The soft-shadow tests' cascades: two out to 20 m, the first to about
/// 2.1 m, so the second's texels are about 1 cm.
fn soft_shadow() -> DirectionalShadow {
    DirectionalShadow {
        distance: 20.,
        cascades: 2,
    }
}

/// A rectangle facing +Y at `center`, `half_x` and `half_z` metres from its
/// centre to each side.
fn rectangle(center: Vec3, half_x: f32, half_z: f32) -> CpuMesh {
    let mut mesh = floor(Vec3::ZERO, 1.);
    for vertex in &mut mesh.vertices {
        let [x, _, z] = vertex.position;
        vertex.position = (center + Vec3::new(x * half_x, 0., z * half_z)).to_array();
    }
    mesh
}

/// A fixture taking soft shadows where `soft`, under TAA, with a floor and
/// a half-plane `height` metres above it over x < 0, whose edge's foot is
/// the line x = 0 on the floor; the camera sees neither.
fn soft_fixture(device: (wgpu::Device, wgpu::Queue), soft: bool, height: f32) -> Fixture {
    let mut fixture = Fixture::with_settings(device, SIZE, soft_settings(soft));
    fixture.place(rectangle(Vec3::new(0., SOFT_FLOOR, -5.), 30., 30.), false);
    fixture.place(
        rectangle(Vec3::new(-15., SOFT_FLOOR + height, -5.), 15., 30.),
        false,
    );
    fixture
}

/// The settings of the soft-shadow tests: TAA, so the camera takes the
/// temporal filter, and soft shadows on where `soft`, else off.
fn soft_settings(soft: bool) -> Settings {
    Settings {
        antialiasing: settings::Antialiasing::Taa,
        bloom: settings::Bloom::Off,
        atmosphere: false,
        soft_shadows: if soft {
            settings::SoftShadows::On
        } else {
            settings::SoftShadows::Off
        },
        ..Settings::default()
    }
}

/// A frame from `eye` looking along -Z, lit by the sun shining straight down
/// with `soft_shadow`'s cascades and `angular_diameter` degrees.
fn sun_frame(eye: Vec3, angular_diameter: f32) -> FrameInput {
    let mut input = frame(DirectionalLight {
        direction: Vec3::NEG_Y,
        color: [1.; 3],
        illuminance: 1.,
        shadow: Some(soft_shadow()),
        angular_diameter: angular_diameter.to_radians(),
        ..Default::default()
    });
    input.camera.view = Mat4::from_translation(-eye);
    input.camera.eye = eye;
    input
}

/// The camera's view of the sun's shadow at each of `points` on the floor:
/// its visibility averaged over a 16×16 block of pixels, which turns the
/// spiral through its rotations, the cascade the point takes, the frame's
/// frame count, and the first cascade's far bound.
fn camera_sun(fixture: &mut Fixture, input: &FrameInput, points: &[Vec3]) -> Vec<[f32; 4]> {
    camera_sun_on(fixture, input, points, Vec3::Y)
}

/// `camera_sun` at `points` on a surface whose normal is `normal`.
fn camera_sun_on(
    fixture: &mut Fixture,
    input: &FrameInput,
    points: &[Vec3],
    normal: Vec3,
) -> Vec<[f32; 4]> {
    let (device, queue) = (&fixture.device, &fixture.queue);
    let prepared = fixture.renderer.prepare_test_frame(
        device,
        queue,
        &mut fixture.scene,
        input,
        &fixture.settings,
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    fixture.renderer.encode_test_shadows(
        device,
        queue,
        &mut encoder,
        &fixture.scene,
        &prepared,
        None,
    );
    queue.submit([encoder.finish()]);
    let observed = points
        .iter()
        .map(|point| {
            let point = format!("vec3({:?},{:?},{:?})", point.x, point.y, point.z);
            let normal = format!("vec3({:?},{:?},{:?})", normal.x, normal.y, normal.z);
            observe_shadow(
                device,
                queue,
                &fixture.renderer,
                &fixture.scene,
                &format!(
                    "var sum=0.;\n\
                     for(var y=0u;y<16u;y++) {{\n\
                      for(var x=0u;x<16u;x++) {{\n\
                       sum+=directional_shadow_visibility(0u,{point},{normal},vec2(f32(x),f32(y))+.5,SHADOW_RECEIVER_CAMERA);\n\
                      }}\n\
                     }}\n\
                     output[0]=vec4(sum/256.,f32(get_cascade_index((view.view*vec4({point},1.)).z)),f32(frame.frame_count),frame.shadow_cascades[0].far_bound);"
                ),
            )
        })
        .collect();
    fixture.scene.finish_open_frame();
    observed
}

/// The floor's points `offsets` metres across the half-plane's edge (x),
/// `depth` metres ahead of a camera at the origin.
fn across_the_edge(offsets: &[f32], depth: f32) -> Vec<Vec3> {
    offsets
        .iter()
        .map(|&x| Vec3::new(x, SOFT_FLOOR, -depth))
        .collect()
}

/// Asserts each visibility in `observed` is in the zone `expected` names:
/// 0 is shadowed, 1 lit, and anything else partial, strictly inside
/// (0.05, 0.95).
fn expect_zones(observed: &[[f32; 4]], expected: &[f32], label: &str) {
    for (index, ([visibility, ..], zone)) in observed.iter().zip(expected).enumerate() {
        let inside = match *zone {
            0. => *visibility < 0.01,
            1. => *visibility > 0.99,
            _ => (0.05..0.95).contains(visibility),
        };
        assert!(
            inside,
            "{label}, point {index}: visibility {visibility}, expected zone {zone}"
        );
    }
}

// The soft filter widens the sun's penumbra with the caster's height, as
// the light's disc does. Plausible defects: the penumbra not scaled by the
// caster's height (the receiver's distance from the near plane taken
// instead of from its blocker, or depth units taken as metres), by the
// disc's radius, or by the map's metres per UV; the soft filter not taken
// at all. The oracle is similar triangles: under a sun of 10° straight
// down, an edge h above the floor casts a penumbra of half-width
// h · tan 5°, 0.044 m at h = 0.5 m and 0.35 m at h = 4 m. 0.15 m either
// side of the edge's foot the low edge leaves full light and full shadow,
// the high edge partial light on both sides; 0.6 m either side, beyond the
// high edge's penumbra plus the fixed kernel, full light and shadow again.
#[test]
fn a_directional_penumbra_widens_with_the_casters_height() {
    for (height, offsets, zones) in [
        (0.5, [0.15, -0.15], [1., 0.]),
        (4., [0.15, -0.15], [0.5, 0.5]),
        (4., [0.6, -0.6], [1., 0.]),
    ] {
        let Some(device) = test_support::device() else {
            return;
        };
        let mut fixture = soft_fixture(device, true, height);
        let input = sun_frame(Vec3::ZERO, 10.);
        let observed = camera_sun(&mut fixture, &input, &across_the_edge(&offsets, SOFT_DEPTH));
        expect_zones(
            &observed,
            &zones,
            &format!("an edge {height} m up, {offsets:?} m across"),
        );
    }
}

#[test]
fn shadow_softness_scales_directional_penumbra_and_crispness() {
    for (softness, offsets, zones) in [
        (0.0, [0.15, -0.15], [1., 0.]),
        (1.0, [0.15, -0.15], [0.5, 0.5]),
        (2.0, [0.45, -0.45], [0.5, 0.5]),
    ] {
        let Some(device) = test_support::device() else {
            return;
        };
        let mut fixture = soft_fixture(device, true, 4.);
        let mut input = sun_frame(Vec3::ZERO, 10.);
        input.shadow_softness = softness;
        let observed = camera_sun(&mut fixture, &input, &across_the_edge(&offsets, SOFT_DEPTH));
        expect_zones(
            &observed,
            &zones,
            &format!("shadow_softness={softness}, offsets={offsets:?}"),
        );
    }
}

// A light of no size keeps the fixed filter. Plausible defects: the soft
// filter's floor not restoring the fixed filter for a zero penumbra, which
// a sun of no angular diameter gives (its search, of no size, finds no
// blocker) and ray-traced shadows give hard. It guards the floor, not the
// `disc_radius` gate, which only skips a search that cannot change the
// result. The oracle is that contract: with the setting on, visibility
// equals the setting off at the same pixels and frame count, across the
// high edge's foot.
#[test]
fn a_sun_of_no_size_keeps_the_fixed_filter() {
    let offsets = [-0.02, -0.005, 0., 0.005, 0.02, 0.15];
    let observe = |soft| {
        let device = test_support::device()?;
        let mut fixture = soft_fixture(device, soft, 4.);
        let input = sun_frame(Vec3::ZERO, 0.);
        Some(camera_sun(
            &mut fixture,
            &input,
            &across_the_edge(&offsets, SOFT_DEPTH),
        ))
    };
    let (Some(on), Some(off)) = (observe(true), observe(false)) else {
        return;
    };
    assert!(
        on.iter()
            .any(|[visibility, ..]| (0.05..0.95).contains(visibility)),
        "the fixed filter blurs the edge: {on:?}"
    );
    for (offset, (on, off)) in offsets.iter().zip(on.iter().zip(&off)) {
        assert_eq!(on[2], off[2], "the frame counts differ");
        assert!(
            (on[0] - off[0]).abs() < 1e-5,
            "{offset} m across the edge: {} with soft shadows, {} without",
            on[0],
            off[0]
        );
    }
}

// The penumbra is a property of the light and the geometry, the same in
// every cascade. Plausible defects: the penumbra measured from the
// cascade's near plane (Godot's ratio), so it changes with the cascade's
// fit; metres converted to UV by another cascade's texel size. The oracle
// is h · tan 5° = 0.35 m for the high edge under the 10° sun: the same
// three zones at the same offsets with the camera placed so the receivers
// lie in the first cascade, clear of the blend into the second, and then
// in the second.
#[test]
fn a_directional_penumbra_is_the_same_in_every_cascade() {
    let Some(device) = test_support::device() else {
        return;
    };
    let mut fixture = soft_fixture(device, true, 4.);
    let offsets = [0.6, 0.15, -0.15, -0.6];
    let points = across_the_edge(&offsets, SOFT_DEPTH);
    for (eye_z, cascade) in [(0., 0.), (6., 1.)] {
        let input = sun_frame(Vec3::new(0., 0., eye_z), 10.);
        let observed = camera_sun(&mut fixture, &input, &points);
        let label = format!("receivers {} m ahead", SOFT_DEPTH + eye_z);
        for [_, taken, _, far_bound] in &observed {
            assert_eq!(
                *taken, cascade,
                "{label}: cascade {taken}, cascade 0 to {far_bound} m"
            );
            // The first view's receivers lie before the blend into cascade
            // 1 (SHADOW_CASCADE_OVERLAP).
            assert!(
                cascade == 1. || SOFT_DEPTH < 0.8 * far_bound,
                "{label}: cascade 1 blends in from {} m",
                0.8 * far_bound
            );
        }
        expect_zones(&observed, &[1., 0.5, 0.5, 0.], &label);
    }
}

// A thin caster at contact keeps its contact shadow. Plausible defects: no
// floor under the penumbra's radius, so a caster near its receiver gives a
// filter narrower than the fixed kernel and a harder shadow than without
// the setting; a search that misses the thin caster (eight sparse taps over
// a region metres wide) and returns the light unshadowed, as Godot's does.
// The oracle is the floor rule: at contact the penumbra lies within the
// fixed kernel, so beneath a 2 cm strip just above the depth bias's reach
// (5 cm up) under the 10° sun the taps are the fixed filter's, setting on
// or off.
#[test]
fn a_thin_casters_contact_shadow_is_the_fixed_filters() {
    let offsets = [0., 0.005, 0.01];
    let observe = |soft| {
        let device = test_support::device()?;
        let mut fixture = Fixture::with_settings(device, SIZE, soft_settings(soft));
        fixture.place(rectangle(Vec3::new(0., SOFT_FLOOR, -5.), 30., 30.), false);
        fixture.place(
            rectangle(Vec3::new(0., SOFT_FLOOR + 0.05, -5.), 0.01, 30.),
            false,
        );
        let input = sun_frame(Vec3::ZERO, 10.);
        Some(camera_sun(
            &mut fixture,
            &input,
            &across_the_edge(&offsets, SOFT_DEPTH),
        ))
    };
    let (Some(on), Some(off)) = (observe(true), observe(false)) else {
        return;
    };
    assert!(off[0][0] < 0.9, "the strip shadows the floor: {off:?}");
    for (offset, (on, off)) in offsets.iter().zip(on.iter().zip(&off)) {
        assert_eq!(on[2], off[2], "the frame counts differ");
        assert!(
            (on[0] - off[0]).abs() < 1e-5,
            "{offset} m from beneath the strip's centre: {} with soft shadows, {} without",
            on[0],
            off[0]
        );
    }
}

/// A plane through `through` that rises 45° toward the horizontal direction
/// `uphill`, 15 m from its centre to each side, facing up, and its normal.
fn slope(through: Vec3, uphill: Vec3) -> (CpuMesh, Vec3) {
    let up = (uphill + Vec3::Y).normalize();
    let normal = (Vec3::Y - uphill).normalize();
    let across = up.cross(normal);
    let mut mesh = quad(Vec3::ZERO, 15.);
    for vertex in &mut mesh.vertices {
        let [x, y, _] = vertex.position;
        vertex.position = (through + across * x + up * y).to_array();
        vertex.normal = normal.to_array();
    }
    (mesh, normal)
}

// A surface tilted to a large sun does not shadow itself (#841). Plausible
// defects: every tap of the blocker search or of the widened filter
// compared at the receiver's one depth, so the slope's uphill texels count
// as its blockers and its uphill taps fall beneath it; the plane's slope
// taken along the wrong map axis, with the wrong sign, or scaled by the
// wrong UV or depth per metre, which leaves one side of the slope above or
// below the depth its taps are compared at. The oracle is geometric:
// nothing lies between the sun and the slope, so every point of it sees
// the whole disc. The sun shines straight down on a plane tilted 45°, at
// two headings so that neither map axis hides an error, at the sizes #841
// measured 0.997 to 0.84 at.
#[test]
fn a_slope_under_a_large_sun_does_not_shadow_itself() {
    let centre = Vec3::new(0., SOFT_FLOOR, -SOFT_DEPTH);
    for heading in [20f32, 250.] {
        let uphill = Vec3::new(heading.to_radians().cos(), 0., heading.to_radians().sin());
        let Some(device) = test_support::device() else {
            return;
        };
        let mut fixture = Fixture::with_settings(device, SIZE, soft_settings(true));
        let (mesh, normal) = slope(centre, uphill);
        fixture.place(mesh, false);
        let along = (uphill + Vec3::Y).normalize();
        let points = [-0.2, 0., 0.2].map(|metres| centre + along * metres);
        for diameter in [6., 7., 8., 9., 10.] {
            let input = sun_frame(Vec3::ZERO, diameter);
            let observed = camera_sun_on(&mut fixture, &input, &points, normal);
            for (point, [visibility, cascade, ..]) in points.iter().zip(&observed) {
                assert_eq!(*cascade, 0., "{point:?} lies in the first cascade");
                assert!(
                    *visibility > 0.9999,
                    "a slope rising toward {heading}° under a {diameter}° sun, at {point:?}: visibility {visibility}"
                );
            }
        }
    }
}

// A caster's penumbra on a slope is the one the sun's disc casts there
// (#841). Plausible defects: the slope's own texels averaged into the
// blockers, which pulls their mean toward the receiver and narrows the
// penumbra, and darkens its lit side; a plane followed too steeply or the
// wrong way, which hides the caster from the search or the filter. The
// oracle is similar triangles on the slope: under a sun of 10° straight
// down, an edge h above the point x = 0 of a plane rising 45° toward +x
// leaves the plane lit from x = h t / (1 + t) and dark from
// x = -h t / (1 - t), t = tan 5°: 0.32 m and -0.38 m for h = 4 m. 0.15 m
// either side is partly lit; 0.6 m either side, beyond the penumbra and
// the fixed kernel, fully lit and fully dark.
#[test]
fn a_directional_penumbra_on_a_slope_is_the_discs() {
    let Some(device) = test_support::device() else {
        return;
    };
    let mut fixture = Fixture::with_settings(device, SIZE, soft_settings(true));
    let foot = Vec3::new(0., SOFT_FLOOR, -SOFT_DEPTH);
    let (mesh, normal) = slope(foot, Vec3::X);
    fixture.place(mesh, false);
    fixture.place(
        rectangle(Vec3::new(-15., SOFT_FLOOR + 4., -5.), 15., 30.),
        false,
    );
    let points = [0.6, 0.15, -0.15, -0.6].map(|x| foot + Vec3::new(x, x, 0.));
    let input = sun_frame(Vec3::ZERO, 10.);
    let observed = camera_sun_on(&mut fixture, &input, &points, normal);
    expect_zones(&observed, &[1., 0.5, 0.5, 0.], "an edge 4 m above a slope");
}

/// `sun_frame` for a sun shining along `direction`.
fn sun_frame_along(eye: Vec3, angular_diameter: f32, direction: Vec3) -> FrameInput {
    let mut input = sun_frame(eye, angular_diameter);
    input.directional_lights[0].as_mut().unwrap().direction = direction.normalize();
    input
}

// A surface the sun meets almost edge on, beneath a roof, stays in the
// roof's shadow (#905). Plausible defect: the receiver's plane followed
// without bound, so that for a plane nearly parallel to the light its
// uphill taps are compared at depths metres nearer the light, beyond the
// roof, and count as lit: Sponza's curtains under its arcades took about
// half the sun through the roof under TAA, which the normal maps' mapped
// cosine then showed as bright speckles. The oracle is geometric: a
// double-sided wall facing +Z, the camera, hangs from a roof 1 m above
// the floor that reaches 3 m either side of it and 15 m along it; the sun
// shines down 0.01 and 0.05 off the wall's plane, on its seen side and on
// its far side, and straight along it. From points 0.3 and 0.5 m beneath the roof
// a ray toward any part of a disc up to 6 degrees across leaves the wall
// less than 0.06 m from it, so it meets the roof: no light reaches them.
// Unbounded, they took 0.2 to 0.33 of the sun within 0.01 of edge on and
// 0.5 exactly edge on.
#[test]
fn a_surface_the_sun_meets_edge_on_beneath_a_roof_takes_its_shadow() {
    let Some(device) = test_support::device() else {
        return;
    };
    let mut fixture = Fixture::with_settings(device, SIZE, soft_settings(true));
    let wall_z = -SOFT_DEPTH;
    let roof = SOFT_FLOOR + 1.;
    fixture.place(rectangle(Vec3::new(0., roof, wall_z), 15., 3.), false);
    let mut wall = quad(Vec3::ZERO, 1.);
    for vertex in &mut wall.vertices {
        let [x, y, _] = vertex.position;
        vertex.position = [x * 15., SOFT_FLOOR + (y + 1.) * 0.5, wall_z];
    }
    let mut wall = Fixture::white(wall);
    wall.materials[0].double_sided = true;
    fixture.place_asset(wall, false);
    let points = [(0., 0.3), (0., 0.5), (0.3, 0.3), (-0.3, 0.5)]
        .map(|(x, below)| Vec3::new(x, roof - below, wall_z));
    for z in [-0.05, -0.01, 0., 0.01, 0.05] {
        for diameter in [0.5, 2., 6.] {
            let input = sun_frame_along(Vec3::ZERO, diameter, Vec3::new(0., -1., z));
            let observed = camera_sun_on(&mut fixture, &input, &points, Vec3::Z);
            for (point, [visibility, ..]) in points.iter().zip(&observed) {
                assert!(
                    *visibility < 0.01,
                    "a sun of {diameter}° along (0, -1, {z}), at {point:?} beneath the roof: visibility {visibility}"
                );
            }
        }
    }
}

/// A depth no cascade's clear or caster writes, which `stamp` fills the
/// first cascade layer with.
const STAMP: f32 = 0.123_456;

/// Fills `fixture`'s first cascade layer with [`STAMP`], which a frame that
/// draws the cascades clears.
fn stamp(fixture: &Fixture) {
    let layer = &fixture.renderer.view.shadows.directional.layers[0];
    let mut encoder = fixture.device.create_command_encoder(&Default::default());
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("cascade stamp"),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: layer,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(STAMP),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
    fixture.queue.submit([encoder.finish()]);
}

/// How many texels of the first cascade layer hold [`STAMP`], and how many
/// it has, counted on the GPU: the maps are sampled, never copied.
fn stamped_texels(fixture: &Fixture) -> (u32, u32) {
    let (device, queue) = (&fixture.device, &fixture.queue);
    let array = &fixture.renderer.view.shadows.directional.array;
    let side = array.texture().width();
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("stamped cascade texels"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                "@group(0) @binding(0) var layers:texture_depth_2d_array;\n\
                 @group(0) @binding(1) var<storage,read_write> count:atomic<u32>;\n\
                 @compute @workgroup_size(8,8) fn count_stamped(@builtin(global_invocation_id) id:vec3<u32>) {{\n\
                  if id.x<{side}u && id.y<{side}u && textureLoad(layers,id.xy,0,0)=={STAMP:?} {{\n\
                   atomicAdd(&count,1u);\n\
                  }}\n\
                 }}"
            )
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("stamped cascade texels"),
        layout: None,
        module: &shader,
        entry_point: Some("count_stamped"),
        compilation_options: Default::default(),
        cache: None,
    });
    let count = crate::scene::buffer(
        device,
        "stamped cascade texels",
        bytemuck::bytes_of(&0u32),
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(array),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: count.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(side.div_ceil(8), side.div_ceil(8), 1);
    }
    queue.submit([encoder.finish()]);
    let stamped = test_support::read_words(device, queue, &count)[0];
    (stamped, side * side)
}

/// Whether a frame of `input` drew the cascades: its first layer, stamped
/// before it, no longer holds the stamp anywhere. Panics where it holds it
/// in some texels and not others, which neither a frame that clears the
/// layer nor one that leaves it does.
fn draws_cascades(fixture: &mut Fixture, input: &FrameInput, label: &str) -> bool {
    stamp(fixture);
    fixture.observe(input, &[]);
    let (stamped, texels) = stamped_texels(fixture);
    assert!(
        stamped == 0 || stamped == texels,
        "{label}: {stamped} of {texels} texels keep the stamp"
    );
    stamped == 0
}

// Plausible defects: the cascades skipped while something still reads them
// (the fog, a blended surface, a surface that passes diffuse light through
// to its other side, world-space reflections' ray hits), which then reads a
// map the frame never drew; drawn while the ray-traced mask alone shadows
// the camera's surfaces (the cost the skip removes); or a decision kept
// from an earlier frame. The oracle is the first cascade layer itself,
// stamped with a depth no frame writes before each frame, which a frame
// that draws the cascades clears and one that skips them leaves.
#[test]
fn the_cascades_are_drawn_only_while_something_reads_them() {
    let Some(device) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let mut fixture = Fixture::with_settings(
        device,
        SIZE,
        Settings {
            antialiasing: settings::Antialiasing::Off,
            bloom: settings::Bloom::Off,
            atmosphere: false,
            hardware_ray_tracing: true,
            ray_traced_shadows: true,
            shadow_quality: settings::ShadowQuality::Low,
            ..Settings::default()
        },
    );
    fixture.place(quad(Vec3::new(0., 0., -3.), 2.), true);
    fixture.place(quad(Vec3::new(0., 0., -1.5), 0.2), false);
    let input = frame(light(true, true).unwrap());
    assert!(
        !draws_cascades(&mut fixture, &input, "rays alone"),
        "the cascades were drawn while the rays alone shadow the camera"
    );
    // The maps alone: the stamp is one a drawing frame clears.
    fixture.settings.ray_traced_shadows = false;
    assert!(draws_cascades(&mut fixture, &input, "the maps alone"));
    fixture.settings.ray_traced_shadows = true;
    // The fog reads the cascades in its medium.
    fixture.settings.atmosphere = true;
    let mut foggy = input;
    foggy.atmosphere = true;
    foggy.fog.density = 0.05;
    assert!(draws_cascades(&mut fixture, &foggy, "fog"));
    assert!(
        !draws_cascades(&mut fixture, &input, "the fog gone"),
        "the cascades were drawn once the fog had gone"
    );
    fixture.settings.atmosphere = false;
    // World-space reflections' ray hits read them.
    fixture.settings.screen_space_reflections = settings::ScreenSpaceReflections::Full;
    fixture.settings.world_space_reflections = settings::WorldSpaceReflections::All;
    assert!(draws_cascades(
        &mut fixture,
        &input,
        "world-space reflections"
    ));
    fixture.settings.screen_space_reflections = settings::ScreenSpaceReflections::Off;
    fixture.settings.world_space_reflections = settings::WorldSpaceReflections::Off;
    // A blended surface in view reads them.
    let mut glass = Fixture::white(quad(Vec3::new(0.5, 0.5, -2.), 0.2));
    glass.materials[0].alpha = crate::AlphaMode::Blend {
        receives_screen_space_reflections: false,
        keeps_specular: false,
    };
    glass.materials[0].base[3] = 0.5;
    let glass = fixture.place_asset(glass, true);
    assert!(draws_cascades(&mut fixture, &input, "a blended surface"));
    fixture.scene.remove_instance(glass).unwrap();
    assert!(
        !draws_cascades(&mut fixture, &input, "the blended surface gone"),
        "the cascades were drawn once the blended surface had gone"
    );
    // A material that passes diffuse light through reads them for its
    // other side, wherever it is.
    let mut leaf = Fixture::white(quad(Vec3::new(0., 0., 40.), 0.2));
    leaf.materials[0].diffuse_transmission = 1.;
    fixture.place_asset(leaf, false);
    assert!(draws_cascades(&mut fixture, &input, "diffuse transmission"));
}

/// Analytic visibility fraction of a uniform circular light disc occluded by a
/// straight half-plane at normalized signed offset `u = x / W` (`-1` full
/// shadow, `0` half-lit edge, `+1` full light).
fn analytic_disc_visibility(u: f32) -> f32 {
    let u = u.clamp(-1., 1.);
    0.5 + (u * (1. - u * u).sqrt() + u.asin()) / std::f32::consts::PI
}

// Stationary directional shadow-map filtering (both High fixed Castaño '13
// Gaussian and Soft 16-tap Vogel PCSS) must be completely frame-independent
// even while TAA advances `frame_count` and jitters the camera over 16 frames.
// Plausible defects: `ShadowFilter::Temporal` or `frame.frame_count` rotation
// left in the blocker search or PCF kernel so pixels boil frame to frame.
// Oracle: exact `max_delta == 0.0` across 16 consecutive TAA frames for every
// individual pixel's shadow visibility, and near-zero variance in the direct
// lit HDR target on a stationary floor inside the penumbra.
#[test]
fn stationary_shadow_maps_are_temporally_invariant_across_jittered_frames() {
    const FRAMES: usize = 16;
    const GRID: u32 = 8;
    const PIXELS: usize = (GRID * GRID) as usize;
    let probe_point = Vec3::new(0.10, SOFT_FLOOR, -SOFT_DEPTH);

    for (label, soft) in [("high_fixed_gaussian", false), ("soft_pcss", true)] {
        let Some(device) = test_support::device() else {
            return;
        };
        let mut fixture = Fixture::with_settings(
            device,
            [256, 192],
            Settings {
                antialiasing: settings::Antialiasing::Taa,
                bloom: settings::Bloom::Off,
                atmosphere: false,
                ambient_occlusion: settings::AmbientOcclusionQuality::Off,
                contact_shadows: settings::ContactShadows::Off,
                shadow_quality: settings::ShadowQuality::High,
                soft_shadows: if soft {
                    settings::SoftShadows::On
                } else {
                    settings::SoftShadows::Off
                },
                ..Settings::default()
            },
        );
        // Visible floor + caster 4 m above it over x < 0, casting a 0.35 m
        // penumbra across x = 0 under a 10° sun.
        fixture.place(rectangle(Vec3::new(0., SOFT_FLOOR, -5.), 30., 30.), true);
        fixture.place(
            rectangle(Vec3::new(-15., SOFT_FLOOR + 4., -5.), 15., 30.),
            false,
        );
        let input = sun_frame(Vec3::ZERO, 10.);

        // Compile one compute observer that records 64 individual pixels'
        // directional shadow visibility plus `frame.frame_count`.
        let source = format!(
            "{}\n@group(3) @binding(0) var<storage,read_write> output:array<f32>;\n\
             @compute @workgroup_size(1) fn observe() {{\n\
              let p=vec3({:?},{:?},{:?});\n\
              let n=vec3(0.,1.,0.);\n\
              for(var y=0u;y<{GRID}u;y++) {{\n\
               for(var x=0u;x<{GRID}u;x++) {{\n\
                output[y*{GRID}u+x]=directional_shadow_visibility(0u,p,n,vec2(f32(x),f32(y))+.5,SHADOW_RECEIVER_CAMERA);\n\
               }}\n\
              }}\n\
              output[{PIXELS}u]=f32(frame.frame_count);\n\
             }}\n",
            crate::shading::lit_compute_library(),
            probe_point.x,
            probe_point.y,
            probe_point.z,
        );
        let shader = fixture
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("temporal invariance shadow observer"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let out_layout =
            fixture
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    }],
                });
        let pipeline = fixture
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("temporal invariance shadow observer"),
                layout: Some(&fixture.device.create_pipeline_layout(
                    &wgpu::PipelineLayoutDescriptor {
                        label: None,
                        bind_group_layouts: &[
                            Some(fixture.renderer.test_lit_layout()),
                            Some(fixture.scene.scene_layout()),
                            None,
                            Some(&out_layout),
                        ],
                        immediate_size: 0,
                    },
                )),
                module: &shader,
                entry_point: Some("observe"),
                compilation_options: Default::default(),
                cache: None,
            });
        let out_buffer = fixture.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("temporal invariance shadow output"),
            size: ((PIXELS + 1) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_group = fixture
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &out_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: out_buffer.as_entire_binding(),
                }],
            });
        let output_target = crate::view::targets::target(
            &fixture.device,
            "temporal invariance output",
            fixture.size,
            crate::shading::gbuffer::COLOR,
        );

        let mut baseline_vis: Option<Vec<f32>> = None;
        let mut baseline_lit: Option<Vec<f32>> = None;
        let mut max_vis_delta = 0.0_f32;
        let mut max_lit_delta = 0.0_f32;
        let mut sum_lit_delta = 0.0_f64;
        let mut lit_delta_samples = 0usize;
        let mut lit_floor_max = 0.0_f32;
        // Floor pixels to inspect in the direct lit HDR target: for soft PCSS,
        // spanning the wide 0.35 m penumbra and full-lit margin around x = 128;
        // for High fixed Gaussian (whose edge is ~4 mm, narrower than one
        // screen pixel), the interior shadowed and lit regions clear of the
        // 1-pixel subpixel-antialiased edge at x = 128.
        let floor_pixels: Vec<[u32; 2]> = if soft {
            (136..168)
                .flat_map(|y| (104..160).map(move |x| [x, y]))
                .collect()
        } else {
            (136..168)
                .flat_map(|y| (96..120).chain(136..160).map(move |x| [x, y]))
                .collect()
        };

        for frame_idx in 0..FRAMES {
            let mut encoder = fixture.device.create_command_encoder(&Default::default());
            fixture.renderer.render(
                &fixture.device,
                &fixture.queue,
                &mut encoder,
                &mut fixture.scene,
                &input,
                &fixture.settings,
                &output_target,
                None,
            );
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, fixture.renderer.test_camera_lit(), &[]);
                pass.set_bind_group(1, &fixture.scene.scene_group, &[]);
                pass.set_bind_group(3, &out_group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            fixture.queue.submit([encoder.finish()]);
            fixture.renderer.finish_frame(&mut fixture.scene);

            let words = test_support::read_words(&fixture.device, &fixture.queue, &out_buffer);
            let values: Vec<f32> = words.into_iter().map(f32::from_bits).collect();
            let observed_frame = values[PIXELS];
            assert_eq!(
                observed_frame, frame_idx as f32,
                "{label}: frame_count must advance through 0..15"
            );
            let vis = &values[..PIXELS];
            if let Some(base) = &baseline_vis {
                for (&v, &b) in vis.iter().zip(base) {
                    max_vis_delta = max_vis_delta.max((v - b).abs());
                }
            } else {
                baseline_vis = Some(vis.to_vec());
            }

            let color = test_support::read(
                &fixture.device,
                &fixture.queue,
                fixture.renderer.targets().color.texture(),
                8,
            );
            let lit: Vec<f32> = floor_pixels
                .iter()
                .map(|&[x, y]| {
                    let at = ((y * fixture.size[0] + x) * 8) as usize;
                    test_support::half(&color[at..])
                })
                .collect();
            for &v in &lit {
                lit_floor_max = lit_floor_max.max(v);
            }
            if let Some(base) = &baseline_lit {
                for (&v, &b) in lit.iter().zip(base) {
                    let d = (v - b).abs();
                    max_lit_delta = max_lit_delta.max(d);
                    sum_lit_delta += f64::from(d);
                    lit_delta_samples += 1;
                }
            } else {
                baseline_lit = Some(lit);
            }
        }

        let base = baseline_vis.unwrap();
        if soft {
            let mean = base.iter().sum::<f32>() / base.len() as f32;
            let min_v = base.iter().copied().fold(f32::INFINITY, f32::min);
            let max_v = base.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(
                (0.55..0.85).contains(&mean),
                "{label}: probe point must sit inside the soft penumbra (mean={mean:.4})"
            );
            assert!(
                max_v - min_v > 0.01,
                "{label}: static spatial IGN should vary across pixels (spread={:.4})",
                max_v - min_v
            );
        }
        assert_eq!(
            max_vis_delta, 0.0,
            "{label}: per-pixel shadow visibility must have exact zero variance across 16 TAA frames"
        );
        assert!(
            lit_floor_max > 0.05,
            "{label}: floor must be visibly lit ({lit_floor_max:.4})"
        );
        // Under TAA subpixel jitter, the only per-frame change in the direct
        // lit target is subpixel geometric shift across the smooth penumbra,
        // never temporal noise boiling. For High fixed Gaussian, interior
        // pixels have near-zero delta (<0.5%); for 16-tap Soft PCSS across
        // the penumbra, mean delta is <1% and worst-case single-pixel shift
        // across 26,880 samples is bounded by ~2/16 Vogel taps (<15%).
        let mean_lit_ratio = (sum_lit_delta / lit_delta_samples as f64) as f32 / lit_floor_max;
        let max_lit_ratio = max_lit_delta / lit_floor_max;
        if soft {
            assert!(
                mean_lit_ratio < 0.01 && max_lit_ratio < 0.15,
                "{label}: direct lit HDR floor mean_delta={:.3}%, max_delta={:.2}% of peak {lit_floor_max:.4}",
                mean_lit_ratio * 100.0,
                max_lit_ratio * 100.0
            );
        } else {
            assert!(
                max_lit_ratio < 0.005,
                "{label}: direct lit HDR floor max_delta={max_lit_delta:.5} ({:.3}% of peak {lit_floor_max:.4})",
                max_lit_ratio * 100.0
            );
        }
    }
}

// Analytic penumbra oracle: a circular sun of angular diameter `alpha` above a
// half-plane at height `h` produces half-width `W = h * tan(alpha / 2)` and
// visibility `V_disc(x / W) = 0.5 + (u*sqrt(1 - u^2) + asin(u)) / pi`.
// Verifies (1) 7-point profile accuracy against `V_disc(u)`, (2) monotonic
// widening with blocker height `h`, (3) monotonic widening with light angular
// diameter `alpha`, and (4) identical PCSS output under `Antialiasing::Off`
// and `Antialiasing::Taa`.
#[test]
fn soft_pcss_penumbra_matches_analytic_disc_and_widens_monotonically() {
    let Some(device) = test_support::device() else {
        return;
    };
    let mut fixture = soft_fixture(device, true, 4.);
    let half_width = 4.0 * 5.0_f32.to_radians().tan();
    let us = [-0.75_f32, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75];
    let offsets: Vec<f32> = us.iter().map(|&u| u * half_width).collect();
    let input = sun_frame(Vec3::ZERO, 10.);
    let taa_profile: Vec<f32> =
        camera_sun(&mut fixture, &input, &across_the_edge(&offsets, SOFT_DEPTH))
            .into_iter()
            .map(|v| v[0])
            .collect();

    // 1. Accuracy against analytic circular-disc visibility + monotonicity.
    let mut max_err = 0.0_f32;
    for (&u, &measured) in us.iter().zip(&taa_profile) {
        let expected = analytic_disc_visibility(u);
        let err = (measured - expected).abs();
        max_err = max_err.max(err);
        assert!(
            err < 0.06,
            "u={u:+.2}: measured={measured:.4}, analytic={expected:.4}, err={err:.4}"
        );
    }
    for pair in taa_profile.windows(2) {
        assert!(
            pair[1] > pair[0],
            "penumbra profile must be strictly monotonic: {taa_profile:?}"
        );
    }

    // 2. Identical soft PCSS result under Antialiasing::Off (AA-independent).
    fixture.settings.antialiasing = settings::Antialiasing::Off;
    let off_profile: Vec<f32> =
        camera_sun(&mut fixture, &input, &across_the_edge(&offsets, SOFT_DEPTH))
            .into_iter()
            .map(|v| v[0])
            .collect();
    for (&taa_v, &off_v) in taa_profile.iter().zip(&off_profile) {
        assert!(
            (taa_v - off_v).abs() < 1e-5,
            "soft PCSS must be AA-independent: TAA={taa_v:.5}, Off={off_v:.5}"
        );
    }

    // 3. Monotonic widening with light angular size at fixed height h = 4 m.
    let angles = [2.0_f32, 6.0, 12.0];
    let x_probe = 0.05_f32;
    let mut dark_by_angle = Vec::new();
    let mut lit_by_angle = Vec::new();
    for &angle in &angles {
        let frame_in = sun_frame(Vec3::ZERO, angle);
        let obs = camera_sun(
            &mut fixture,
            &frame_in,
            &across_the_edge(&[-x_probe, x_probe], SOFT_DEPTH),
        );
        let w = 4.0 * (angle * 0.5).to_radians().tan();
        let exp_dark = analytic_disc_visibility(-x_probe / w);
        let exp_lit = analytic_disc_visibility(x_probe / w);
        assert!(
            (obs[0][0] - exp_dark).abs() < 0.07,
            "angle={angle}° dark side: measured={:.4}, analytic={exp_dark:.4}",
            obs[0][0]
        );
        assert!(
            (obs[1][0] - exp_lit).abs() < 0.07,
            "angle={angle}° lit side: measured={:.4}, analytic={exp_lit:.4}",
            obs[1][0]
        );
        dark_by_angle.push(obs[0][0]);
        lit_by_angle.push(obs[1][0]);
    }
    assert!(
        dark_by_angle[0] < dark_by_angle[1] && dark_by_angle[1] < dark_by_angle[2],
        "dark-side visibility must increase monotonically with angular size: {dark_by_angle:?}"
    );
    assert!(
        lit_by_angle[0] > lit_by_angle[1] && lit_by_angle[1] > lit_by_angle[2],
        "lit-side visibility must decrease monotonically with angular size: {lit_by_angle:?}"
    );

    // 4. Monotonic widening with blocker distance (height) at fixed 10° sun.
    let heights = [1.0_f32, 2.0, 4.0];
    let x_h = 0.06_f32;
    let mut dark_by_height = Vec::new();
    let mut lit_by_height = Vec::new();
    for &h in &heights {
        let Some(dev) = test_support::device() else {
            return;
        };
        let mut h_fixture = soft_fixture(dev, true, h);
        let obs = camera_sun(
            &mut h_fixture,
            &input,
            &across_the_edge(&[-x_h, x_h], SOFT_DEPTH),
        );
        let w = h * 5.0_f32.to_radians().tan();
        let exp_dark = analytic_disc_visibility(-x_h / w);
        let exp_lit = analytic_disc_visibility(x_h / w);
        assert!(
            (obs[0][0] - exp_dark).abs() < 0.07,
            "height={h}m dark side: measured={:.4}, analytic={exp_dark:.4}",
            obs[0][0]
        );
        assert!(
            (obs[1][0] - exp_lit).abs() < 0.07,
            "height={h}m lit side: measured={:.4}, analytic={exp_lit:.4}",
            obs[1][0]
        );
        dark_by_height.push(obs[0][0]);
        lit_by_height.push(obs[1][0]);
    }
    assert!(
        dark_by_height[0] < dark_by_height[1] && dark_by_height[1] < dark_by_height[2],
        "dark-side visibility must increase monotonically with blocker height: {dark_by_height:?}"
    );
    assert!(
        lit_by_height[0] > lit_by_height[1] && lit_by_height[1] > lit_by_height[2],
        "lit-side visibility must decrease monotonically with blocker height: {lit_by_height:?}"
    );
    assert!(max_err < 0.06);
}

// Guards the dual-ring hardware PCF pre-check, the `search <= fixed`
// short-circuit, and the orthogonal inverse-transpose receiver-plane slope:
// 1. Uniform fully-lit and deep-shadow interiors return exact 1.0 and 0.0.
// 2. Penumbra tails (`u = ±0.85, ±0.75, ±0.50`) match `analytic_disc_visibility`
//    and stay strictly monotonic (never clipped by the pre-check).
// 3. An oblique 45° slope (heading 35°) under a 10° sun with a caster 4 m above
//    its foot matches geometric similar-triangle penumbra zones.
// 4. A tiny sun (`0.05°`, where `search <= fixed`) matches `soft_shadows: Off`
//    Castano '13 to `< 1e-5` across the shadow edge.
#[test]
fn soft_pcss_early_outs_preserve_interiors_penumbra_tails_and_oblique_slopes() {
    let Some(device) = test_support::device() else {
        return;
    };
    let mut fixture = soft_fixture(device, true, 4.);
    let half_width = 4.0 * 5.0_f32.to_radians().tan();
    let input = sun_frame(Vec3::ZERO, 10.);

    // 1 & 2. Uniform interiors + outer penumbra tails.
    let offsets = [
        -1.5,
        -0.85 * half_width,
        -0.75 * half_width,
        -0.50 * half_width,
        0.50 * half_width,
        0.75 * half_width,
        0.85 * half_width,
        1.5,
    ];
    let vis: Vec<f32> = camera_sun(&mut fixture, &input, &across_the_edge(&offsets, SOFT_DEPTH))
        .into_iter()
        .map(|v| v[0])
        .collect();
    assert_eq!(
        vis[0], 0.0,
        "deep shadow interior must be exact 0.0: {vis:?}"
    );
    assert_eq!(vis[7], 1.0, "fully lit interior must be exact 1.0: {vis:?}");
    let tail_us = [-0.85_f32, -0.75, -0.50, 0.50, 0.75, 0.85];
    for (&u, &measured) in tail_us.iter().zip(&vis[1..7]) {
        let expected = analytic_disc_visibility(u);
        assert!(
            (measured - expected).abs() < 0.06,
            "penumbra tail u={u:+.2}: measured={measured:.4}, analytic={expected:.4}"
        );
    }
    for pair in vis[1..7].windows(2) {
        assert!(
            pair[1] > pair[0],
            "penumbra tails must stay strictly monotonic: {:?}",
            &vis[1..7]
        );
    }

    // 3. Oblique 45° slope (heading 35°, non-axis-aligned) with a caster 4 m above foot.
    let Some(device) = test_support::device() else {
        return;
    };
    let mut slope_fixture = Fixture::with_settings(device, SIZE, soft_settings(true));
    let foot = Vec3::new(0., SOFT_FLOOR, -SOFT_DEPTH);
    let heading = 35.0_f32.to_radians();
    let uphill = Vec3::new(heading.cos(), 0., heading.sin());
    let (mesh, normal) = slope(foot, uphill);
    slope_fixture.place(mesh, false);
    slope_fixture.place(
        rectangle(Vec3::new(-15., SOFT_FLOOR + 4., -5.), 15., 30.),
        false,
    );
    // Move along X on the oblique plane: height changes by x * cos(35°).
    let points = [0.6_f32, 0.15, -0.15, -0.6].map(|x| foot + Vec3::new(x, x * heading.cos(), 0.));
    let obs = camera_sun_on(&mut slope_fixture, &input, &points, normal);
    expect_zones(
        &obs,
        &[1., 0.5, 0.5, 0.],
        "oblique 35° slope under 4 m edge",
    );

    // 4. Tiny sun (`0.05°`, `search <= fixed`) short-circuits directly to Castano '13.
    let edge_offsets = [-0.02, -0.005, 0., 0.005, 0.02];
    let observe_tiny = |soft| {
        let dev = test_support::device()?;
        let mut f = soft_fixture(dev, soft, 4.);
        let inp = sun_frame(Vec3::ZERO, 0.05);
        Some(camera_sun(
            &mut f,
            &inp,
            &across_the_edge(&edge_offsets, SOFT_DEPTH),
        ))
    };
    let (Some(on), Some(off)) = (observe_tiny(true), observe_tiny(false)) else {
        return;
    };
    for (offset, (on, off)) in edge_offsets.iter().zip(on.iter().zip(&off)) {
        assert!(
            (on[0] - off[0]).abs() < 1e-5,
            "tiny sun (search <= fixed) at {offset} m: on={} vs off={}",
            on[0],
            off[0]
        );
    }
}

// Guards the regular-octagon soft-shadow pre-check and Hilbert-golden rotation
// against diamond convex-hull anisotropy on directional shadows: under a 10°
// sun with an edge 4 m above the floor (penumbra half-width ~ 0.35 m), every
// individual pixel in a 16x16 rotation block across the outer penumbra tails
// (u = ±0.72, ±0.80, ±0.90) must stay smooth (max - min < 0.10, stddev < 0.03),
// with zero checkerboard early-out discontinuities.
#[test]
fn directional_soft_precheck_boundary_has_no_rotational_stipple() {
    let Some(device) = test_support::device() else {
        return;
    };
    let mut fixture = soft_fixture(device, true, 4.);
    let half_width = 4.0 * 5.0_f32.to_radians().tan();
    let input = sun_frame(Vec3::ZERO, 10.);

    let (device, queue) = (&fixture.device, &fixture.queue);
    let prepared = fixture.renderer.prepare_test_frame(
        device,
        queue,
        &mut fixture.scene,
        &input,
        &fixture.settings,
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    fixture.renderer.encode_test_shadows(
        device,
        queue,
        &mut encoder,
        &fixture.scene,
        &prepared,
        None,
    );
    queue.submit([encoder.finish()]);

    for u in [-0.90_f32, -0.80, -0.72, 0.72, 0.80, 0.90] {
        let point = Vec3::new(u * half_width, SOFT_FLOOR, -SOFT_DEPTH);
        let statement = format!(
            "var mn = 1.; var mx = 0.; var sum = 0.; var sum2 = 0.;\n\
             let p = vec3({:?},{:?},{:?});\n\
             for (var y = 0u; y < 16u; y++) {{\n\
              for (var x = 0u; x < 16u; x++) {{\n\
               let v = directional_shadow_visibility(0u, p, vec3(0., 1., 0.), vec2(f32(x), f32(y)), SHADOW_RECEIVER_CAMERA);\n\
               mn = min(mn, v); mx = max(mx, v); sum += v; sum2 += v * v;\n\
              }}\n\
             }}\n\
             let mean = sum / 256.;\n\
             let sd = sqrt(max(sum2 / 256. - mean * mean, 0.));\n\
             output[0] = vec4(mean, mn, mx, sd);",
            point.x, point.y, point.z
        );
        let stats = observe_shadow(device, queue, &fixture.renderer, &fixture.scene, &statement);
        let (mean, mn, mx, sd) = (stats[0], stats[1], stats[2], stats[3]);
        let spread = mx - mn;
        assert!(
            spread < 0.10 && sd < 0.03,
            "u={u:+.2}: directional soft precheck rotational stipple too high (mean={mean:.4}, min={mn:.4}, max={mx:.4}, spread={spread:.4}, sd={sd:.4})"
        );
    }
}

/// A single-sided quad defined by its four corners in counter-clockwise winding
/// order seen from its front face, carrying uniform geometric `normal`.
fn oriented_quad(corners: [Vec3; 4], normal: Vec3) -> CpuMesh {
    CpuMesh {
        vertices: corners
            .map(|position| Vertex {
                uv1: [0.; 2],
                tangent: [0.; 4],
                lightmap_bounds: [0., 0., 1., 1.],
                lightmap_uv: [0.; 2],
                position: position.to_array(),
                normal: normal.to_array(),
                uv: [0.; 2],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    }
}

// A hidden inward-facing single-sided shell (ceiling facing -Y and west wall
// facing +X, both turned away from an oblique sun) must block direct sunlight
// completely across the interior floor and back wall, including points whose
// sun rays pass right across the ceiling/wall junction, under both fixed and
// soft cascade filters, while `casts_directional_shadow = false` still opts
// out. Plausible defects: directional shadow passes keeping single-sided back
// culling (`Cull::Back`), dropping both inward-facing faces from the cascade
// map and leaking sunlight across the interior; or unorthogonalized receiver
// normal bias shifting floor lookups vertically across a thin roof junction.
#[test]
fn an_inward_facing_single_sided_caster_blocks_the_sun() {
    // Inward-facing ceiling at Y = 5.50 (N = -Y) and west wall at X = 0.0 (N = +X),
    // meeting seamlessly along X = 0, Y = 5.50, Z in [-4, 10].
    let ceiling = oriented_quad(
        [
            Vec3::new(0., 5.5, -4.),
            Vec3::new(3.33, 5.5, -4.),
            Vec3::new(3.33, 5.5, 10.),
            Vec3::new(0., 5.5, 10.),
        ],
        Vec3::NEG_Y,
    );
    let west_wall = oriented_quad(
        [
            Vec3::new(0., -0.75, 10.),
            Vec3::new(0., -0.75, -4.),
            Vec3::new(0., 5.5, -4.),
            Vec3::new(0., 5.5, 10.),
        ],
        Vec3::X,
    );
    let sun_dir = Vec3::new(0.38, -0.78, 0.50).normalize();
    let eye = Vec3::new(1.3, 0.85, -2.18);
    let camera = Camera {
        view: glam::camera::rh::view::look_at_mat4(eye, Vec3::new(1.67, 1.0, 10.0), Vec3::Y),
        projection: crate::perspective(75f32.to_radians(), 4. / 3., 0.03),
        eye,
    };
    let mut input = FrameInput::new(camera);
    input.backdrop = Backdrop::Color([0.; 3]);
    input.baked_lighting = false;
    input.directional_lights[0] = Some(DirectionalLight {
        direction: sun_dir,
        color: [1.; 3],
        illuminance: 1.,
        shadow: Some(DirectionalShadow {
            distance: 140.,
            cascades: 4,
        }),
        ..Default::default()
    });
    // Interior points whose rays toward the sun (-sun_dir) hit the ceiling,
    // the west wall, or pass centimetres from their (X = 0, Y = 5.5) junction.
    let floor_points = [
        Vec3::new(1.67, -0.75, 5.0),
        Vec3::new(2.98, -0.75, 5.78),
        Vec3::new(3.10, -0.75, 5.78),
        Vec3::new(1.0, -0.75, 8.0),
    ];
    let back_wall_points = [
        Vec3::new(1.37, 2.70, 10.0),
        Vec3::new(1.67, 1.0, 10.0),
        Vec3::new(2.5, 3.5, 10.0),
    ];

    for (soft, casts, expected) in [(false, true, 0.), (true, true, 0.), (false, false, 1.)] {
        let Some(device) = test_support::device() else {
            return;
        };
        let mut fixture = Fixture::with_settings(device, SIZE, soft_settings(soft));
        for mesh in [ceiling.clone(), west_wall.clone()] {
            let mut asset = Fixture::white(mesh);
            asset.materials[0].double_sided = false;
            asset.materials[0].casts_directional_shadow = casts;
            fixture.place_asset(asset, false);
        }
        let floor_obs = camera_sun_on(&mut fixture, &input, &floor_points, Vec3::Y);
        let wall_obs = camera_sun_on(&mut fixture, &input, &back_wall_points, Vec3::NEG_Z);
        for (surface, points, observed) in [
            ("floor", &floor_points[..], &floor_obs),
            ("back wall", &back_wall_points[..], &wall_obs),
        ] {
            for (point, [visibility, ..]) in points.iter().zip(observed) {
                assert!(
                    (*visibility - expected).abs() < 1e-4,
                    "soft={soft} casts={casts} {surface} at {point:?}: visibility {visibility}, expected {expected}"
                );
            }
        }
    }
}

/// A large single-sided plane through `through` with unit `normal`, spanning
/// `half` metres along two orthonormal tangent axes `(tangent_u, tangent_v)`.
fn plane_mesh(through: Vec3, normal: Vec3, half: f32) -> (CpuMesh, Vec3, Vec3) {
    let reference = if normal.y.abs() < 0.9 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let tangent_u = reference.cross(normal).normalize();
    let tangent_v = normal.cross(tangent_u).normalize();
    let corners = [
        through - tangent_u * half - tangent_v * half,
        through + tangent_u * half - tangent_v * half,
        through + tangent_u * half + tangent_v * half,
        through - tangent_u * half + tangent_v * half,
    ];
    (oriented_quad(corners, normal), tangent_u, tangent_v)
}

// Unoccluded sunlit flat ground (N = +Y) and a 45°-heading tilted plane must
// stay free of self-shadowing across all four cascades (Cascades 0-3 at
// 8, 24, 55, 115 m under DirectionalShadow::DEFAULT) at 67° and 74° sun
// elevations (θ = 23°, 16°, default 0.53° disc) for ShadowQuality::Low,
// SoftShadows::Off, SoftShadows::On, and SHADOW_RECEIVER_CAPTURE.
// Plausible defect: projecting the receiver normal offset orthogonal to the
// light (Godot's projection without per-cascade depth bias scaling) lowers the
// offset height from β_n T tan θ to β_n T sin θ tan θ, causing coarse cascades
// to self-shadow whenever sin θ < k / β_n (vis ≈ 0.93 on flat ground, 0.75-0.80
// on 45°-heading slopes in High, and < 0.50 in Low).
// Under Filament's sin(θ)-scaled normal offset along N with Bevy's unchanged
// DIRECTIONAL_SHADOW_NORMAL_BIAS = 1.8 * sqrt(2) ≈ 2.5456, 2×2 PCF (k ≤ 1.414)
// and PCSS with receiver-plane depth bias stay > 0.999 everywhere; Castaño '13's
// 6-texel footprint reaches 2 + s ≤ 3.0 texels per axis (asymptotic tail ≤ 3.85/144
// on 45° diagonals and ≤ 0.4544/12 axis-aligned), and at these 67°/74° camera
// cascades β_d / (T tan θ) ≥ 0.21 keeps visibility > 1 - 2.25/144 (0.984375).
#[test]
fn coarse_cascades_do_not_self_shadow_sunlit_planes() {
    let depths = [8f32, 24., 55., 115.];
    let anchor = Vec3::new(0., -2., -65.);
    let camera = Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
        eye: Vec3::ZERO,
    };
    let modes = [
        (
            "Low",
            Settings {
                antialiasing: settings::Antialiasing::Off,
                bloom: settings::Bloom::Off,
                atmosphere: false,
                shadow_quality: settings::ShadowQuality::Low,
                soft_shadows: settings::SoftShadows::Off,
                ..Settings::default()
            },
            &[
                ("Camera", "SHADOW_RECEIVER_CAMERA", 1u32, false),
                ("Capture", "SHADOW_RECEIVER_CAPTURE", 1u32, true),
            ][..],
        ),
        (
            "High/SoftOff",
            Settings {
                antialiasing: settings::Antialiasing::Off,
                bloom: settings::Bloom::Off,
                atmosphere: false,
                shadow_quality: settings::ShadowQuality::High,
                soft_shadows: settings::SoftShadows::Off,
                ..Settings::default()
            },
            &[
                ("Camera", "SHADOW_RECEIVER_CAMERA", 1u32, true),
                ("Capture", "SHADOW_RECEIVER_CAPTURE", 1u32, true),
            ][..],
        ),
        (
            "High/SoftOn",
            Settings {
                antialiasing: settings::Antialiasing::Taa,
                bloom: settings::Bloom::Off,
                atmosphere: false,
                shadow_quality: settings::ShadowQuality::High,
                soft_shadows: settings::SoftShadows::On,
                ..Settings::default()
            },
            &[("Camera", "SHADOW_RECEIVER_CAMERA", 4u32, false)][..],
        ),
    ];

    let mut failures = Vec::new();
    for (mode_name, settings, receivers) in modes {
        let Some(device) = test_support::device() else {
            return;
        };
        let mut fixture = Fixture::with_settings(device, SIZE, settings);
        let (floor_mesh, floor_u, floor_v) = plane_mesh(anchor, Vec3::Y, 180.);
        let floor_id = fixture.place(floor_mesh, false);
        fixture.cast(floor_id, false);

        for elevation_deg in [67f32, 74.] {
            let elev = elevation_deg.to_radians();
            let theta = (90. - elevation_deg).to_radians();
            // Sun shining from +Z/+Y downward toward -Y/-Z at `elevation_deg`.
            let toward_light = Vec3::new(0., elev.sin(), elev.cos()).normalize();
            let sun_direction = -toward_light;
            // Light-space right/up basis (matching cascades.rs's look_to with +Y up).
            let light_right = sun_direction.cross(Vec3::Y).normalize();
            let light_up = toward_light.cross(light_right).normalize();
            let diag = (light_right + light_up).normalize();
            // 45°-heading plane in light space tilted by exact angle `theta` from the sun.
            let tilted_normal = (toward_light * theta.cos() + diag * theta.sin()).normalize();
            let (tilted_mesh, tilted_u, tilted_v) = plane_mesh(anchor, tilted_normal, 180.);
            let tilted_id = fixture.place(tilted_mesh, false);
            fixture.cast(tilted_id, false);

            let mut input = FrameInput::new(camera);
            input.backdrop = Backdrop::Color([0.; 3]);
            input.baked_lighting = false;
            input.directional_lights[0] = Some(DirectionalLight {
                direction: sun_direction,
                color: [1.; 3],
                illuminance: 1.,
                shadow: Some(DirectionalShadow::DEFAULT),
                ..Default::default()
            });

            for (geom_name, is_tilted, id, normal, tangent_u, tangent_v) in [
                ("flat floor", false, floor_id, Vec3::Y, floor_u, floor_v),
                (
                    "45deg tilted",
                    true,
                    tilted_id,
                    tilted_normal,
                    tilted_u,
                    tilted_v,
                ),
            ] {
                fixture.cast(id, true);
                let (device, queue) = (&fixture.device, &fixture.queue);
                let prepared = fixture.renderer.prepare_test_frame(
                    device,
                    queue,
                    &mut fixture.scene,
                    &input,
                    &fixture.settings,
                );
                let mut encoder = device.create_command_encoder(&Default::default());
                fixture.renderer.encode_test_shadows(
                    device,
                    queue,
                    &mut encoder,
                    &fixture.scene,
                    &prepared,
                    None,
                );
                queue.submit([encoder.finish()]);

                // Intersect vertical line (x = 0, z = -depth) with the plane through `anchor`.
                let base_points = depths.map(|depth| {
                    let y = anchor.y - (normal.z * (-depth - anchor.z)) / normal.y;
                    Vec3::new(0., y, -depth)
                });
                let pts = base_points
                    .map(|p| format!("vec3({:?},{:?},{:?})", p.x, p.y, p.z))
                    .join(",");
                let n_wgsl = format!("vec3({:?},{:?},{:?})", normal.x, normal.y, normal.z);
                let u_wgsl = format!(
                    "vec3({:?},{:?},{:?})",
                    tangent_u.x, tangent_u.y, tangent_u.z
                );
                let v_wgsl = format!(
                    "vec3({:?},{:?},{:?})",
                    tangent_v.x, tangent_v.y, tangent_v.z
                );

                for &(recv_name, receiver_kind, pixel_grid, is_castano_5x5) in receivers {
                    let statement = format!(
                        "let base_pts=array<vec3<f32>,4>({pts});\n\
                         let normal={n_wgsl};\n\
                         let tu={u_wgsl};\n\
                         let tv={v_wgsl};\n\
                         var mins=vec4<f32>(1.,1.,1.,1.);\n\
                         for(var c=0u;c<4u;c++) {{\n\
                          let origin=base_pts[c];\n\
                          let actual=get_cascade_index((view.view*vec4(origin,1.)).z);\n\
                          if actual!=c {{\n\
                           mins[c]=-1.-f32(actual);\n\
                           continue;\n\
                          }}\n\
                          let texel=frame.shadow_cascades[c].texel_size;\n\
                          var m=1.;\n\
                          for(var iu=0u;iu<5u;iu++) {{\n\
                           for(var iv=0u;iv<5u;iv++) {{\n\
                            let p=origin+tu*((f32(iu)*0.25)*texel)+tv*((f32(iv)*0.25)*texel);\n\
                            for(var py=0u;py<{pixel_grid}u;py++) {{\n\
                             for(var px=0u;px<{pixel_grid}u;px++) {{\n\
                              let v=directional_shadow_visibility(0u,p,normal,vec2(f32(px),f32(py))+.5,{receiver_kind});\n\
                              m=min(m,v);\n\
                             }}\n\
                            }}\n\
                           }}\n\
                          }}\n\
                          mins[c]=m;\n\
                         }}\n\
                         output[0]=mins;"
                    );
                    let observed = observe_shadow(
                        device,
                        queue,
                        &fixture.renderer,
                        &fixture.scene,
                        &statement,
                    );
                    for (cascade, (&depth, &min_vis)) in depths.iter().zip(&observed).enumerate() {
                        // Castaño '13 (5×5 Gaussian) reaches up to (2 + s) ≤ 3.0 texels
                        // axis-aligned (weight (1 - s)/12) and (2 + s) * sqrt(2)
                        // diagonally (asymptotic tail ≤ 3.85/144; at these 67°/74°
                        // camera cascades β_d / (T tan θ) ≥ 0.21 holds ≤ 2.25/144).
                        // Low/Camera (2×2 PCF), High/SoftOn (PCSS), and High flat-floor
                        // Castaño '13 stay > 0.999 everywhere; coarse Castaño '13
                        // fringe taps (High 45° cascades 2-3, Low/Capture) stay above
                        // 1 - 2.25/144 (0.984375), vs < 0.50-0.93 under orthogonal
                        // normal projection.
                        let is_low_capture = mode_name == "Low" && is_castano_5x5;
                        let floor_vis =
                            if is_low_capture || (is_tilted && is_castano_5x5 && cascade >= 2) {
                                1. - 2.25 / 144.
                            } else {
                                0.999
                            };
                        if min_vis <= floor_vis {
                            failures.push(format!(
                                "{mode_name}/{recv_name} {geom_name} elev={elevation_deg}° cascade {cascade} (depth={depth} m): min visibility {min_vis} (expected > {floor_vis})"
                            ));
                        }
                    }
                }
                fixture.scene.finish_open_frame();
                fixture.cast(id, false);
            }
        }
    }
    assert!(
        failures.is_empty(),
        "coarse-cascade self-shadowing:\n{}",
        failures.join("\n")
    );
}
