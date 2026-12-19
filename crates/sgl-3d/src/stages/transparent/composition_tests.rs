//! FSR's transparency and composition mask over opaque surfaces whose
//! shading moves where their geometry stands still, and under heat
//! distortion, and the reactive mask glow writes, observed in real frames.
use crate::asset::{Asset, Image};
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{self, Settings};
use crate::shading::gbuffer;
use crate::{
    AlphaMode, AssetIds, Camera, FrameInput, InstanceId, InstanceState, Mobility, NormalLayer,
    Scene, test_support,
};
use glam::{Mat4, Vec3};

pub(super) const SIZE: [u32; 2] = [64, 64];

/// Two layers that move: 180 and 108 whole repeats an hour.
pub(super) const MOVING: [NormalLayer; 2] = [
    NormalLayer {
        velocity: [0.05, 0.],
        scale: 1.,
        strength: 1.,
    },
    NormalLayer {
        velocity: [0., 0.03],
        scale: 1.,
        strength: 1.,
    },
];

/// Two layers that stand still.
pub(super) const STILL: [NormalLayer; 2] = [NormalLayer {
    velocity: [0.; 2],
    scale: 1.,
    strength: 1.,
}; 2];

/// A square facing +Z at depth `z`, `half` metres from its centre to each
/// side, its U rising along +X, with the fixture material over a flat
/// normal map that repeats.
pub(super) fn square(z: f32, half: f32) -> Asset {
    let mut asset = test_support::cube();
    asset.meshes[0] = crate::asset::CpuMesh {
        vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .map(|(x, y)| crate::asset::Vertex {
                uv1: [0.0; 2],
                tangent: [1., 0., 0., 1.],
                position: [x * half, y * half, z],
                normal: [0., 0., 1.],
                uv: [(x + 1.) / 2., (1. - y) / 2.],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    };
    let flat = image::RgbaImage::from_pixel(4, 4, image::Rgba([128, 128, 255, 255]));
    asset.images.push(Image::Rgba8(flat));
    asset.materials[0].normal_texture =
        Some(crate::asset::MaterialTexture::new(asset.images.len() - 1));
    asset
}

/// `asset` placed whole at `offset` as a moving instance, its identities
/// and the instance's state.
pub(super) fn place(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut Scene,
    asset: Asset,
    offset: Vec3,
) -> (AssetIds, InstanceId, InstanceState) {
    let ids = scene.add_asset(device, queue, asset).unwrap();
    let state = InstanceState {
        model: ids.model,
        pose: Mat4::from_translation(offset),
        visible: true,
        capture_visible: true,
    };
    let instance = scene
        .add_instance(device, queue, state, Mobility::Moving)
        .unwrap();
    (ids, instance, state)
}

/// A square at 3 m in front of the camera whose layers are `layers`.
pub(super) fn layered(layers: [NormalLayer; 2], unlit: bool) -> Asset {
    let mut asset = square(-3., 0.4);
    asset.materials[0].normal_layers = Some(layers);
    asset.materials[0].unlit = unlit;
    asset
}

/// A blended square of alpha 0.4 at 2 m in front of the camera.
pub(super) fn glass() -> Asset {
    let mut glass = square(-2., 0.2);
    glass.materials[0].base = [0.2, 0.9, 0.3, 0.4];
    glass.materials[0].alpha = AlphaMode::Blend {
        receives_screen_space_reflections: false,
        keeps_specular: false,
    };
    glass
}

/// A renderer running FSR at the scene size, or `None` where it cannot.
fn fsr_renderer(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<(TestRenderer, Settings)> {
    temporal_renderer(device, queue, settings::Antialiasing::Fsr3)
}

/// A renderer running `antialiasing`, a temporal method, at the scene size,
/// or `None` where it cannot.
pub(super) fn temporal_renderer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    antialiasing: settings::Antialiasing,
) -> Option<(TestRenderer, Settings)> {
    let settings = Settings {
        antialiasing,
        fsr_quality: settings::FsrQuality::NativeAa,
        bloom: settings::Bloom::Off,
        atmosphere: false,
        ..Settings::default()
    };
    let renderer = TestRenderer::for_test(device, queue, SIZE, &settings);
    if renderer.view.antialiasing_in_effect(&settings) != antialiasing {
        eprintln!(
            "skipping: {antialiasing:?} does not run here: {:?}",
            renderer.view.fsr_error()
        );
        return None;
    }
    Some((renderer, settings))
}

/// One frame of `scene` from the origin looking down -Z, and the reactive
/// and transparency and composition masks after it, each texel in 0..=1:
/// all 0 where the frame binds none, as TAA's resolve then reads none and
/// FSR's dispatch its zero default (the register's F-15).
fn masks(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    (renderer, settings): (&mut TestRenderer, &Settings),
    scene: &mut Scene,
    elapsed_seconds: f64,
) -> [Vec<f32>; 2] {
    exposed_masks(
        device,
        queue,
        (renderer, settings),
        scene,
        (elapsed_seconds, 0.),
    )
}

/// `masks` at a fixed exposure of `stops`.
fn exposed_masks(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    (renderer, settings): (&mut TestRenderer, &Settings),
    scene: &mut Scene,
    (elapsed_seconds, stops): (f64, f32),
) -> [Vec<f32>; 2] {
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
        eye: Vec3::ZERO,
    });
    input.camera_cut = true;
    input.elapsed_seconds = elapsed_seconds;
    input.exposure = crate::Exposure {
        stops,
        automatic: None,
    };
    let output = crate::view::targets::target(device, "FSR masks frame", SIZE, gbuffer::COLOR);
    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.render(
        device,
        queue,
        &mut encoder,
        scene,
        &input,
        settings,
        &output,
        None,
    );
    queue.submit([encoder.finish()]);
    renderer.finish_frame(scene);
    let Some(masks) = renderer.targets().temporal_masks() else {
        let texels = (SIZE[0] * SIZE[1]) as usize;
        return [vec![0.; texels], vec![0.; texels]];
    };
    masks.each_ref().map(|mask| {
        test_support::read(device, queue, mask.texture(), 1)
            .into_iter()
            .map(|byte| f32::from(byte) / 255.)
            .collect()
    })
}

/// Asserts that `masks` hold `expected` (reactive, transparency and
/// composition) at each texel (column, row), within an 8-bit step.
fn assert_masks(masks: &[Vec<f32>; 2], expected: &[((u32, u32), [f32; 2], &str)]) {
    for &((column, row), expected, what) in expected {
        let at = (row * SIZE[0] + column) as usize;
        let actual = [masks[0][at], masks[1][at]];
        for (name, actual, expected) in [
            ("reactive", actual[0], expected[0]),
            ("transparency and composition", actual[1], expected[1]),
        ] {
            assert!(
                (actual - expected).abs() <= 1. / 255.,
                "{what} at ({column}, {row}): {name} mask {actual}, expected {expected}"
            );
        }
    }
}

// Plausible defects: opaque or masked surfaces whose normal layers move
// leave FSR's transparency and composition mask unmarked, or write the
// reactive mask; surfaces whose shading does not move (layers standing
// still, an unlit material, the floor) are marked, or a moving surface
// where an opaque one hides it; or the blended surfaces drawn after clear
// what the opaque ones marked. A masked material's cut-out texels are not
// sampled: the opaque depth behind them already fails the pass's equal
// test, so this scene cannot show its discard. The
// oracle is AMD's FSR documentation, which names animated textures for this
// mask, and its FSR sample, whose animated textures write 1 to it and leave
// the reactive mask, before its translucency writes alpha to both with
// `m (1 - mask) + mask` (AnimatedTexture.hlsl; fsrapirendermodule.cpp):
// a moving surface reads (0, 1), behind a blended square of alpha 0.4
// (0.4, 1), and the floor beside it (0.4, 0.4).
//
// The camera at the origin looks down -Z with cot(0.5) = 1.830, so at 3 m
// a metre spans 0.610 of NDC, 19.5 of the 64 texels: squares 0.8 m wide
// centred 1.2 m apart across and 1.2 m apart up span 15.6 texels about
// columns 8.6, 32 and 55.4 and rows 20.3 and 43.7. At 2.5 m a metre spans
// 23.4 texels: the occluder, 0.4 m wide at (0.854, -0.512), spans columns
// 47.3 to 56.7 and rows 39.3 to 48.7. At 2 m a metre spans 29.3 texels:
// the blended square, 0.4 m wide at (0.273, -0.4), spans columns 34.1 to
// 45.9 and rows 37.8 to 49.6. Sampled texels lie at least 2.5 texels from
// every edge, past FSR's half-texel jitter.
#[test]
fn moving_opaque_surfaces_mark_fsrs_composition_mask() {
    let Some((device, queue)) = test_support::fsr_device() else {
        return;
    };
    let Some((mut renderer, settings)) = fsr_renderer(&device, &queue) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, square(-6., 8.));
    let top = 0.6;
    let bottom = -0.6;
    for (asset, x, y) in [
        (layered(MOVING, false), -1.2, top),
        (layered(STILL, false), 0., top),
        (layered(MOVING, true), 1.2, top),
        (layered(MOVING, false), 0., bottom),
        (layered(MOVING, false), 1.2, bottom),
        (square(-2.5, 0.2), 0.854, -0.512),
    ] {
        place(&device, &queue, &mut scene, asset, Vec3::new(x, y, 0.));
    }
    // Masked over a base map cut out over its left half, u < 0.5, sampled
    // over its right half.
    let mut cut = layered(MOVING, false);
    cut.images.push(Image::Rgba8(test_support::half_cut_out()));
    cut.materials[0].base_texture = Some(crate::asset::MaterialTexture::new(cut.images.len() - 1));
    cut.materials[0].alpha = AlphaMode::Mask { cutoff: 0.5 };
    place(
        &device,
        &queue,
        &mut scene,
        cut,
        Vec3::new(-1.2, bottom, 0.),
    );
    place(
        &device,
        &queue,
        &mut scene,
        glass(),
        Vec3::new(0.273, -0.4, 0.),
    );
    let masks = masks(&device, &queue, (&mut renderer, &settings), &mut scene, 1.);
    assert_masks(
        &masks,
        &[
            ((8, 20), [0., 1.], "moving layers"),
            ((20, 20), [0., 0.], "the floor"),
            ((32, 20), [0., 0.], "still layers"),
            ((55, 20), [0., 0.], "an unlit material's moving layers"),
            ((12, 44), [0., 1.], "a masked material's moving layers"),
            ((28, 44), [0., 1.], "moving layers"),
            ((37, 44), [0.4, 1.], "a blended square over moving layers"),
            ((43, 44), [0.4, 0.4], "a blended square over the floor"),
            ((52, 44), [0., 0.], "moving layers an opaque square hides"),
            ((60, 44), [0., 1.], "moving layers"),
        ],
    );
}

// Plausible defect: the scene's count of moving opaque materials misses a
// material whose layers an edit sets moving, so the frame draws no moving
// surface. The oracle is the documented contract: after
// `Scene::set_material` gives a still square moving layers, its texels read
// (0, 1) where they read (0, 0) before.
#[test]
fn a_material_set_moving_marks_fsrs_composition_mask() {
    let Some((device, queue)) = test_support::fsr_device() else {
        return;
    };
    let Some((mut renderer, settings)) = fsr_renderer(&device, &queue) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, square(-6., 8.));
    let mut still = square(-3., 0.4);
    still.materials[0].normal_layers = Some(STILL);
    let ids = scene.add_asset(&device, &queue, still).unwrap();
    scene
        .add_instance(
            &device,
            &queue,
            InstanceState::new(ids.model),
            Mobility::Static,
        )
        .unwrap();
    let centre = [((32, 32), [0., 0.], "still layers")];
    let before = masks(&device, &queue, (&mut renderer, &settings), &mut scene, 1.);
    assert_masks(&before, &centre);
    let material = ids.materials[0];
    let mut values = scene.material(material).unwrap();
    values.normal_layers = Some(MOVING);
    scene.set_material(&queue, material, values).unwrap();
    let after = masks(&device, &queue, (&mut renderer, &settings), &mut scene, 2.);
    assert_masks(&after, &[((32, 32), [0., 1.], "layers set moving")]);
}

// Plausible defect: the composition pass loads FSR's masks rather than
// clearing them, so what a blended surface wrote stays in them after it has
// gone. The oracle is AMD's FSR sample, which clears both masks every frame
// before its animated textures and translucency write them
// (fsrapirendermodule.cpp, PreTransCallback): with a moving surface keeping
// the pass running, the floor behind a blended square of alpha 0.4 reads
// (0.4, 0.4) while it shows and (0, 0) the frame after it is hidden.
#[test]
fn fsrs_masks_start_clear_each_frame_with_moving_surfaces() {
    let Some((device, queue)) = test_support::fsr_device() else {
        return;
    };
    let Some((mut renderer, settings)) = fsr_renderer(&device, &queue) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, square(-6., 8.));
    place(
        &device,
        &queue,
        &mut scene,
        layered(MOVING, false),
        Vec3::new(-1.2, 0.6, 0.),
    );
    let (_, glass, mut state) = place(
        &device,
        &queue,
        &mut scene,
        glass(),
        Vec3::new(0.273, -0.4, 0.),
    );
    let shown = masks(&device, &queue, (&mut renderer, &settings), &mut scene, 1.);
    assert_masks(
        &shown,
        &[
            ((8, 20), [0., 1.], "moving layers"),
            ((43, 44), [0.4, 0.4], "a blended square over the floor"),
        ],
    );
    state.visible = false;
    scene.set_instance(&queue, glass, state).unwrap();
    let hidden = masks(&device, &queue, (&mut renderer, &settings), &mut scene, 2.);
    assert_masks(
        &hidden,
        &[
            ((8, 20), [0., 1.], "moving layers"),
            ((43, 44), [0., 0.], "the floor where the blended square was"),
        ],
    );
}

// Plausible defect: the scene's count of moving opaque materials drops too
// far when an edit stops one material's layers, so the frame runs no pass
// for the others that still move. The oracle is the documented contract:
// with two moving squares, after `Scene::set_material` stops one, the
// stopped one reads (0, 0) and the other still (0, 1).
#[test]
fn a_material_set_still_leaves_the_others_marked() {
    let Some((device, queue)) = test_support::fsr_device() else {
        return;
    };
    let Some((mut renderer, settings)) = fsr_renderer(&device, &queue) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, square(-6., 8.));
    let (stopped, ..) = place(
        &device,
        &queue,
        &mut scene,
        layered(MOVING, false),
        Vec3::new(-1.2, 0.6, 0.),
    );
    place(
        &device,
        &queue,
        &mut scene,
        layered(MOVING, false),
        Vec3::new(1.2, 0.6, 0.),
    );
    let both = masks(&device, &queue, (&mut renderer, &settings), &mut scene, 1.);
    assert_masks(
        &both,
        &[
            ((8, 20), [0., 1.], "moving layers"),
            ((55, 20), [0., 1.], "moving layers"),
        ],
    );
    let material = stopped.materials[0];
    let mut values = scene.material(material).unwrap();
    values.normal_layers = Some(STILL);
    scene.set_material(&queue, material, values).unwrap();
    let one = masks(&device, &queue, (&mut renderer, &settings), &mut scene, 2.);
    assert_masks(
        &one,
        &[
            ((8, 20), [0., 0.], "layers set still"),
            ((55, 20), [0., 1.], "moving layers"),
        ],
    );
}

// Plausible defect: removing a moving material takes more from the scene's
// count than adding it gave, which underflows and panics. The oracle is the
// documented contract: a material no model uses can be removed, and the
// next frame renders.
#[test]
fn removing_the_last_moving_material_renders_on() {
    let Some((device, queue)) = test_support::fsr_device() else {
        return;
    };
    let Some((mut renderer, settings)) = fsr_renderer(&device, &queue) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, square(-6., 8.));
    let asset = layered(MOVING, false);
    let material = scene
        .add_materials(&device, &queue, &asset.materials, &asset.images)
        .unwrap()[0];
    masks(&device, &queue, (&mut renderer, &settings), &mut scene, 1.);
    scene.remove_material(material).unwrap();
    let after = masks(&device, &queue, (&mut renderer, &settings), &mut scene, 2.);
    assert_masks(&after, &[((32, 32), [0., 0.], "the floor")]);
}

// Plausible defects: heat distortion, which changes what its pixels show
// while their motion stays the still surface's behind, leaves FSR's
// transparency and composition mask unmarked (#777); marks it where its
// weight is 0, outside its triangle, or where an opaque surface in front
// hides it; writes the reactive mask; or replaces what a blended surface
// marked at a pixel it also covers with less. The oracle is the rule of
// Frame item 9 (specs/sgl3d-architecture.md): heat distortion marks its
// weight as transparency and composition where it lies in front of the
// opaque depth, accumulated as the transparent draws accumulate theirs,
// AMD's `m (1 - mask) + mask` (fsrapirendermodule.cpp). Heat of weight 0.6
// reads (0, 0.6) over the floor and over a blended square of alpha 0.4
// (0.4, 0.4 + 0.6 (1 - 0.4) = 0.76), above both; the square beside it
// (0.4, 0.4); heat behind an opaque square, heat of weight 0 and the floor
// beside both (0, 0). Under TAA too, which reads the same masks (#795):
// heat is what marks them there, under the condition every draw follows.
//
// The camera at the origin looks down -Z with cot(0.5) = 1.830, so at 3 m
// a metre spans 19.5 of the 64 texels: the heat of weight 0.6, corners
// (-1.2, 1.2), (1.2, 1.2) and (-1.2, -1.2), covers columns and rows from
// 8.6 where column + row < 64, texel centres counted; the heat of weight 0,
// corners (1.2, -0.2), (1.2, -1.2) and (0.2, -1.2), covers columns and rows
// up to 55.4 where column + row > 91.3. At 2.5 m a metre spans 23.4
// texels: the opaque square, 0.4 m wide at (-0.4, 0.4), spans columns and
// rows 17.9 to 27.3. At 2 m a metre spans 29.3 texels: the blended square,
// 0.4 m wide at the centre, spans columns and rows 26.1 to 37.9. Sampled
// texel centres lie at least 2.5 texels from every edge, past FSR's
// half-texel jitter.
#[test]
fn heat_distortion_marks_the_composition_mask() {
    let Some((device, queue)) = test_support::fsr_device() else {
        return;
    };
    for antialiasing in [settings::Antialiasing::Fsr3, settings::Antialiasing::Taa] {
        heat_distortion_marks_the_composition_mask_under(&device, &queue, antialiasing);
    }
}

fn heat_distortion_marks_the_composition_mask_under(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    antialiasing: settings::Antialiasing,
) {
    use crate::heat_distortion::HeatDistortion;
    let (device, queue) = (device.clone(), queue.clone());
    let Some((mut renderer, settings)) = temporal_renderer(&device, &queue, antialiasing) else {
        return;
    };
    let settings = Settings {
        heat_distortion: true,
        ..settings
    };
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, square(-6., 8.));
    place(
        &device,
        &queue,
        &mut scene,
        square(-2.5, 0.2),
        Vec3::new(-0.4, 0.4, 0.),
    );
    place(&device, &queue, &mut scene, glass(), Vec3::ZERO);
    let heat = |corners: [[f32; 2]; 3], weight| {
        corners.map(|[x, y]| HeatDistortion {
            position: [x, y, -3.],
            displacement: [2., 0.],
            weight,
        })
    };
    let marked = heat([[-1.2, 1.2], [1.2, 1.2], [-1.2, -1.2]], 0.6);
    let unweighted = heat([[1.2, -0.2], [1.2, -1.2], [0.2, -1.2]], 0.);
    scene
        .update_heat_distortion(&queue, &[marked, unweighted].concat())
        .unwrap();
    let masks = masks(&device, &queue, (&mut renderer, &settings), &mut scene, 1.);
    assert_masks(
        &masks,
        &[
            ((14, 30), [0., 0.6], "heat over the floor"),
            ((40, 14), [0., 0.6], "heat over the floor"),
            ((29, 29), [0.4, 0.76], "heat over a blended square"),
            ((34, 34), [0.4, 0.4], "a blended square beside the heat"),
            ((22, 22), [0., 0.], "heat an opaque square hides"),
            ((48, 48), [0., 0.], "heat of weight 0"),
            ((4, 32), [0., 0.], "the floor beside the heat"),
            ((60, 4), [0., 0.], "the floor beside the heat"),
        ],
    );
}

/// A game's shader that reads no time: its surface function cuts out the
/// fragments left of `uv.x` = its parameters' `cut` or its instance's
/// data's x, whichever is larger (a masked material's coverage; an opaque
/// one ignores alpha).
pub(super) const CUTTING_SHADER: &str = r#"
struct ShaderParams {
 cut:f32,
 unused:f32,
 unused2:vec2<f32>,
}
fn material_vertex(v:MaterialVertex,ctx:VertexContext,params:ShaderParams)->MaterialVertex {
 return v;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,params:ShaderParams)->MaterialSurface {
 var out=s;
 out.base_color.a=select(s.base_color.a,0.,ctx.uv.x<max(params.cut,ctx.instance.x));
 return out;
}
"#;

/// A game's shader that reads the frame's time, without changing what it
/// draws by it.
pub(super) const TIMED_SHADER: &str = r#"
struct ShaderParams {
 unused:vec4<f32>,
}
fn material_vertex(v:MaterialVertex,ctx:VertexContext,params:ShaderParams)->MaterialVertex {
 return v;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,params:ShaderParams)->MaterialSurface {
 var out=s;
 out.emission=s.emission*select(1.,1.,ctx.time>0.);
 return out;
}
"#;

/// `wgsl`, a game's shader, added to `scene`.
pub(super) fn add_shader(scene: &mut Scene, wgsl: &str) -> crate::ShaderId {
    scene
        .add_shader(crate::ShaderSource {
            wgsl: wgsl.into(),
            label: "composition".into(),
        })
        .unwrap_or_else(|error| panic!("{error}"))
}

/// `asset` placed as `place` places it, drawn through `shader` with the
/// parameters `params`; its material and instance.
pub(super) fn shaded(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    scene: &mut Scene,
    (asset, offset): (Asset, Vec3),
    shader: crate::ShaderId,
    params: [f32; 4],
) -> (crate::MaterialId, InstanceId) {
    let (ids, instance, _) = place(device, queue, scene, asset, offset);
    let material = ids.materials[0];
    test_support::set_shader(scene, queue, material, (shader, 0.));
    scene
        .set_shader_parameters(queue, material, bytemuck::bytes_of(&params))
        .unwrap();
    (material, instance)
}

// Plausible defects (B-3 in specs/sgl3d-history.md, M-16): an opaque or
// masked material marks the transparency and composition mask for having a
// game's shader, in frames where nothing its shader reads changed; or it
// stays unmarked in a frame where its parameter block or its instance's
// data changed, or while its shader reads the time; or a write of the same
// parameters marks it; or an edit that cuts texels out of a masked
// material leaves the texels it removed unmarked. The oracle is the rule
// of M-16, from AMD's FSR documentation (super-resolution-upscaler.md 131,
// 192: the mask is for areas whose motion vectors do not match the change
// in shading): a material's shading changes where its geometry stands
// still only when its normal layers move, its shader reads the time, or
// what its shader reads (its parameters, its instances' data) differs from
// the last submitted frame's; in an edit's frame a masked material's whole
// footprint in front of the opaque depth is marked, its cut-out texels
// included. So the still shader's squares read (0, 0) in a frame after no
// edit, (0, 1) in the frame after an edit of their parameters or instance
// data and (0, 0) the frame after that; the masked square's half its edit
// cut out reads (0, 1) in the edit's frame, over the floor, and (0, 0)
// after it. A shader that reads the time is
// `a_shader_reading_the_time_marks_composition_every_frame`'s.
//
// Geometry as in `moving_opaque_surfaces_mark_fsrs_composition_mask`:
// squares 0.8 m wide at 3 m, centred 1.2 m apart, span 15.6 texels about
// columns 8.6 and 32 and rows 20.3 and 43.7. The masked square's left half,
// u < 0.5, spans columns 24.2 to 32.
#[test]
fn a_shader_surface_marks_composition_only_in_frames_its_shading_changes() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some((mut renderer, settings)) =
        temporal_renderer(&device, &queue, settings::Antialiasing::Taa)
    else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, square(-6., 8.));
    let gpu = (&device, &queue);
    let shader = add_shader(&mut scene, CUTTING_SHADER);
    let top = 0.6;
    let bottom = -0.6;
    let (opaque, instance) = shaded(
        gpu,
        &mut scene,
        (square(-3., 0.4), Vec3::new(-1.2, top, 0.)),
        shader,
        [0.; 4],
    );
    let mut cut = square(-3., 0.4);
    cut.materials[0].alpha = AlphaMode::Mask { cutoff: 0.5 };
    let (masked, _) = shaded(
        gpu,
        &mut scene,
        (cut, Vec3::new(0., bottom, 0.)),
        shader,
        [0.; 4],
    );
    let mut time = 0.;
    let mut frame = |renderer: &mut TestRenderer, scene: &mut Scene| {
        time += 1.;
        masks(&device, &queue, (renderer, &settings), scene, time)
    };
    let states = |opaque: f32, masked: f32| {
        [
            ((8, 20), [0., opaque], "the still shader's opaque square"),
            ((20, 20), [0., 0.], "the floor"),
            ((27, 44), [0., masked], "the masked square's left half"),
            ((37, 44), [0., masked], "the masked square's right half"),
        ]
    };
    // The frame that takes the parameters first set, then one after it.
    frame(&mut renderer, &mut scene);
    assert_masks(&frame(&mut renderer, &mut scene), &states(0., 0.));
    let set = |scene: &mut Scene, material, cut: f32| {
        scene
            .set_shader_parameters(&queue, material, bytemuck::bytes_of(&[cut, 0., 0., 0.]))
            .unwrap();
    };
    // Parameters edited: the opaque square's (what it draws is unchanged)
    // and the masked square's, which cuts out its left half.
    set(&mut scene, opaque, 0.25);
    set(&mut scene, masked, 0.5);
    assert_masks(&frame(&mut renderer, &mut scene), &states(1., 1.));
    assert_masks(&frame(&mut renderer, &mut scene), &states(0., 0.));
    // The same parameters written again.
    set(&mut scene, opaque, 0.25);
    set(&mut scene, masked, 0.5);
    assert_masks(&frame(&mut renderer, &mut scene), &states(0., 0.));
    // The opaque square's instance's data edited.
    scene
        .set_instance_shader_data(&queue, instance, [0.1, 0., 0., 0.])
        .unwrap();
    assert_masks(&frame(&mut renderer, &mut scene), &states(1., 0.));
    assert_masks(&frame(&mut renderer, &mut scene), &states(0., 0.));
}

// Plausible defects (M-16, U-11): a material whose `material_surface` reads
// `sun_dir`/`sun_color` stays unmarked when the view's resolved primary sun
// changes; a non-reading shader is falsely marked; a masked sun-reading
// material's cut-out half is left unmarked; an abandoned frame (no
// `finish_frame`) or a `compile` planning pass corrupts the committed sun
// history.
#[test]
fn primary_sun_changes_mark_only_reading_materials() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some((mut renderer, settings)) =
        temporal_renderer(&device, &queue, settings::Antialiasing::Taa)
    else {
        return;
    };
    const SUN_CUT_SHADER: &str = r#"
struct ShaderParams { unused:vec4<f32>, }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,params:ShaderParams)->MaterialVertex {
 return v;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,params:ShaderParams)->MaterialSurface {
 var out=s;
 let cut=select(0.,0.5,ctx.sun_color.r>1.5);
 out.base_color.a=select(s.base_color.a,0.,ctx.uv.x<cut);
 return out;
}
"#;
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, square(-6., 8.));
    let gpu = (&device, &queue);
    let reading = add_shader(&mut scene, SUN_CUT_SHADER);
    let still = add_shader(&mut scene, CUTTING_SHADER);
    let top = 0.6;
    let bottom = -0.6;
    // Left top: sun-reading opaque square (pixel 8, 20).
    shaded(
        gpu,
        &mut scene,
        (square(-3., 0.4), Vec3::new(-1.2, top, 0.)),
        reading,
        [0.; 4],
    );
    // Right top: non-reading opaque square (pixel 55, 20).
    shaded(
        gpu,
        &mut scene,
        (square(-3., 0.4), Vec3::new(1.2, top, 0.)),
        still,
        [0.; 4],
    );
    // Center bottom: sun-reading masked square (left cut-out half pixel 27, 44; right kept half 37, 44).
    let mut cut = square(-3., 0.4);
    cut.materials[0].alpha = AlphaMode::Mask { cutoff: 0.5 };
    shaded(
        gpu,
        &mut scene,
        (cut, Vec3::new(0., bottom, 0.)),
        reading,
        [0.; 4],
    );

    let output = crate::view::targets::target(&device, "sun masks frame", SIZE, gbuffer::COLOR);
    let sun_input = |illuminance: f32, cut_flag: bool| {
        let mut input = FrameInput::new(Camera {
            view: Mat4::IDENTITY,
            projection: crate::perspective(1., 1., 0.1),
            eye: Vec3::ZERO,
        });
        input.camera_cut = cut_flag;
        input.directional_lights[0] = Some(crate::DirectionalLight {
            direction: Vec3::NEG_Y,
            color: [1., 1., 1.],
            illuminance,
            shadow: None,
            ..Default::default()
        });
        input
    };
    let read_masks = |renderer: &TestRenderer| -> [Vec<f32>; 2] {
        let Some(masks) = renderer.targets().temporal_masks() else {
            let texels = (SIZE[0] * SIZE[1]) as usize;
            return [vec![0.; texels], vec![0.; texels]];
        };
        let to_f32 = |view: &wgpu::TextureView| {
            test_support::read(&device, &queue, view.texture(), 1)
                .into_iter()
                .map(|byte| f32::from(byte) / 255.)
                .collect()
        };
        [to_f32(&masks[0]), to_f32(&masks[1])]
    };
    let step = |renderer: &mut TestRenderer,
                scene: &mut Scene,
                illuminance: f32,
                cut_flag: bool,
                finish: bool| {
        let input = sun_input(illuminance, cut_flag);
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            scene,
            &input,
            &settings,
            &output,
            None,
        );
        if finish {
            queue.submit([encoder.finish()]);
            renderer.finish_frame(scene);
        } else {
            // Submit to observe what the abandoned frame actually wrote, without calling finish_frame.
            queue.submit([encoder.finish()]);
        }
        read_masks(renderer)
    };
    let states = |reading_mark: f32| {
        [
            ((8, 20), [0., reading_mark], "sun-reading opaque square"),
            ((55, 20), [0., 0.], "non-reading opaque square"),
            ((20, 20), [0., 0.], "plain floor"),
            (
                (27, 44),
                [0., reading_mark],
                "sun-reading masked left (cut-out) half",
            ),
            (
                (37, 44),
                [0., reading_mark],
                "sun-reading masked right (kept) half",
            ),
        ]
    };

    // Frame 0 (first frame resets history) + Frame 1 (unchanged sun): nothing marked.
    assert_masks(
        &step(&mut renderer, &mut scene, 1.0, true, true),
        &states(0.),
    );
    assert_masks(
        &step(&mut renderer, &mut scene, 1.0, false, true),
        &states(0.),
    );

    // Frame 2: primary sun crosses threshold, ABANDONED (no finish_frame).
    // Marks reading opaque and full reading masked footprint, leaves non-reading clear.
    assert_masks(
        &step(&mut renderer, &mut scene, 2.0, false, false),
        &states(1.),
    );

    // Frame 3: same changed primary sun, now FINISHED. Must still mark because Frame 2 did not finish.
    assert_masks(
        &step(&mut renderer, &mut scene, 2.0, false, true),
        &states(1.),
    );

    // Planning pass with a different sun must not disturb committed sun history.
    let planned_input = sun_input(5.0, false);
    let compilation = renderer.renderer.compile(
        &device,
        &queue,
        &mut scene,
        &mut [crate::ViewFrame {
            view: &mut renderer.view,
            input: &planned_input,
            settings: &settings,
            output: crate::ViewOutput::Texture(&output),
            timing: None,
        }],
    );
    for job in compilation.jobs {
        job.run();
    }

    // Frame 4: unchanged primary sun (2.0) after Frame 3 finished -> nothing marked.
    assert_masks(
        &step(&mut renderer, &mut scene, 2.0, false, true),
        &states(0.),
    );
}

// Plausible defects (sgl#945; M-16): an instance with a material override
// drawn with a material of its own, whose parameter block
// `set_shader_parameters` never writes, so it keeps drawing the parameters
// it was overridden under, and which `Scene::shading_changes` never names,
// so an edit of its material's parameters or of its own shader data leaves
// its pixels unmarked.
//
// The oracle is each rule: the shader cuts out the texels left of its
// parameter `cut`, so after an edit of the masked material's parameters to
// 0.5 the overridden masked square's left half shows the floor's depth,
// near / 6, and its right half its own, near / 3; and M-16 marks
// composition 1 over a material's surfaces in the frame after an edit of
// what its shader reads, and nothing the frame after that. The marks of an
// override's own edits are
// `an_override_edit_marks_its_instance_and_a_fade_what_it_leaves_and_joins`'s
// (`footprints_tests.rs`).
//
// Geometry as in `a_shader_surface_marks_composition_only_in_frames_its_shading_changes`.
#[test]
fn an_overridden_instance_follows_its_materials_shader_edits_and_is_marked_by_them() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some((mut renderer, settings)) =
        temporal_renderer(&device, &queue, settings::Antialiasing::Taa)
    else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, square(-6., 8.));
    let gpu = (&device, &queue);
    let shader = add_shader(&mut scene, CUTTING_SHADER);
    let (opaque, instance) = shaded(
        gpu,
        &mut scene,
        (square(-3., 0.4), Vec3::new(-1.2, 0.6, 0.)),
        shader,
        [0.; 4],
    );
    let mut cut = square(-3., 0.4);
    cut.materials[0].alpha = AlphaMode::Mask { cutoff: 0.5 };
    let (masked, cut_instance) = shaded(
        gpu,
        &mut scene,
        (cut, Vec3::new(0., -0.6, 0.)),
        shader,
        [0.; 4],
    );
    let tinted = |tint| {
        Some(crate::MaterialOverride {
            tint,
            ..crate::MaterialOverride::default()
        })
    };
    let over = |scene: &mut Scene, instance, over| {
        scene
            .set_instance_material_override(&queue, instance, over)
            .unwrap();
    };
    over(&mut scene, instance, tinted([0.5, 1., 0.25]));
    over(&mut scene, cut_instance, tinted([0.5, 1., 0.25]));
    let mut time = 0.;
    let mut frame = |renderer: &mut TestRenderer, scene: &mut Scene| {
        time += 1.;
        masks(&device, &queue, (renderer, &settings), scene, time)
    };
    // The opaque depth at the masked square's halves, as view distances.
    let distances = |renderer: &TestRenderer| {
        let depths = test_support::read(&device, &queue, renderer.targets().depth.texture(), 4);
        [(27, 44), (37, 44)].map(|(column, row): (u32, u32)| {
            let at = ((row * SIZE[0] + column) * 4) as usize;
            0.1 / f32::from_le_bytes(depths[at..at + 4].try_into().unwrap())
        })
    };
    let near = |distances: [f32; 2], expected: [f32; 2]| {
        assert!(
            (0..2).all(|half| (distances[half] - expected[half]).abs() < 0.01),
            "the masked square's halves at {distances:?}, expected {expected:?}"
        );
    };
    let states = |opaque: f32, masked: f32| {
        [
            ((8, 20), [0., opaque], "the overridden opaque square"),
            ((20, 20), [0., 0.], "the floor"),
            ((27, 44), [0., masked], "the masked square's left half"),
            ((37, 44), [0., masked], "the masked square's right half"),
        ]
    };
    // The frame that takes the overrides, then one after it.
    frame(&mut renderer, &mut scene);
    assert_masks(&frame(&mut renderer, &mut scene), &states(0., 0.));
    near(distances(&renderer), [3., 3.]);
    // Their materials' parameters edited: the overridden instances draw
    // them, the masked square's left half cut out.
    for (material, cut) in [(opaque, 0.25f32), (masked, 0.5)] {
        scene
            .set_shader_parameters(&queue, material, bytemuck::bytes_of(&[cut, 0., 0., 0.]))
            .unwrap();
    }
    assert_masks(&frame(&mut renderer, &mut scene), &states(1., 1.));
    near(distances(&renderer), [6., 3.]);
    assert_masks(&frame(&mut renderer, &mut scene), &states(0., 0.));
    // The overridden opaque square's shader data edited.
    scene
        .set_instance_shader_data(&queue, instance, [0.1, 0., 0., 0.])
        .unwrap();
    assert_masks(&frame(&mut renderer, &mut scene), &states(1., 0.));
    assert_masks(&frame(&mut renderer, &mut scene), &states(0., 0.));
}

// Plausible defect (B-3, M-16): a material whose shader reads the frame's
// time, and may change what it draws with it in any frame, goes unmarked in
// the frames between edits. The oracle is M-16's rule, as in
// `a_shader_surface_marks_composition_only_in_frames_its_shading_changes`:
// its square reads (0, 1) in every frame, the floor beside it (0, 0).
#[test]
fn a_shader_reading_the_time_marks_composition_every_frame() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some((mut renderer, settings)) =
        temporal_renderer(&device, &queue, settings::Antialiasing::Taa)
    else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, square(-6., 8.));
    let shader = add_shader(&mut scene, TIMED_SHADER);
    shaded(
        (&device, &queue),
        &mut scene,
        (square(-3., 0.4), Vec3::new(0., 0.6, 0.)),
        shader,
        [0.; 4],
    );
    for time in 1..=3 {
        let masks = masks(
            &device,
            &queue,
            (&mut renderer, &settings),
            &mut scene,
            f64::from(time),
        );
        assert_masks(
            &masks,
            &[
                ((32, 20), [0., 1.], "the timed shader's square"),
                ((20, 20), [0., 0.], "the floor"),
            ],
        );
    }
}

// Plausible defect (B-10 in specs/sgl3d-history.md, M-17b): glow computes
// its reactivity from its radiance in the game's light units, so the same
// glow on screen is marked differently at another exposure, and a scene lit
// in brighter units marks every glow pixel at the cap. The oracle is M-17b's
// rule, AMD's particle reactivity, max(r, g, b) times alpha
// (particlerender.hlsl 249-254), of the glow's light as the frame shows it:
// its radiance times the frame's exposure multiplier, 2^stops, which FSR
// and the tone map apply. A glow of (0.2, 0.1, 0.05) at alpha 0.5 and
// stops 0, and one of 4 times that at stops -2, add the same light to the
// displayed frame, and both read reactive 0.2 x 0.5 = 0.1 and transparency
// and composition 0; a glow of 0.5 at alpha 1 and stops 1 reads the cap,
// 0.9. A quad at 3 m covers the whole view, over the floor at 6 m.
#[test]
fn glow_marks_reactivity_by_what_it_adds_to_the_displayed_frame() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some((mut renderer, settings)) =
        temporal_renderer(&device, &queue, settings::Antialiasing::Taa)
    else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, square(-6., 8.));
    let cases = [
        ([0.2, 0.1, 0.05, 0.5], 0., 0.1),
        ([0.8, 0.4, 0.2, 0.5], -2., 0.1),
        ([0.5, 0.5, 0.5, 1.], 1., 0.9),
    ];
    for (index, (color, stops, reactive)) in cases.into_iter().enumerate() {
        let glow = [[-200., -200., -3.], [600., -200., -3.], [-200., 600., -3.]].map(|position| {
            crate::effects::Glow {
                uv: [0.; 2],
                position,
                color,
                kind: crate::effects::GlowKind::Uniform,
                soft_distance: 0.,
            }
        });
        scene
            .update_effects(&device, &queue, &[crate::effects::GlowBatch::new(&glow)])
            .unwrap();
        let masks = exposed_masks(
            &device,
            &queue,
            (&mut renderer, &settings),
            &mut scene,
            (index as f64, stops),
        );
        assert_masks(
            &masks,
            &[(
                (32, 32),
                [reactive, 0.],
                &format!("glow {color:?} at {stops} stops"),
            )],
        );
    }
}

/// A blended square of `alpha` at `z`, `half` metres from its centre to
/// each side, whose reactivity is its alpha (it does not keep its
/// specular).
fn pane(z: f32, half: f32, alpha: f32) -> Asset {
    let mut pane = square(z, half);
    pane.materials[0].base = [0.2, 0.9, 0.3, alpha];
    pane.materials[0].alpha = AlphaMode::Blend {
        receives_screen_space_reflections: false,
        keeps_specular: false,
    };
    pane
}

// Plausible defect (B-13 in specs/sgl3d-history.md, U-10): overlapping
// reactive writers raise a pixel's reactivity above the 0.9 AMD's FSR
// documentation recommends as its maximum ("Reactive mask": a value near 1
// does not give good results), though each draw is capped (two panes of
// 0.9 gave 0.99). The oracle is that cap and the union of AMD's FSR sample
// (fsrapirendermodule.cpp, `m (1 - mask) + mask`), taken in units of the
// cap, U-10's rule: reactivity r over a pixel's s gives r + s (1 - r / 0.9).
// Two panes of alpha 0.9 read 0.9; two of 0.5 read 0.5 + 0.5 (1 - 0.5 /
// 0.9) = 0.722; a pane of 0.9 before a glow at the cap reads 0.9. Their
// transparency and composition keep AMD's union: 0.99, 0.75 and the pane's
// 0.9 (glow writes none).
//
// The camera at the origin looks down -Z with cot(0.5) = 1.830: a square
// `half` metres from its centre at 2 m, centred at (x, y), and one 1.25
// times as large and as far out at 2.5 m cover the same texels, centred at
// column 32 + 29.3 x and row 32 - 29.3 y, 5.9 texels from their centre to
// each side: the pairs at (-0.6, 0.4) and (0.6, 0.4) about (14.4, 20.3)
// and (49.6, 20.3). The pane at (0, -0.5) spans columns 26.1 to 37.9 and
// rows 40.8 to 52.5; the glow behind it at 3 m, x from -0.3 to 0.3 and y
// from -1.2 to -0.3, columns 26.1 to 37.9 and rows 37.9 to 55.4.
#[test]
fn overlapping_reactive_writers_stay_within_amds_cap() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some((mut renderer, settings)) =
        temporal_renderer(&device, &queue, settings::Antialiasing::Taa)
    else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, square(-6., 8.));
    for (x, y, alpha) in [(-0.6, 0.4, 0.9), (0.6, 0.4, 0.5)] {
        place(
            &device,
            &queue,
            &mut scene,
            pane(-2., 0.2, alpha),
            Vec3::new(x, y, 0.),
        );
        place(
            &device,
            &queue,
            &mut scene,
            pane(-2.5, 0.25, alpha),
            Vec3::new(1.25 * x, 1.25 * y, 0.),
        );
    }
    place(
        &device,
        &queue,
        &mut scene,
        pane(-2., 0.2, 0.9),
        Vec3::new(0., -0.5, 0.),
    );
    let glow = [
        (-0.3, -1.2),
        (0.3, -1.2),
        (0.3, -0.3),
        (-0.3, -1.2),
        (0.3, -0.3),
        (-0.3, -0.3),
    ]
    .map(|(x, y)| crate::effects::Glow {
        uv: [0.; 2],
        position: [x, y, -3.],
        color: [2., 2., 2., 1.],
        kind: crate::effects::GlowKind::Uniform,
        soft_distance: 0.,
    });
    scene
        .update_effects(&device, &queue, &[crate::effects::GlowBatch::new(&glow)])
        .unwrap();
    let masks = masks(&device, &queue, (&mut renderer, &settings), &mut scene, 1.);
    assert_masks(
        &masks,
        &[
            ((14, 20), [0.9, 0.99], "two panes of alpha 0.9"),
            (
                (50, 20),
                [0.5 + 0.5 * (1. - 0.5 / 0.9), 0.75],
                "two panes of alpha 0.5",
            ),
            (
                (32, 46),
                [0.9, 0.9],
                "a pane of alpha 0.9 before a glow at the cap",
            ),
            ((32, 32), [0., 0.], "the floor"),
        ],
    );
}

// Guards U-12 / M-11 (`specs/sgl3d-history.md`). Plausible defect: a blended
// receiver of screen-space reflections that owns the surface at its pixel
// (having written its own depth and motion in `receiver_fs`, M-12) still marks
// the reactive or transparency-and-composition masks every frame, collapsing
// FSR3 accumulation and disabling TAA's resting hold across the entire water
// surface and its 3x3 shoreline; or conversely a second receiver behind the
// nearest receiver (which did not write depth/motion) goes unmarked.
//
// Geometry as in `overlapping_reactive_writers_stay_within_amds_cap`:
// - Left (-0.6, 0.4): a single receiver at z=-2 (alpha 0.4) -> owns surface,
//   reads (0.0, 0.0) at (14, 20).
// - Right (0.6, 0.4): a plain non-receiver blended square at z=-2 (alpha 0.4)
//   -> writes no motion, reads (0.4, 0.4) at (50, 20).
// - Bottom (0.0, -0.5): a nearest receiver at z=-2 (alpha 0.4) in front of a
//   second receiver at z=-2.5 (alpha 0.4, scaled 1.25x to cover the same
//   texels): the nearest owns the surface and contributes (0, 0), while the
//   receiver behind it does not own the surface and contributes (0.4, 0.4)
//   at (32, 46).
#[test]
fn a_surface_owning_receiver_leaves_masks_clear_while_receivers_behind_it_mark_them() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let Some((mut renderer, settings)) =
        temporal_renderer(&device, &queue, settings::Antialiasing::Taa)
    else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    test_support::add_static(&device, &queue, &mut scene, square(-6., 8.));
    let make_pane = |z, half, receives| {
        let mut asset = pane(z, half, 0.4);
        asset.materials[0].alpha = AlphaMode::Blend {
            receives_screen_space_reflections: receives,
            keeps_specular: false,
        };
        asset
    };
    place(
        &device,
        &queue,
        &mut scene,
        make_pane(-2., 0.2, true),
        Vec3::new(-0.6, 0.4, 0.),
    );
    place(
        &device,
        &queue,
        &mut scene,
        make_pane(-2., 0.2, false),
        Vec3::new(0.6, 0.4, 0.),
    );
    place(
        &device,
        &queue,
        &mut scene,
        make_pane(-2., 0.2, true),
        Vec3::new(0., -0.5, 0.),
    );
    place(
        &device,
        &queue,
        &mut scene,
        make_pane(-2.5, 0.25, true),
        Vec3::new(0., -0.625, 0.),
    );
    let masks = masks(&device, &queue, (&mut renderer, &settings), &mut scene, 1.);
    assert_masks(
        &masks,
        &[
            ((14, 20), [0., 0.], "a surface-owning receiver of alpha 0.4"),
            ((50, 20), [0.4, 0.4], "a plain blended square of alpha 0.4"),
            (
                (32, 46),
                [0.4, 0.4],
                "a receiver behind the surface-owning receiver",
            ),
        ],
    );
}
