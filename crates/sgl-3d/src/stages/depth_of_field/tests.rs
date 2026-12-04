//! Depth of field's passes on fixture frames and depths, and its resources
//! in real frames. Its focus is observed frame by frame in the scenario
//! suite (`tests/sgl-3d/tests/scenario_depth_of_field.rs`).
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{self, DepthOfField, Settings};
use crate::shading::gbuffer;
use crate::test_support;
use crate::view::effective::DepthOfFieldFrame;
use crate::{Backdrop, Camera, FrameInput, Scene};
use glam::{Mat4, Vec3};

/// `size`'s depth target, every pixel left of column `split` at device
/// depth `depths[0]` and the rest at `depths[1]`.
fn split_depth(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: [u32; 2],
    split: u32,
    depths: [f32; 2],
) -> wgpu::TextureView {
    let depth = crate::view::targets::target(
        device,
        "depth of field fixture depth",
        size,
        wgpu::TextureFormat::Depth32Float,
    );
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("depth of field fixture depth"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                "@vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32> {{
                  let uv=vec2<f32>(f32((i<<1u)&2u),f32(i&2u));
                  return vec4(uv*2.0-1.0,0.0,1.0);
                }}
                @fragment fn fs(@builtin(position) p:vec4<f32>)->@builtin(frag_depth) f32 {{
                  return select({:?},{:?},p.x>={split}.0);
                }}",
                depths[0], depths[1]
            )
            .into(),
        ),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("depth of field fixture depth"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[],
        }),
        multiview_mask: None,
        cache: None,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    queue.submit([encoder.finish()]);
    depth
}

fn texels(bytes: &[u8]) -> Vec<[f32; 4]> {
    bytes
        .chunks_exact(8)
        .map(|texel| std::array::from_fn(|channel| test_support::half(&texel[channel * 2..])))
        .collect()
}

// Plausible defect: depth of field turning a texel of +infinity, which an
// RGBA16F frame holds where radiance passed its range on a backend that
// rounds overflow to infinity (#464) and which reaches it unclamped when
// neither TAA nor FSR ran, into NaN or spreading it as infinity: its
// prefilter and gather sum weighted colours, a weight of 0 times infinity
// is NaN, and every pixel whose disc reaches the texel would carry it. The
// frame's left part lies 0.5 m away and its right 10 m, under a lens
// focused at 10 m, blurring the near part by about 13 pixels, so tiles of
// every form (early exit on the right, the
// cheap average on the left and the weighted gather at the split) read an
// infinite texel. Oracle: RD-4's finite-output invariant over the focused
// frame.
#[test]
fn infinite_texels_focus_into_a_finite_frame() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let size = [160u32, 64];
    let inf = f32::INFINITY;
    let infinite = [
        ([10, 20], [inf, inf, inf]),
        ([30, 40], [inf, 0.5, 0.25]),
        ([78, 30], [0.25, inf, 0.5]),
        ([82, 33], [0.5, 0.25, inf]),
        ([150, 10], [inf, inf, inf]),
    ];
    let frame_texels: Vec<_> = (0..size[1])
        .flat_map(|y| (0..size[0]).map(move |x| [x, y]))
        .map(|texel| {
            let [r, g, b] = infinite
                .iter()
                .find(|(at, _)| *at == texel)
                .map_or([0.2, 0.1, 0.05], |(_, color)| *color);
            [r, g, b, 1.]
        })
        .collect();
    let frame = test_support::hdr_texture(&device, &queue, size, &frame_texels);
    let near = 0.1;
    // Device depth is near over distance.
    let depth = split_depth(&device, &queue, size, 80, [near / 0.5, near / 10.]);
    let lens = DepthOfFieldFrame {
        focus_distance: 10.,
        f_number: 1.,
        sensor_height: 0.012,
        focal_length: 0.05,
        rings: 4,
    };
    let uniform = super::DepthOfFieldUniform::new(&lens, near, size, size);
    let mut filter = super::Filter::new(&crate::view::compile::Creator::now(&device)).now();
    let mut encoder = device.create_command_encoder(&Default::default());
    filter.dispatch(
        (&device, &queue),
        &mut encoder,
        [&frame, &depth],
        uniform,
        None,
    );
    queue.submit([encoder.finish()]);
    let output = &filter.targets.as_ref().unwrap().output;
    let focused = texels(&test_support::read(&device, &queue, output.texture(), 8));
    let non_finite: Vec<_> = focused
        .iter()
        .enumerate()
        .filter(|(_, texel)| !texel.iter().all(|value| value.is_finite()))
        .map(|(index, texel)| (index as u32 % size[0], index as u32 / size[0], *texel))
        .collect();
    assert!(
        non_finite.is_empty(),
        "{} non-finite pixels, first {:?}",
        non_finite.len(),
        non_finite.first()
    );
}

// Plausible defects: a view that never turns depth of field on still
// creates its pipelines or targets, or one that turns it off keeps its
// full- and half-size targets (the spec: off, it holds no target). The
// oracle is the stage's own holdings after real frames: none before it
// runs, a focused frame while it runs, none after a frame with it off.
#[test]
fn depth_of_field_holds_targets_only_while_it_runs() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let size = [64u32, 48];
    let off = Settings {
        antialiasing: settings::Antialiasing::Off,
        bloom: settings::Bloom::Off,
        atmosphere: false,
        ..Settings::default()
    };
    let on = Settings {
        depth_of_field: DepthOfField::Medium,
        ..off
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &off);
    assert!(
        renderer.view.depth_of_field.0.ready().is_none(),
        "a view created with depth of field off made its pipelines"
    );
    let mut scene = Scene::new(&device, &queue);
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., size[0] as f32 / size[1] as f32, 0.1),
        eye: Vec3::ZERO,
    });
    input.backdrop = Backdrop::Color([0.5; 3]);
    let output =
        crate::view::targets::target(&device, "depth of field frames", size, gbuffer::COLOR);
    let mut frame = |settings: &Settings, renderer: &mut TestRenderer| {
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            &mut scene,
            &input,
            settings,
            &output,
            None,
        );
        queue.submit([encoder.finish()]);
        renderer.finish_frame(&mut scene);
    };
    frame(&off, &mut renderer);
    assert!(renderer.view.depth_of_field.output().is_none());
    frame(&on, &mut renderer);
    let focused = renderer.view.depth_of_field.output().expect("it ran");
    assert_eq!(
        [focused.texture().width(), focused.texture().height()],
        size
    );
    frame(&off, &mut renderer);
    assert!(
        renderer.view.depth_of_field.output().is_none(),
        "the targets outlived depth of field"
    );
}

// Plausible defect: motion blur keeps a bind group for each frame view it
// blurred, and depth of field makes a new focused frame each time it turns
// on and lets it go each time it turns off, so a game toggling it (a photo
// mode entered and left) grows motion blur's groups without end and keeps
// every focused frame they bind alive. The oracle is the count the cache
// is for: one frame view blurred at a time, so after toggling depth of
// field on and off three times under motion blur the cache holds what the
// last frame bound, at most one group.
#[test]
fn toggling_depth_of_field_keeps_motion_blurs_groups_bounded() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let size = [64u32, 48];
    let off = Settings {
        antialiasing: settings::Antialiasing::Off,
        bloom: settings::Bloom::Off,
        atmosphere: false,
        motion_blur: settings::MotionBlur::Full,
        ..Settings::default()
    };
    let on = Settings {
        depth_of_field: DepthOfField::Medium,
        ..off
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &off);
    let mut scene = Scene::new(&device, &queue);
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., size[0] as f32 / size[1] as f32, 0.1),
        eye: Vec3::ZERO,
    });
    input.backdrop = Backdrop::Color([0.5; 3]);
    let output =
        crate::view::targets::target(&device, "depth of field frames", size, gbuffer::COLOR);
    for settings in [&off, &off, &on, &off, &on, &off, &on, &off] {
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render(
            &device,
            &queue,
            &mut encoder,
            &mut scene,
            &input,
            settings,
            &output,
            None,
        );
        queue.submit([encoder.finish()]);
        renderer.finish_frame(&mut scene);
    }
    let groups = renderer.view.motion_blur.cached_groups();
    assert!(groups <= 1, "motion blur keeps {groups} groups");
}

/// A square facing +Z at depth `z` from x = `left` to `right` metres and
/// `half` metres above and below the view's centre, drawn with `material`.
fn square(
    left: f32,
    right: f32,
    half: f32,
    z: f32,
    material: crate::asset::Material,
) -> crate::asset::Asset {
    let mut asset = test_support::cube();
    asset.meshes[0] = crate::asset::CpuMesh {
        vertices: [(left, -half), (right, -half), (right, half), (left, half)]
            .map(|(x, y)| crate::asset::Vertex {
                uv1: [0.0; 2],
                tangent: [0.; 4],
                lightmap_bounds: [0., 0., 1., 1.],
                lightmap_uv: [0.; 2],
                position: [x, y, z],
                normal: [0., 0., 1.],
                uv: [0.; 2],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    };
    asset.materials = vec![material];
    asset
}

// Plausible defect: depth of field reads the surface depth, which is the
// opaque depth unless the receiver pass draws the scene's receivers over
// it, and that pass runs only for the stages the effective configuration
// names; without depth of field among them a receiver (glass, water) in
// front of an in-focus floor is focused at the floor's depth, sharp, when
// no screen-space method, TAA, FSR or motion blur runs. The oracle is the
// thin lens: a dark receiver 1 m ahead of a lens focused at 4 m, over a
// white floor at 4 m, blurs by about 7 pixels, so the floor's pixels beside
// its edge darken; focused at the floor's depth it would leave them as they
// are.
#[test]
fn a_receiver_is_focused_at_its_own_depth() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let size = [96u32, 64];
    let settings = Settings {
        antialiasing: settings::Antialiasing::Off,
        bloom: settings::Bloom::Off,
        atmosphere: false,
        ambient_occlusion: settings::AmbientOcclusionQuality::Off,
        screen_space_reflections: settings::ScreenSpaceReflections::Off,
        depth_of_field: DepthOfField::Medium,
        ..Settings::default()
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut scene = Scene::new(&device, &queue);
    let unlit = |base| crate::asset::Material {
        base,
        unlit: true,
        ..Default::default()
    };
    test_support::add_static(
        &device,
        &queue,
        &mut scene,
        square(-8., 8., 8., -4., unlit([1.; 4])),
    );
    let receiver = crate::asset::Material {
        alpha: crate::AlphaMode::Blend {
            receives_screen_space_reflections: true,
            keeps_specular: false,
        },
        ..unlit([0., 0., 0., 0.95])
    };
    // The left half of the view, 1 m ahead.
    test_support::add_static(
        &device,
        &queue,
        &mut scene,
        square(-2., 0., 2., -1., receiver),
    );
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., size[0] as f32 / size[1] as f32, 0.1),
        eye: Vec3::ZERO,
    });
    input.backdrop = Backdrop::Color([0.5; 3]);
    // At cot(0.5) = 1.83 the focal length is 0.183 m; the receiver's circle
    // of confusion is f² |1 − 4| / (N (4 − f) h) × 64 px ≈ 8.4 px across.
    input.depth_of_field = crate::DepthOfFieldParameters {
        focus_distance: 4.,
        f_number: 1.,
        sensor_height: 0.2,
    };
    let output =
        crate::view::targets::target(&device, "depth of field frames", size, gbuffer::COLOR);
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
    let read =
        |view: &wgpu::TextureView| texels(&test_support::read(&device, &queue, view.texture(), 8));
    let composite = read(&renderer.targets().composite);
    let focused = read(renderer.view.depth_of_field.output().expect("it ran"));
    let row = size[1] / 2;
    // The receiver's edge is at the view's centre column; the floor's
    // first pixel beside it.
    let beside = (row * size[0] + size[0] / 2) as usize;
    assert!(
        composite[beside][0] > 0.9,
        "the floor beside the receiver is {:?} before focusing",
        composite[beside]
    );
    assert!(
        focused[beside][0] < 0.9 * composite[beside][0],
        "the floor beside the 1 m receiver is {:?} focused, {:?} before",
        focused[beside],
        composite[beside]
    );
}

/// Metres along the view to the fixtures' plane of focus.
const FOCUS: f32 = 10.;
/// The fixtures' near plane.
const NEAR: f32 = 0.1;

/// The lens, focused at `FOCUS`, under which a point `z` metres ahead blurs
/// by a radius of `coc` half-size pixels in a frame `height` pixels high:
/// the thin lens's diameter on the sensor, f² |z − focus| / (N z (focus −
/// f)), over the sensor's height times the frame's, a quarter of which is
/// that radius, solved for the f-number N.
fn lens_blurring(z: f32, coc: f32, height: u32) -> DepthOfFieldFrame {
    let (focal_length, sensor_height) = (0.05f32, 0.012f32);
    DepthOfFieldFrame {
        focus_distance: FOCUS,
        f_number: focal_length * focal_length * (z - FOCUS).abs() * height as f32
            / (4. * z * (FOCUS - focal_length) * sensor_height * coc),
        sensor_height,
        focal_length,
        rings: 4,
    }
}

/// A frame of `size` whose texels alternate between 1 and 0 along both
/// axes, one pixel each.
fn checkerboard(size: [u32; 2]) -> Vec<[f32; 4]> {
    (0..size[1])
        .flat_map(|y| (0..size[0]).map(move |x| [x, y]))
        .map(|[x, y]| {
            let value = ((x + y) % 2) as f32;
            [value, value, value, 1.]
        })
        .collect()
}

/// Runs `filter`'s passes over `frame` and `depth` through `lens`.
fn focus(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    filter: &mut super::Filter,
    [frame, depth]: [&wgpu::TextureView; 2],
    lens: &DepthOfFieldFrame,
) {
    let size = frame.texture().size();
    let size = [size.width, size.height];
    let uniform = super::DepthOfFieldUniform::new(lens, NEAR, size, size);
    let mut encoder = device.create_command_encoder(&Default::default());
    filter.dispatch((device, queue), &mut encoder, [frame, depth], uniform, None);
    queue.submit([encoder.finish()]);
}

// Plausible defect: the prepass's ring taps filtering the frame with the
// hardware sampler before any bound acts, so a tap whose footprint holds a
// texel of +infinity (which the frame holds unclamped when neither TAA nor
// FSR ran, #464) reads infinity, bounded afterwards to the whole of 65504
// whatever the texel's weight, or NaN where the filter multiplies it by 0
// or subtracts it from itself, which a `max` may or may not turn to 0: the
// blur around one over-range pixel is then four times too bright, or black.
// Oracle: the scene colour contract (an infinite texel reads as 65504) and
// Wicked's prefilter, by hand: in a tile that gathers, a half-size pixel on
// the plane of focus has a ring of radius 0, so each of its 8 taps is the
// bilinear filter at the corner its 2x2 frame pixels share, their mean with
// weights of exactly 1/4, and its prefilter is (centre + 8 means) / 9, the
// centre the lower right of the four. The frame's left 16 columns lie 5 m
// ahead and blur by 4 half-size pixels, so every tile gathers; infinite
// texels stand in each of a block's four places on the plane of focus.
// Within binary16's precision; and RD-4's finite output over the focused
// frame.
#[test]
fn an_infinite_texel_is_prefiltered_as_the_bound_it_reads_as() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let size = [64u32, 64];
    let inf = f32::INFINITY;
    // One in each place of a 2x2 block, one block holding two, and one of a
    // single infinite channel.
    let infinite = [
        ([32, 8], [inf, inf, inf]),
        ([41, 8], [inf, inf, inf]),
        ([48, 17], [inf, inf, inf]),
        ([57, 17], [inf, inf, inf]),
        ([32, 40], [inf, inf, inf]),
        ([33, 41], [inf, inf, inf]),
        ([48, 40], [0.5, inf, 0.125]),
    ];
    let texel = |at: [u32; 2], infinity: f32| -> [f32; 3] {
        infinite
            .iter()
            .find(|(place, _)| *place == at)
            .map_or([0.25, 0.5, 0.125], |(_, color)| {
                color.map(|value| if value == inf { infinity } else { value })
            })
    };
    let frame_texels: Vec<_> = (0..size[1])
        .flat_map(|y| (0..size[0]).map(move |x| [x, y]))
        .map(|at| {
            let [r, g, b] = texel(at, inf);
            [r, g, b, 1.]
        })
        .collect();
    let frame = test_support::hdr_texture(&device, &queue, size, &frame_texels);
    let depth = split_depth(&device, &queue, size, 16, [NEAR / 5., NEAR / FOCUS]);
    let mut filter = super::Filter::new(&crate::view::compile::Creator::now(&device)).now();
    focus(
        &device,
        &queue,
        &mut filter,
        [&frame, &depth],
        &lens_blurring(5., 4., size[1]),
    );
    let targets = filter.targets.as_ref().unwrap();
    let prefilter = texels(&test_support::read(
        &device,
        &queue,
        targets.prefilter.texture(),
        8,
    ));
    let mut failures = Vec::new();
    // The half-size pixels of frame columns 24 and up, clear of the near
    // part's depth.
    for y in 0..size[1] / 2 {
        for x in 12..size[0] / 2 {
            let block = [[0, 0], [1, 0], [0, 1], [1, 1]]
                .map(|[dx, dy]| texel([2 * x + dx, 2 * y + dy], 65504.));
            let actual = prefilter[(y * (size[0] / 2) + x) as usize];
            for channel in 0..3 {
                let mean = block.iter().map(|texel| texel[channel]).sum::<f32>() / 4.;
                let expected = (block[3][channel] + 8. * mean) / 9.;
                let off = (actual[channel] - expected).abs();
                // NaN is off too.
                if off.is_nan() || off > expected / 512. {
                    failures.push(format!(
                        "half-size pixel {x},{y} channel {channel}: {}, by hand {expected}",
                        actual[channel]
                    ));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} prefiltered values off, first {:?}",
        failures.len(),
        failures.first()
    );
    let focused = texels(&test_support::read(
        &device,
        &queue,
        targets.output.texture(),
        8,
    ));
    let non_finite = focused
        .iter()
        .filter(|texel| !texel.iter().all(|value| value.is_finite()))
        .count();
    assert_eq!(non_finite, 0, "non-finite focused pixels");
}

// Plausible defects: a pixel on the plane of focus overwritten with the
// half-size image where nothing blurs it. Wicked's early exit stores a
// foreground coverage of 1 for a tile nothing blurs by a pixel, and its
// composite takes a pixel more than a metre behind its tile neighbourhood's
// nearest depth to the half-size image by that coverage times the
// neighbourhood's largest circle of confusion: 0.9 of an in-focus pixel
// where a part 5 m nearer blurs by 0.9, and all of the last column of a
// gathering tile, into which the median and the bilinear filter carry the
// coverage of 1 from the early-exit tile beside it. Oracle: the thin lens.
// A point on the plane of focus images as a point, and a nearer part
// spreads over it by its own radius and no farther, so an in-focus pixel
// past that radius, and past the 4 frame pixels the half-size passes
// resample across, is its texel of the frame, exactly: a checkerboard of
// one-pixel squares, which any share of a half-size image changes.
#[test]
fn an_in_focus_pixel_no_blur_reaches_is_its_frame_texel() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut filter = super::Filter::new(&crate::view::compile::Creator::now(&device)).now();
    let mut failures = Vec::new();
    // The frame's width, the column the near part ends at, and its radius
    // in half-size pixels: a slight blur within the in-focus part's own
    // tile; and a blur two tiles from a tile nothing reaches, whose
    // neighbour gathers.
    for (width, split, coc) in [(96u32, 40u32, 0.9f32), (160, 16, 4.)] {
        let size = [width, 64];
        let frame_texels = checkerboard(size);
        let frame = test_support::hdr_texture(&device, &queue, size, &frame_texels);
        let depth = split_depth(&device, &queue, size, split, [NEAR / 5., NEAR / FOCUS]);
        focus(
            &device,
            &queue,
            &mut filter,
            [&frame, &depth],
            &lens_blurring(5., coc, size[1]),
        );
        let output = &filter.targets.as_ref().unwrap().output;
        let focused = texels(&test_support::read(&device, &queue, output.texture(), 8));
        let reach = split + (2. * coc).ceil() as u32 + 4;
        let changed: Vec<_> = (reach..size[0])
            .filter(|x| {
                (0..size[1]).any(|y| {
                    let index = (y * size[0] + x) as usize;
                    focused[index] != frame_texels[index]
                })
            })
            .collect();
        if !changed.is_empty() {
            failures.push(format!(
                "a near part blurring by {coc} to column {split}: in-focus pixels changed in \
                 {} columns, {:?} to {:?}",
                changed.len(),
                changed.first(),
                changed.last()
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// Plausible defects: a tile form that shows. Wicked copies a tile nothing
// blurs by a half-size pixel and blends each pixel into the half-size image
// by its circle of confusion from 0, so a plane blurring by 0.95 shows 95%
// of a copy that keeps one frame pixel in four (a one-pixel checkerboard
// turns to one of its two colours), and a plane blurring by 1.05, whose
// tiles gather, shows the average: a step of half the range between tiles
// either side of the threshold. Oracles, over a plane of one-pixel squares
// blurring by 0.325 to 1.275 half-size pixels in steps of 0.05: under one
// frame pixel of radius (0.5; Filament's MAX_IN_FOCUS_COC) the frame is
// unchanged, texel for texel; no blur creates or loses light, so the mean
// stays the checkerboard's 0.5, within the 1/18 that Wicked's prefilter,
// whose centre tap is one frame pixel at 1/9 of the weight, can move it;
// and the blend runs from the frame to the blur over that half pixel
// (Filament's cocToAlpha), a tenth of the range in a step, so no pixel
// moves by more than twice that between steps.
#[test]
fn a_slight_blur_blends_in_without_a_step_or_a_change_of_mean() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let size = [64u32, 64];
    let frame_texels = checkerboard(size);
    let frame = test_support::hdr_texture(&device, &queue, size, &frame_texels);
    let depth = split_depth(&device, &queue, size, 0, [NEAR / 5., NEAR / 5.]);
    let mut filter = super::Filter::new(&crate::view::compile::Creator::now(&device)).now();
    let mut previous: Option<(f32, Vec<[f32; 4]>)> = None;
    let mut failures = Vec::new();
    for step in 0..20 {
        let coc = 0.325 + 0.05 * step as f32;
        focus(
            &device,
            &queue,
            &mut filter,
            [&frame, &depth],
            &lens_blurring(5., coc, size[1]),
        );
        let output = &filter.targets.as_ref().unwrap().output;
        let focused = texels(&test_support::read(&device, &queue, output.texture(), 8));
        if coc < 0.5 && focused != frame_texels {
            failures.push(format!("a radius of {coc}: the frame changed"));
        }
        let mean = focused.iter().map(|texel| texel[0]).sum::<f32>() / focused.len() as f32;
        if (mean - 0.5).abs() > 1. / 18. + 0.01 {
            failures.push(format!("a radius of {coc}: mean {mean}"));
        }
        if let Some((before, previous)) = &previous {
            let moved = focused
                .iter()
                .zip(previous)
                .map(|(a, b)| (a[0] - b[0]).abs())
                .fold(0f32, f32::max);
            if moved > 0.2 {
                failures.push(format!(
                    "a radius of {before} to {coc}: a pixel moved {moved}"
                ));
            }
        }
        previous = Some((coc, focused));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
