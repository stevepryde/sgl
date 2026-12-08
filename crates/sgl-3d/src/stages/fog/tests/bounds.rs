//! The froxel columns' depth bounds in real frames (D-179): behind an
//! opaque wall the columns stop, and the wall, a blended surface in front
//! of it and the sky beside it are fogged as in a frame whose columns all
//! run whole; and froxels a hidden wall uncovers take the frame's medium at
//! once.
use super::*;

/// The wall's view depth: `.95` of the way through its slice of a 60 m
/// volume, so the slice after it carries nearly half of what it reads.
const WALL_DEPTH: f32 = 10.64;
const WALL_COLOUR: [f32; 4] = [1., 0.6, 0.3, 1.];
/// A pixel of the wall alone, twelve pixels (and froxel columns) inside its
/// right edge, more than the bounds spread.
const WALL_PIXEL: [u32; 2] = [60, 45];
/// A pixel of the square in front of the wall.
const FRONT_PIXEL: [u32; 2] = [34, 45];

fn blended(mut square: crate::asset::Asset) -> crate::asset::Asset {
    square.materials[0].alpha = crate::AlphaMode::Blend {
        receives_screen_space_reflections: false,
        keeps_specular: false,
    };
    square
}

/// A wall over the frame's whole height from its left edge to a little
/// left of its middle, the rest of the frame sky.
fn wall() -> crate::asset::Asset {
    unlit_square(Vec3::new(-8., 0., -WALL_DEPTH), 7., WALL_COLOUR)
}

/// A medium that scatters the hemisphere fill over a coloured backdrop, so
/// the fog both dims what lies behind it and adds light of its own.
fn lit_fog() -> FrameInput {
    let mut frame = input(Fog {
        density: 0.05,
        length: 60.,
        ambient: 1.,
        ..Fog::default()
    });
    frame.hemisphere_light = HemisphereLight {
        sky_color: [0.4, 0.5, 0.7],
        ground_color: [0.4, 0.5, 0.7],
        intensity: 1.,
    };
    frame.backdrop = Backdrop::Color([0.2, 0.3, 0.45]);
    frame
}

fn show(scene: &mut Scene, queue: &wgpu::Queue, instance: crate::InstanceId, visible: bool) {
    let mut state = *scene.instance(instance).unwrap();
    state.visible = visible;
    scene.set_instance(queue, instance, state).unwrap();
}

/// The froxel column under `pixel`'s centre.
fn column(size: [u32; 3], pixel: [u32; 2]) -> [u32; 2] {
    [0, 1].map(|axis| ((pixel[axis] as f32 + 0.5) / SIZE[axis] as f32 * size[axis] as f32) as u32)
}

fn froxel(volume: &[[f32; 4]], size: [u32; 3], column: [u32; 2], slice: u32) -> [f32; 4] {
    volume[((slice * size[1] + column[1]) * size[0] + column[0]) as usize]
}

// Defects: a column bound that stops short of what a pixel reads (too few
// guard slices, a depth unprojected wrongly), that bounds a column whose
// footprint holds sky, or that leaves the filter, the integration or the
// history reading froxels the injection skipped; and a bound that never
// applies, which would pass every parity below. The oracle for the frame is
// the same frame without an opaque surface, whose columns all run whole:
// the wall drawn as a blended surface of alpha 1 writes no depth and shows
// the same colour through the same fog, a blended square in front shows
// the same whichever wall is behind it, and the sky does not depend on the
// wall at all. The oracle for the bound is the wall's place: a froxel 24 m
// deep in a column the wall covers at 10.64 m holds no medium, while one
// in front of the wall and one as deep under the sky hold the frame's.
// Three frames each, so the froxels at the bound have reprojected.
#[test]
fn a_wall_bounds_its_columns_and_leaves_the_frame_as_whole_columns_do() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let (_, opaque) = test_support::add_static(&device, &queue, &mut scene, wall());
    let (_, see_through) = test_support::add_static(&device, &queue, &mut scene, blended(wall()));
    test_support::add_static(
        &device,
        &queue,
        &mut scene,
        blended(unlit_square(
            Vec3::new(-3., 0., -WALL_DEPTH / 2.),
            1.,
            [0.3, 0.9, 0.5, 1.],
        )),
    );
    let frame = lit_fog();
    let size = froxels(QUALITY, SIZE, device.limits().max_texture_dimension_3d);
    let mut frames = |bounded: bool, atmosphere: bool| {
        show(&mut scene, &queue, opaque, bounded);
        show(&mut scene, &queue, see_through, !bounded);
        let renderer = render(
            &device,
            &queue,
            &mut scene,
            &frame,
            &settings(atmosphere),
            3,
        );
        let composite = texels(&read(&device, &queue, &renderer.targets().composite));
        let written = atmosphere.then(|| texels(&read(&device, &queue, renderer.fog_volumes()[0])));
        (composite, written)
    };
    let (clear, _) = frames(true, false);
    let (bounded, bounded_froxels) = frames(true, true);
    let (whole, whole_froxels) = frames(false, true);
    let [bounded_froxels, whole_froxels] = [bounded_froxels, whole_froxels].map(Option::unwrap);

    let texel = |pixel: [u32; 2]| (pixel[1] * SIZE[0] + pixel[0]) as usize;
    let same = |name: &str, index: usize| {
        for channel in 0..3 {
            let (bounded, whole) = (bounded[index][channel], whole[index][channel]);
            assert!(
                (bounded - whole).abs() <= 2e-3 * whole + 1e-3,
                "{name} texel {index} channel {channel}: {bounded} behind bounded columns \
                 against {whole} behind whole ones"
            );
        }
    };
    assert!(
        (0..3)
            .all(|channel| (clear[texel(WALL_PIXEL)][channel] - WALL_COLOUR[channel]).abs() < 1e-3),
        "the wall's pixel does not show the wall: {:?}",
        clear[texel(WALL_PIXEL)]
    );
    assert!(
        (bounded[texel(WALL_PIXEL)][0] - clear[texel(WALL_PIXEL)][0]).abs() > 0.05,
        "the fog left the wall as it was"
    );
    same("the wall's", texel(WALL_PIXEL));
    same("the front square's", texel(FRONT_PIXEL));
    // The sky is every texel of the backdrop's colour, those next to the
    // wall's edge among them.
    let sky_colour = clear[texel([SIZE[0] - 1, 0])];
    let is_sky = |index: usize| clear[index] == sky_colour;
    let mut beside = 0;
    for index in 0..clear.len() {
        if !is_sky(index) {
            continue;
        }
        same("the sky's", index);
        beside += usize::from(index % SIZE[0] as usize > 0 && !is_sky(index - 1));
    }
    assert!(
        beside >= SIZE[1] as usize,
        "only {beside} sky texels lie next to the wall"
    );

    let density = frame.fog.density;
    let [covered, open] = [WALL_PIXEL, [130, 45]].map(|pixel| column(size, pixel));
    // Slice 40 centres on 60 (40.5 / 64)^2 = 24 m, slice 20 on 6.2 m.
    for (name, volume, column, slice, holds) in [
        ("behind the wall", &bounded_froxels, covered, 40, false),
        ("in front of the wall", &bounded_froxels, covered, 20, true),
        ("under the sky", &bounded_froxels, open, 40, true),
        ("behind the blended wall", &whole_froxels, covered, 40, true),
    ] {
        let extinction = froxel(volume, size, column, slice)[3];
        assert!(
            if holds {
                extinction > 0.9 * density
            } else {
                extinction == 0.
            },
            "the froxel {name} holds an extinction of {extinction} in a medium of {density}"
        );
    }
}

// Defect: a froxel a moved or hidden surface uncovers blends the frame's
// medium into the history of a froxel no frame lit, which holds nothing,
// so the uncovered medium fades in over tens of frames at the volume's 0.9
// blend (a tenth of its density in the first). The oracle is the medium: a
// froxel 24 m deep behind a wall at 10.64 m holds none of it while the wall
// stands, and the frame after the wall goes it holds the frame's uniform
// density.
#[test]
fn a_froxel_a_wall_uncovers_takes_the_medium_at_once() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let (_, instance) = test_support::add_static(&device, &queue, &mut scene, wall());
    let frame = lit_fog();
    let settings = settings(true);
    let size = froxels(QUALITY, SIZE, device.limits().max_texture_dimension_3d);
    let mut renderer = TestRenderer::for_test(&device, &queue, SIZE, &settings);
    let output = crate::view::targets::target(&device, "fog bounds", SIZE, gbuffer::COLOR);
    let mut extinction = |scene: &mut Scene, cut: bool| {
        let mut input = frame;
        input.camera_cut = cut;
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
        queue.submit([encoder.finish()]);
        renderer.finish_frame(scene);
        let written = texels(&read(&device, &queue, renderer.fog_volumes()[0]));
        froxel(&written, size, column(size, WALL_PIXEL), 40)[3]
    };
    extinction(&mut scene, true);
    let hidden = extinction(&mut scene, false);
    assert_eq!(hidden, 0., "the froxel behind the wall was lit");
    show(&mut scene, &queue, instance, false);
    let uncovered = extinction(&mut scene, false);
    assert!(
        uncovered > 0.9 * frame.fog.density,
        "the uncovered froxel holds an extinction of {uncovered} in a medium of {}",
        frame.fog.density
    );
}
