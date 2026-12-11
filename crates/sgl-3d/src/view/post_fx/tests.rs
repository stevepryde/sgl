//! What `PostFx::begin` holds and packs, at the GPU boundary, and the depth
//! history it reads (#973, #1057, #1076).
use super::*;
use crate::shading;
use crate::test_support;
use crate::view::targets::target;

const SIZE: [u32; 2] = [16, 8];
const NEAR: f32 = 0.125;

/// Each pixel's values in `format`, every row `row`.
fn texels(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    format: wgpu::TextureFormat,
    row: &[u8],
) -> wgpu::TextureView {
    let view = target(device, "fixture", SIZE, format);
    queue.write_texture(
        view.texture().as_image_copy(),
        &row.repeat(SIZE[1] as usize),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(row.len() as u32),
            rows_per_image: Some(SIZE[1]),
        },
        view.texture().size(),
    );
    view
}

fn halves(values: impl IntoIterator<Item = [f32; 4]>) -> Vec<u8> {
    let halves: Vec<u16> = values
        .into_iter()
        .flatten()
        .map(test_support::to_half)
        .collect();
    bytemuck::cast_slice(&halves).to_vec()
}

/// Draws `depths`, one per column, into `view`.
fn draw_depths(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    view: &wgpu::TextureView,
    depths: &[f32; SIZE[0] as usize],
) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fixture depth"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                "@vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32> {{
 return vec4(f32(i32(i&1u)*4-1),f32(i32(i>>1u)*4-1),0.,1.);
}}
@fragment fn fs(@builtin(position) p:vec4<f32>)->@builtin(frag_depth) f32 {{
 var depths=array<f32,{}>({});
 return depths[u32(p.x)];
}}",
                SIZE[0],
                depths.map(|depth| format!("{depth:?}")).join(",")
            )
            .into(),
        ),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("fixture depth"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[],
        }),
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: shading::gbuffer::DEPTH,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fixture depth"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view,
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
}

/// Frame `index` of the effects up to `begin` over `targets`, whose
/// receivers drew with `receivers`, finished; the textures `begin` made,
/// less those it let go, as `textures` counts them.
#[allow(clippy::too_many_arguments)]
fn frame(
    fx: &mut PostFx,
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    targets: &mut SharedTargets,
    (receivers, covered): (bool, &wgpu::TextureView),
    index: u32,
    traced: bool,
    textures: impl Fn() -> i64,
) -> i64 {
    let mut encoder = device.create_command_encoder(&Default::default());
    targets.begin_depth(device, true);
    fx.prepare(device, &mut encoder, SIZE, index, index > 0);
    let before = textures();
    fx.begin(
        device,
        queue,
        &mut encoder,
        targets,
        (receivers, covered),
        SIZE,
        Mat4::IDENTITY,
        crate::perspective(1., SIZE[0] as f32 / SIZE[1] as f32, NEAR),
        None,
        traced,
        None,
    );
    let made = textures() - before;
    queue.submit([encoder.finish()]);
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    fx.settle(true);
    targets.finish_depth();
    made
}

// Defect: holding what no effect of the frame reads. Before #973 every
// frame of TAA made and drew the normal and the material Crystal SSR traces
// from; before #1076 it held two copies of the depth under another
// projection. Oracle: wgpu's own count of the device's textures
// (`wgpu::Instance::generate_report`) around `begin`. A frame without
// Crystal SSR makes none; a frame with it one, the normal and roughness,
// which the next frame without it lets go.
#[test]
fn only_a_frame_crystal_ssr_runs_in_holds_its_inputs() {
    let Some((instance, device, queue)) = test_support::counted_device() else {
        return;
    };
    let textures = || {
        let report = instance.generate_report().unwrap();
        report.hub_report().textures.num_allocated as i64
    };
    let mut targets = SharedTargets::new(&device, &queue, SIZE, false);
    let mut fx = PostFx::new(&device, &queue, true, &Compiler::new(&device));
    let uncovered = shading::planar_coverage::none(&device, &queue);
    let made: Vec<i64> = [false, false, true, true, false]
        .into_iter()
        .zip(0..)
        .map(|(traced, index)| {
            frame(
                &mut fx,
                (&device, &queue),
                &mut targets,
                (false, &uncovered),
                index,
                traced,
                textures,
            )
        })
        .collect();
    assert_eq!(made, [0, 0, 1, 0, -1]);
}

// Plausible defects: an unlit surface or a planar reflector's taking its
// roughness as a traced one's; a blended receiver taking the flag of the
// unlit surface behind it, or being traced where it lies under that
// surface; the sky traced. The fixture is one surface per column, its
// targets written as shading/gbuffer.wgsl documents them: the octahedral
// normal, (0, 0) for +z and (1, 0) for +x, roughness in the material's red,
// and f0's alpha 0 for an unlit surface. The oracle is each column's
// authored lobe. A ray that hits an untraced surface reads its normal, so
// that must be there too.
#[test]
fn the_packed_lobe_is_untraced_where_crystal_must_not_trace() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    const FAR: f32 = NEAR / 8.;
    const CLOSE: f32 = NEAR / 4.;
    struct Column {
        /// The opaque depth, then the surface's.
        depth: [f32; 2],
        lit: bool,
        covered: bool,
        normal: [f32; 3],
        /// The traced lobe's roughness, none where it is untraced.
        traced: Option<f32>,
    }
    let (z, x) = ([0., 0., 1.], [1., 0., 0.]);
    let column = |depth, lit, covered, normal, traced| Column {
        depth,
        lit,
        covered,
        normal,
        traced,
    };
    // The G-buffer's roughness, and the receiver layer's.
    let (opaque, receiver) = (51. / 255., 0.125);
    let columns = [
        column([FAR, FAR], true, false, z, Some(opaque)),
        column([FAR, FAR], false, false, z, None),
        column([FAR, FAR], true, true, z, None),
        column([0., 0.], true, false, [0.; 3], None),
        column([FAR, CLOSE], true, false, x, Some(receiver)),
        column([FAR, CLOSE], false, false, x, Some(receiver)),
        column([0., CLOSE], false, false, x, Some(receiver)),
        column([FAR, CLOSE], false, true, x, None),
    ];
    let at = |pixel: usize| &columns[pixel % columns.len()];
    let pixels = 0..SIZE[0] as usize;
    let row = |texel: &dyn Fn(&Column) -> Vec<u8>| -> Vec<u8> {
        pixels.clone().flat_map(|pixel| texel(at(pixel))).collect()
    };

    let mut targets = SharedTargets::new(&device, &queue, SIZE, true);
    targets.begin_depth(&device, true);
    targets.normal = texels(
        &device,
        &queue,
        shading::gbuffer::NORMAL,
        &halves(pixels.clone().map(|_| [0.; 4])),
    );
    targets.material = texels(
        &device,
        &queue,
        shading::gbuffer::MATERIAL_BASE,
        &row(&|_| vec![51, 0]),
    );
    targets.f0 = texels(
        &device,
        &queue,
        shading::gbuffer::F0,
        &row(&|column| vec![0, 0, 0, if column.lit { 127 } else { 0 }]),
    );
    let covered = texels(
        &device,
        &queue,
        wgpu::TextureFormat::R8Unorm,
        &row(&|column| vec![u8::from(column.covered)]),
    );
    let surface = targets.surface.as_mut().unwrap();
    surface.receivers = texels(
        &device,
        &queue,
        shading::gbuffer::RECEIVER,
        &halves(pixels.clone().map(|_| [1., 0., receiver, 0.])),
    );
    let depths = |which: usize| std::array::from_fn(|pixel| at(pixel).depth[which]);
    draw_depths(&device, &queue, &surface.depth, &depths(1));
    draw_depths(&device, &queue, &targets.depth, &depths(0));

    let mut fx = PostFx::new(&device, &queue, false, &Compiler::new(&device));
    frame(
        &mut fx,
        (&device, &queue),
        &mut targets,
        (true, &covered),
        0,
        true,
        || 0,
    );
    let packed = fx.traced_inputs.normal_roughness().unwrap();
    let packed = test_support::read_view(&device, &queue, packed, SIZE);
    for (pixel, texel) in packed.iter().enumerate() {
        let column = at(pixel % SIZE[0] as usize);
        let name = pixel % SIZE[0] as usize % columns.len();
        for (axis, (value, expected)) in texel.iter().zip(column.normal).enumerate() {
            assert!(
                (value - expected).abs() < 1e-3,
                "column {name}: normal axis {axis} of {texel:?}, not {:?}",
                column.normal
            );
        }
        match column.traced {
            Some(roughness) => assert!(
                (texel[3] - roughness).abs() < 1e-3,
                "column {name}: roughness {}, not {roughness}",
                texel[3]
            ),
            None => assert!(texel[3] < 0., "column {name}: traced at {}", texel[3]),
        }
    }
}

// The History contract for the depths. Plausible defects: a frame rendered
// again or planned, which no one finished, taking the place of the last
// finished frame's depth, or the last frame's two depths both being written
// over; the surface's depth falling out of step with the opaque one; a view
// without temporal effects keeping a second depth. The oracle is the
// contract: the previous depth is the texture the last finished frame drew,
// and a frame never draws into it.
#[test]
fn the_previous_depth_is_the_one_the_last_finished_frame_drew() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut targets = SharedTargets::new(&device, &queue, SIZE, true);
    let drawn =
        |targets: &SharedTargets| [false, true].map(|drew| targets.surface(drew).depth.clone());
    let previous =
        |targets: &SharedTargets| [false, true].map(|drew| targets.previous_depth(drew).clone());
    targets.begin_depth(&device, true);
    let mut last = drawn(&targets);
    targets.finish_depth();
    for (attempt, finished) in [true, true, false, false, true, true]
        .into_iter()
        .enumerate()
    {
        targets.begin_depth(&device, true);
        assert!(
            previous(&targets) == last,
            "attempt {attempt}: not the last finished frame's depths"
        );
        let current = drawn(&targets);
        assert!(
            current.iter().all(|depth| !last.contains(depth)),
            "attempt {attempt} draws over them"
        );
        if finished {
            targets.finish_depth();
            last = current;
        }
    }
    targets.begin_depth(&device, false);
    assert!(targets.holds_no_previous_depth());
}
