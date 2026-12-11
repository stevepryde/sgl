//! The inputs pass at the GPU boundary (#973, #1057): what it holds and
//! writes in a frame Crystal SSR runs in and in one it does not.
use super::*;
use crate::test_support;
use glam::{DMat4, DVec4};

const SIZE: [u32; 2] = [16, 8];
const NEAR: f32 = 0.125;

fn projection() -> Mat4 {
    crate::perspective(1., SIZE[0] as f32 / SIZE[1] as f32, NEAR)
}

/// The view depth in metres of the surface in each column of the fixture's
/// G-buffer, the sky where there is none: from the near plane to the
/// effect's far plane (`FAR_PLANE`), at it and beyond it.
const COLUMNS: [Option<f32>; SIZE[0] as usize] = [
    Some(NEAR),
    Some(0.5),
    Some(1.),
    Some(4.),
    Some(33.),
    Some(100.),
    Some(1000.),
    Some(5000.),
    Some(9000.),
    Some(9999.),
    Some(FAR_PLANE),
    Some(10_001.),
    Some(20_000.),
    Some(1e6),
    None,
    Some(2.),
];

/// The surface in column `x`: with `mirrored`, of the fixture's other
/// G-buffer, whose columns run the other way.
fn column(x: u32, mirrored: bool) -> Option<f32> {
    COLUMNS[if mirrored { SIZE[0] - 1 - x } else { x } as usize]
}

/// The G-buffer's motion at a texel: current - previous UV in xy, depth
/// motion and its validity in zw. Every value is a binary16.
fn motion(x: u32, y: u32, mirrored: bool) -> [f32; 4] {
    [
        x as f32 / 64.,
        (y + 1) as f32 / 32.,
        0.25 * x as f32 + if mirrored { 8. } else { 0. },
        (y & 1) as f32,
    ]
}

const FULLSCREEN: &str =
    "@vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32> {
 return vec4(f32(i32(i&1u)*4-1),f32(i32(i>>1u)*4-1),0.,1.);
}";

/// A G-buffer holding `column`'s surfaces, at SGL3D's infinite reversed-Z
/// depth near / z (0 the sky), and `motion`.
fn gbuffer(device: &wgpu::Device, queue: &wgpu::Queue, mirrored: bool) -> SharedTargets {
    let targets = SharedTargets::new(device, queue, SIZE, false);
    let halves: Vec<u16> = (0..SIZE[1])
        .flat_map(|y| (0..SIZE[0]).map(move |x| motion(x, y, mirrored)))
        .flatten()
        .map(test_support::to_half)
        .collect();
    queue.write_texture(
        targets.motion.texture().as_image_copy(),
        bytemuck::cast_slice(&halves),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(SIZE[0] * 8),
            rows_per_image: Some(SIZE[1]),
        },
        targets.motion.texture().size(),
    );
    let depths: Vec<String> = (0..SIZE[0])
        .map(|x| format!("{:?}", column(x, mirrored).map_or(0., |z| NEAR / z)))
        .collect();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fixture depth"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                "{FULLSCREEN}
@fragment fn fs(@builtin(position) p:vec4<f32>)->@builtin(frag_depth) f32 {{
 var depths=array<f32,{}>({});
 return depths[u32(p.x)];
}}",
                SIZE[0],
                depths.join(",")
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
                view: &targets.depth,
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
    targets
}

/// Frame `index` of the effects up to the inputs pass, over `targets` and
/// `uncovered`, the planar coverage mask of a view that shows no reflector,
/// finished.
fn frame(
    fx: &mut PostFx,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    (targets, uncovered): (&SharedTargets, &wgpu::TextureView),
    index: u32,
    traced: bool,
) {
    let mut encoder = device.create_command_encoder(&Default::default());
    fx.prepare(device, &mut encoder, SIZE, index, index > 0);
    fx.begin(
        device,
        queue,
        &mut encoder,
        targets,
        (targets.surface(false), uncovered),
        SIZE,
        Mat4::IDENTITY,
        projection(),
        None,
        traced,
        None,
    );
    queue.submit([encoder.finish()]);
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    fx.settle(true);
}

/// The depth the inputs pass wrote in frame `index`, and the motion it
/// wrote in a frame Crystal SSR runs in, per texel, rows top to bottom. Its
/// targets cannot be copied from, so a pass loads them into ones that can;
/// without Crystal, the G-buffer's `motion`, which TAA reads, takes the
/// motion's place.
fn written(
    fx: &PostFx,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    index: u32,
    motion: &wgpu::TextureView,
) -> (Option<Vec<[f32; 4]>>, Vec<f32>) {
    let inputs = fx.inputs.as_ref().unwrap();
    let traced = inputs.traced.as_ref().map(|traced| &traced.motion);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("inputs readback"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                "{FULLSCREEN}
@group(0) @binding(0) var motion:texture_2d<f32>;
@group(0) @binding(1) var depth:texture_depth_2d;
struct Read {{ @location(0) motion:vec4<f32>, @location(1) depth:vec4<f32> }}
@fragment fn fs(@builtin(position) p:vec4<f32>)->Read {{
 let at=vec2<i32>(p.xy);
 return Read(textureLoad(motion,at,0),vec4(textureLoad(depth,at,0)));
}}"
            )
            .into(),
        ),
    });
    let format = wgpu::TextureFormat::Rgba32Float;
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("inputs readback"),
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
            targets: &[Some(format.into()), Some(format.into())],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(traced.unwrap_or(motion)),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&inputs.depth[(index & 1) as usize]),
            },
        ],
    });
    let read = [(); 2].map(|()| crate::view::targets::target(device, "inputs read", SIZE, format));
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("inputs readback"),
            color_attachments: &read.each_ref().map(crate::view::targets::attachment),
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
    queue.submit([encoder.finish()]);
    let [motion, depth] = read.map(|view| {
        let bytes = test_support::read(device, queue, view.texture(), 16);
        bytemuck::pod_collect_to_vec::<u8, [f32; 4]>(&bytes)
    });
    (
        traced.map(|_| motion),
        depth.iter().map(|texel| texel[0]).collect(),
    )
}

/// The depth of a surface `z` metres ahead under the camera the effects
/// are given (`camera_attribs`): what its projection makes of the point,
/// no nearer the eye than its far plane, where the sky is.
fn effect_depth(z: Option<f32>) -> f64 {
    let Some(z) = z else {
        return 0.;
    };
    let camera = camera_attribs(Mat4::IDENTITY, projection(), [0.; 2], SIZE, 0);
    let clip = DMat4::from_cols_array(&camera.m_proj.map(f64::from))
        * DVec4::new(0., 0., f64::from(z), 1.);
    (clip.z / clip.w).max(0.)
}

// Defect: the inputs pass holding and writing what no effect of the frame
// reads. Before #973 every frame of TAA made and drew the normal
// (RGBA16F) and the material (R32F) Crystal SSR traces from; before #1057
// it drew an NDC copy of the motion TAA can scale as it reads, and Crystal
// a material target beside the normal's free alpha. Oracle: wgpu's own
// count of the device's textures (`wgpu::Instance::generate_report`) around
// `begin`, which makes the inputs. A first frame without Crystal SSR makes
// two, the depths; a frame with it makes two more, the normal and
// roughness and the motion; and the next frame without it lets those two
// go.
#[test]
fn only_a_frame_crystal_ssr_runs_in_holds_its_inputs() {
    let Some((instance, device, queue)) = test_support::counted_device() else {
        return;
    };
    let textures = || {
        let report = instance.generate_report().unwrap();
        report.hub_report().textures.num_allocated as i64
    };
    let targets = gbuffer(&device, &queue, false);
    let mut fx = PostFx::new(&device, &queue, true, &Compiler::new(&device));
    let uncovered = crate::shading::planar_coverage::none(&device, &queue);
    let mut made = |index: u32, traced: bool| {
        let mut encoder = device.create_command_encoder(&Default::default());
        fx.prepare(&device, &mut encoder, SIZE, index, index > 0);
        let before = textures();
        fx.begin(
            &device,
            &queue,
            &mut encoder,
            &targets,
            (targets.surface(false), &uncovered),
            SIZE,
            Mat4::IDENTITY,
            projection(),
            None,
            traced,
            None,
        );
        let made = textures() - before;
        queue.submit([encoder.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        fx.settle(true);
        made
    };
    assert_eq!(made(0, false), 2, "the two depths");
    assert_eq!(made(1, false), 0, "the inputs are kept");
    assert_eq!(made(2, true), 2, "the normal and roughness, and the motion");
    assert_eq!(made(3, true), 0, "Crystal's inputs are kept while it runs");
    assert_eq!(made(4, false), -2, "and go with it");
}

// Defect: the program of a frame without Crystal SSR writing another depth
// than the one that also writes the normal and roughness, either reading a
// G-buffer the frame no longer draws to through the group it keeps, or
// Crystal's motion not the G-buffer's. Oracles, per texel, for both
// programs. The depth is that of the
// surface under the camera the effects are given: `camera_attribs`'
// projection of a point that far ahead, which the shader's own form of it
// must equal, from the near plane (1) to the far plane (0), where everything
// beyond it and the sky are. Float32 rounds the two near 0.125 by 1.5e-8
// each and those near 1 by 1.2e-7. Crystal's motion is the G-buffer's
// current - previous UV as an NDC difference: NDC is (2u - 1, 1 - 2v), so
// (2 du, -2 dv), exactly, with the depth motion and its validity as they
// are. A second G-buffer, mirrored, then replaces the first.
#[test]
fn the_inputs_are_the_surfaces_depth_and_motion_under_the_effects_camera() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    for traced in [false, true] {
        let mut fx = PostFx::new(&device, &queue, true, &Compiler::new(&device));
        for (index, mirrored) in [false, true].into_iter().enumerate() {
            let index = index as u32;
            let targets = gbuffer(&device, &queue, mirrored);
            let uncovered = crate::shading::planar_coverage::none(&device, &queue);
            frame(
                &mut fx,
                &device,
                &queue,
                (&targets, &uncovered),
                index,
                traced,
            );
            let (motions, depths) = written(&fx, &device, &queue, index, &targets.motion);
            assert_eq!(motions.is_some(), traced, "frame {index}: Crystal's motion");
            for y in 0..SIZE[1] {
                for x in 0..SIZE[0] {
                    let at = (y * SIZE[0] + x) as usize;
                    let surface = column(x, mirrored);
                    let (depth, expected) = (f64::from(depths[at]), effect_depth(surface));
                    assert!(
                        (depth - expected).abs() <= 5e-8 + 5e-7 * expected,
                        "traced {traced}, frame {index}: ({x}, {y}), {surface:?} m ahead, \
                         has depth {depth}, not {expected}"
                    );
                    let [u, v, depth_motion, valid] = motion(x, y, mirrored);
                    if let Some(motions) = &motions {
                        assert_eq!(
                            motions[at],
                            [2. * u, -2. * v, depth_motion, valid],
                            "frame {index}: the motion at ({x}, {y})"
                        );
                    }
                }
            }
        }
    }
}

// Defect: the inputs pass's bind group made again every frame, as it was
// before #973, because an entry of it cannot be told from the last frame's.
// Oracle: the group the pass keeps is the same wgpu object after a second
// frame over the same targets, for both programs.
#[test]
fn the_inputs_group_is_kept_while_its_targets_are() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let targets = gbuffer(&device, &queue, false);
    let uncovered = crate::shading::planar_coverage::none(&device, &queue);
    for traced in [false, true] {
        let mut fx = PostFx::new(&device, &queue, true, &Compiler::new(&device));
        let mut group = |index| {
            frame(
                &mut fx,
                &device,
                &queue,
                (&targets, &uncovered),
                index,
                traced,
            );
            let pass = if traced {
                &fx.traced_pass
            } else {
                &fx.temporal_pass
            };
            pass.group.as_ref().unwrap().cached().unwrap().clone()
        };
        assert!(group(0) == group(1), "traced {traced}: one group");
    }
}
