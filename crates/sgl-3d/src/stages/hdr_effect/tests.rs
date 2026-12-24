//! The HDR effect's pass on real frames: what it keeps of what a game's
//! effect returns. Its resources and compilation are tested with the
//! renderer's (`renderer::compile_tests`), and what it computes, frame by
//! frame, in the scenario suite (`tests/sgl-3d/tests/scenario_hdr_effect.rs`).
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{self, Settings};
use crate::shading::gbuffer;
use crate::{Backdrop, Camera, FrameInput, Scene, ShaderSource, test_support};
use glam::{Mat4, Vec3};

// Plausible defect: an effect's negative, NaN or overflowing result
// reaching the stages after it unbounded, where bloom's downsample and
// depth of field's gather spread one such pixel over its neighbours and
// the tone map turns NaN into black or garbage. The oracle is the HDR
// effect contract: the frame keeps each channel within 0..SCENE_COLOR_MAX,
// binary16's largest finite value, and a channel that is negative or not
// finite reads 0. The NaN is made at run time from the pixel, so no
// compiler folds it.
#[test]
fn an_effects_result_is_bounded() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let size = [32u32, 16];
    let settings = Settings {
        antialiasing: settings::Antialiasing::Off,
        bloom: settings::Bloom::Off,
        ..Settings::default()
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut scene = Scene::new(&device, &queue);
    let effect = scene
        .add_hdr_effect(ShaderSource {
            wgsl: "struct EffectParams { unused:vec4<f32>, }
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 let nan=bitcast<f32>(0x7fc00000u+u32(max(ctx.uv.x,0.)*0.));
 return vec3(-1.-ctx.uv.x,nan,1e30*(1.+ctx.uv.y));
}"
            .into(),
            label: "unbounded".into(),
        })
        .unwrap();
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 2., 0.1),
        eye: Vec3::ZERO,
    });
    input.backdrop = Backdrop::Color([0.5; 3]);
    input.hdr_effect = Some(scene.hdr_effect(effect, &[0; 16]).unwrap());
    let output = crate::view::targets::target(&device, "effect output", size, gbuffer::COLOR);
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
    let bytes = test_support::read(
        &device,
        &queue,
        renderer.view.hdr_effect.output().expect("it ran").texture(),
        8,
    );
    for texel in bytes.chunks_exact(8) {
        let rgb: [f32; 3] = std::array::from_fn(|c| test_support::half(&texel[c * 2..]));
        assert_eq!(rgb, [0., 0., 65504.]);
    }
}

// Plausible defect: effect_color, the contract's bilinear read of the
// antialiased frame, filtering a texel the frame holds as +infinity (over
// binary16's range on a backend that stores overflow as infinity, where
// neither TAA nor FSR bounded it) before bounding it: the hardware filter
// gives infinity, or NaN where it weighs the texel by 0, so a read beside
// the texel reads the bound, losing its finite neighbour's share, or a
// black hole. The oracle is the contract: the frame's texels are within
// SCENE_COLOR_MAX, so effect_color is the bilinear weighting of the bounded
// texels, computed here from the weights alone. The pass runs on a frame
// made for it, which no scene this backend renders would hold.
#[test]
fn effect_color_filters_an_infinite_texel_at_its_bound() {
    use crate::view::compile::Creator;
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let inf = f32::INFINITY;
    let bound = 65504_f32;
    let frame_texels = [2., inf, 4., 8.];
    let size = [frame_texels.len() as u32, 1];
    let frame = test_support::hdr_texture(
        &device,
        &queue,
        size,
        &frame_texels.map(|value| [value, value, value, 1.]),
    );
    let depth = crate::view::targets::target(&device, "effect depth", size, gbuffer::DEPTH);
    let normal = crate::view::targets::target(&device, "effect normal", size, gbuffer::NORMAL);
    let motion = crate::view::targets::target(&device, "effect motion", size, gbuffer::MOTION);
    let exposure = test_support::hdr_texture(&device, &queue, [1, 1], &[[1.; 4]]);
    let mut pass = super::Pass::new(&device);
    let projection = crate::perspective(1., 2., 0.1);
    let uniform = crate::shading::hdr_effect::HdrEffectFrameUniform {
        projection: projection.to_cols_array_2d(),
        view_from_clip: projection.inverse().to_cols_array_2d(),
        world_from_view: Mat4::IDENTITY.to_cols_array_2d(),
        size: [size[0] as f32, size[1] as f32],
        ..Default::default()
    };
    queue.write_buffer(&pass.frame, 0, bytemuck::bytes_of(&uniform));
    let group = pass.group(
        &device,
        [&frame, &depth, &exposure, &normal, &depth, &normal, &motion],
    );
    let bounded = frame_texels.map(|value| value.min(bound));
    // Each pixel reads `offset` texels right of its centre: at the centre,
    // a weight of 0 on the next texel, and half way to it.
    for (offset, expected) in [
        (0., bounded),
        (
            0.5,
            [
                (bounded[0] + bounded[1]) / 2.,
                (bounded[1] + bounded[2]) / 2.,
                (bounded[2] + bounded[3]) / 2.,
                // The sampler clamps to the edge.
                bounded[3],
            ],
        ),
    ] {
        let source = super::program(&format!(
            "struct EffectParams {{ unused:vec4<f32>, }}
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {{
 return effect_color(ctx.uv+vec2({offset:.1}/ctx.size.x,0.));
}}"
        ));
        let pipeline = super::create_pipeline(
            &Creator::now(&device),
            &pass.pipeline_layout,
            &source,
            "effect color",
        )
        .now();
        let output = crate::view::targets::target(&device, "effect output", size, gbuffer::COLOR);
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut render = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            render.set_pipeline(&pipeline);
            render.set_bind_group(0, &group, &[]);
            render.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);
        let bytes = test_support::read(&device, &queue, output.texture(), 8);
        for (pixel, (texel, expected)) in bytes.chunks_exact(8).zip(expected).enumerate() {
            for channel in 0..3 {
                let value = test_support::half(&texel[channel * 2..]);
                // Binary16 rounding of the output.
                assert!(
                    (value - expected).abs() <= expected * 1e-3,
                    "offset {offset}: pixel {pixel} channel {channel} reads {value}, expected {expected}"
                );
            }
        }
    }
}

/// A textured quad facing +Z at `z`, spanning `[x0..x1] x [y0..y1]`.
fn quad_asset(
    [x0, x1]: [f32; 2],
    [y0, y1]: [f32; 2],
    z: f32,
    material: crate::asset::Material,
    images: Vec<crate::asset::Image>,
) -> crate::asset::Asset {
    use crate::asset::{Asset, CpuMesh, Vertex};
    let corner = |x: f32, y: f32, u: f32, v: f32| Vertex {
        position: [x, y, z],
        normal: [0., 0., 1.],
        tangent: [1., 0., 0., 1.],
        uv: [u, v],
        uv1: [0.; 2],
        color: [1.; 4],
    };
    Asset {
        meshes: vec![CpuMesh {
            vertices: vec![
                corner(x0, y0, 0., 1.),
                corner(x1, y0, 1., 1.),
                corner(x1, y1, 1., 0.),
                corner(x0, y1, 0., 0.),
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
            material: 0,
            deformation: Default::default(),
        }],
        materials: vec![material],
        images,
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    }
}

fn render_once(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut TestRenderer,
    scene: &mut Scene,
    input: &FrameInput,
    settings: &Settings,
    output: &wgpu::TextureView,
) {
    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.render(
        device,
        queue,
        &mut encoder,
        scene,
        input,
        settings,
        output,
        None,
    );
    queue.submit([encoder.finish()]);
    renderer.finish_frame(scene);
}

// Plausible defects: binary16 rounding losing any payload in 0..=256, invalid
// depth motion flipping positive or corrupting payload, payload leaking into
// MOTION.a when no HDR effect runs, or -0.0 appearing for invalid payload 0.
// The oracle is D-247: valid writes 1 + p (> 0), invalid writes -p (<= 0,
// +0.0 for p = 0), exact in binary16 for all p in 0..=256, and inactive HDR
// effect writes exact 1.0 / +0.0 regardless of instance mask.
#[test]
fn motion_alpha_encoding_preserves_validity_across_all_masks() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    // 1. Exhaustive GPU round-trip through real Rgba16Float across all 257
    // payloads (0..=255 masks + 256 masked sprite) for both valid and invalid.
    let width = 257u32;
    let height = 2u32;
    let mut source =
        crate::shading::compose(&[&crate::shading::FULLSCREEN_VS, &crate::shading::GBUFFER]);
    source.push_str(
        "
@fragment fn encode_fs(@builtin(position) pos:vec4<f32>)->@location(0) vec4<f32> {
 let payload=u32(pos.x);
 let valid=u32(pos.y)==0u;
 let encoded=gbuffer_encode_motion_alpha(valid,payload);
 let decoded=f32(gbuffer_decode_motion_payload(encoded));
 return vec4(encoded,decoded,0.,encoded);
}",
    );
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("motion alpha roundtrip"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("motion alpha roundtrip"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some(crate::shading::FULLSCREEN_VS_ENTRY),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("encode_fs"),
            compilation_options: Default::default(),
            targets: &[Some(gbuffer::MOTION.into())],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let target = crate::view::targets::target(
        &device,
        "motion roundtrip",
        [width, height],
        gbuffer::MOTION,
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[crate::view::targets::attachment(&target)],
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    queue.submit([encoder.finish()]);
    let raw = test_support::read(&device, &queue, target.texture(), 8);
    let mut decode_wgsl =
        crate::shading::compose(&[&crate::shading::FULLSCREEN_VS, &crate::shading::GBUFFER]);
    decode_wgsl.push_str(
        "
@group(0) @binding(0) var encoded_tex:texture_2d<f32>;
@fragment fn decode_fs(@builtin(position) pos:vec4<f32>)->@location(0) vec4<f32> {
 let a=textureLoad(encoded_tex,vec2<i32>(pos.xy),0).a;
 return vec4(f32(gbuffer_decode_motion_payload(a)),select(0.,1.,a>0.),0.,0.);
}",
    );
    let decode_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("motion alpha decode"),
        source: wgpu::ShaderSource::Wgsl(decode_wgsl.into()),
    });
    let decode_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("motion alpha decode"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &decode_shader,
            entry_point: Some(crate::shading::FULLSCREEN_VS_ENTRY),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &decode_shader,
            entry_point: Some("decode_fs"),
            compilation_options: Default::default(),
            targets: &[Some(gbuffer::MOTION.into())],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let decode_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("motion alpha decode"),
        layout: &decode_pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&target),
        }],
    });
    let decoded_target =
        crate::view::targets::target(&device, "motion decoded", [width, height], gbuffer::MOTION);
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[crate::view::targets::attachment(&decoded_target)],
            ..Default::default()
        });
        pass.set_pipeline(&decode_pipeline);
        pass.set_bind_group(0, &decode_group, &[]);
        pass.draw(0..3, 0..1);
    }
    queue.submit([encoder.finish()]);
    let decoded_raw = test_support::read(&device, &queue, decoded_target.texture(), 8);
    for row in 0..2u32 {
        let valid = row == 0;
        for payload in 0..=256u32 {
            let idx = ((row * width + payload) * 8) as usize;
            let alpha_bits = u16::from_le_bytes([raw[idx + 6], raw[idx + 7]]);
            let alpha = test_support::half(&raw[idx + 6..]);
            let expected_alpha = if valid {
                1. + payload as f32
            } else {
                -(payload as f32)
            };
            assert_eq!(alpha, expected_alpha, "valid={valid} payload={payload}");
            if valid {
                assert!(alpha > 0., "valid={valid} payload={payload}: alpha={alpha}");
            } else {
                assert!(
                    alpha <= 0.,
                    "valid={valid} payload={payload}: alpha={alpha}"
                );
                if payload == 0 {
                    assert_eq!(alpha_bits, 0x0000, "invalid payload 0 must store +0.0");
                }
            }
            let rt_payload = test_support::half(&decoded_raw[idx..]);
            let rt_valid = test_support::half(&decoded_raw[idx + 2..]);
            assert_eq!(rt_payload, payload as f32, "roundtrip payload {payload}");
            assert_eq!(rt_valid, if valid { 1. } else { 0. }, "roundtrip valid");
        }
    }

    // 2. Full rendered frames: valid depth motion, invalid depth motion
    // (previous point behind previous camera), and inactive HDR effect.
    let size = [32u32, 32];
    let settings = Settings {
        antialiasing: settings::Antialiasing::Off,
        bloom: settings::Bloom::Off,
        ..Settings::default()
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut scene = Scene::new(&device, &queue);
    let plane = quad_asset(
        [-8., 8.],
        [-8., 8.],
        -3.,
        crate::asset::Material {
            unlit: true,
            base: [0.5, 0.5, 0.5, 1.],
            ..Default::default()
        },
        Vec::new(),
    );
    let ids = scene.add_asset(&device, &queue, plane).unwrap();
    let instance = scene
        .add_instance(
            &device,
            &queue,
            crate::InstanceState::new(ids.model),
            crate::Mobility::Static,
        )
        .unwrap();
    let mask = 173u8;
    scene.set_instance_effect_mask(instance, mask).unwrap();
    let effect_id = scene
        .add_hdr_effect(ShaderSource {
            wgsl: "struct EffectParams { unused:vec4<f32>, }
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 return vec3(f32(effect_mask(ctx.uv)),0.,0.);
}"
            .into(),
            label: "mask readback".into(),
        })
        .unwrap();
    let applied = scene.hdr_effect(effect_id, &[0u8; 16]).unwrap();
    let projection = crate::perspective(1., 1., 0.1);
    let output = crate::view::targets::target(&device, "motion test out", size, gbuffer::COLOR);

    let camera_at = |z: f32| Camera {
        view: Mat4::from_translation(Vec3::new(0., 0., -z)),
        projection,
        eye: Vec3::new(0., 0., z),
    };
    let centre_motion = |r: &TestRenderer| -> (u16, f32) {
        let bytes = test_support::read(&device, &queue, r.targets().motion.texture(), 8);
        let at = ((size[1] / 2 * size[0] + size[0] / 2) * 8) as usize;
        (
            u16::from_le_bytes([bytes[at + 6], bytes[at + 7]]),
            test_support::half(&bytes[at + 6..]),
        )
    };
    let centre_mask = |r: &TestRenderer| -> f32 {
        let bytes = test_support::read(
            &device,
            &queue,
            r.view.hdr_effect.output().expect("effect ran").texture(),
            8,
        );
        let at = ((size[1] / 2 * size[0] + size[0] / 2) * 8) as usize;
        test_support::half(&bytes[at..])
    };

    // Frame 0: active HDR effect, camera at z = 0 (plane at z = -3 -> valid).
    let mut input = FrameInput::new(camera_at(0.));
    input.hdr_effect = Some(applied);
    render_once(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        &output,
    );
    assert_eq!(centre_motion(&renderer).1, 1. + f32::from(mask));
    assert_eq!(centre_mask(&renderer), f32::from(mask));

    // Frame 1: camera steps back to z = -5 (so plane at z = -3 is behind camera_at(-5) -> wait:
    // we want previous point behind previous camera! Put previous camera at z = -5 looking -Z so
    // plane at z = -3 is BEHIND it, then move camera to z = 0 looking -Z so plane is IN FRONT!)
    let mut prev_behind = FrameInput::new(camera_at(-5.));
    prev_behind.hdr_effect = Some(applied);
    render_once(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &prev_behind,
        &settings,
        &output,
    );
    // Now camera moves to z = 0 without camera_cut: plane at z = -3 has current_clip.w = 3 > 0,
    // previous_clip.w = -2 <= 0 (invalid depth motion!).
    render_once(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        &output,
    );
    let (_, invalid_alpha) = centre_motion(&renderer);
    assert_eq!(
        invalid_alpha,
        -f32::from(mask),
        "invalid depth motion must store -mask"
    );
    assert_eq!(
        centre_mask(&renderer),
        f32::from(mask),
        "effect_mask must still decode mask"
    );

    // Frame 2 & 3: inactive HDR effect must emit exact 1.0 (valid) and exact +0.0 (invalid).
    let mut off_behind = FrameInput::new(camera_at(-5.));
    off_behind.hdr_effect = None;
    render_once(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &off_behind,
        &settings,
        &output,
    );
    let mut off_front = FrameInput::new(camera_at(0.));
    off_front.hdr_effect = None;
    render_once(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &off_front,
        &settings,
        &output,
    );
    let (off_invalid_bits, off_invalid_alpha) = centre_motion(&renderer);
    assert_eq!(
        off_invalid_alpha, 0.,
        "inactive HDR effect invalid motion alpha"
    );
    assert_eq!(
        off_invalid_bits, 0x0000,
        "inactive HDR effect invalid motion alpha must be +0.0"
    );
    render_once(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &off_front,
        &settings,
        &output,
    );
    assert_eq!(
        centre_motion(&renderer).1,
        1.,
        "inactive HDR effect valid motion alpha"
    );
}

// Plausible defect: fused and split opaque passes disagreeing on encoded
// normals or effect_mask payloads for opaque, masked, unlit, or coated
// surfaces (e.g. split lighting pass overwriting motion without the mask).
#[test]
fn fused_and_split_opaque_produce_identical_effect_normals_and_masks() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let size = [64u32, 64];
    let normal_tex = |rgb: [u8; 3]| {
        crate::asset::Image::Rgba8(image::RgbaImage::from_pixel(
            4,
            4,
            image::Rgba([rgb[0], rgb[1], rgb[2], 255]),
        ))
    };
    let mut scene = Scene::new(&device, &queue);
    // Four quadrants at z = -3:
    // Top-left: lit opaque with tilted normal map (mask 17).
    let lit_asset = quad_asset(
        [-3., -0.2],
        [0.2, 3.],
        -3.,
        crate::asset::Material {
            base: [0.6, 0.6, 0.6, 1.],
            normal_texture: Some(crate::asset::MaterialTexture::new(0)),
            ..Default::default()
        },
        vec![normal_tex([192, 128, 224])],
    );
    // Top-right: alpha-masked lit opaque (mask 63).
    let masked_asset = quad_asset(
        [0.2, 3.],
        [0.2, 3.],
        -3.,
        crate::asset::Material {
            base: [0.5, 0.7, 0.5, 1.],
            alpha: crate::AlphaMode::Mask { cutoff: 0.5 },
            ..Default::default()
        },
        Vec::new(),
    );
    // Bottom-left: unlit opaque (mask 128).
    let unlit_asset = quad_asset(
        [-3., -0.2],
        [-3., -0.2],
        -3.,
        crate::asset::Material {
            base: [0.8, 0.4, 0.2, 1.],
            unlit: true,
            ..Default::default()
        },
        Vec::new(),
    );
    // Bottom-right: coated lit with DIFFERENT base normal (+X tilt) and coat
    // normal (+Y tilt), mask 255. effect_normal must return base normal.
    let coated_asset = quad_asset(
        [0.2, 3.],
        [-3., -0.2],
        -3.,
        crate::asset::Material {
            base: [0.4, 0.5, 0.8, 1.],
            clearcoat: 1.0,
            coat_roughness: 0.1,
            normal_texture: Some(crate::asset::MaterialTexture::new(0)),
            coat_normal_texture: Some(crate::asset::MaterialTexture::new(1)),
            ..Default::default()
        },
        vec![normal_tex([200, 128, 220]), normal_tex([128, 220, 200])],
    );
    for (asset, mask) in [
        (lit_asset, 17u8),
        (masked_asset, 63u8),
        (unlit_asset, 128u8),
        (coated_asset, 255u8),
    ] {
        let ids = scene.add_asset(&device, &queue, asset).unwrap();
        let inst = scene
            .add_instance(
                &device,
                &queue,
                crate::InstanceState::new(ids.model),
                crate::Mobility::Static,
            )
            .unwrap();
        scene.set_instance_effect_mask(inst, mask).unwrap();
    }
    let effect_id = scene
        .add_hdr_effect(ShaderSource {
            wgsl: "struct EffectParams { unused:vec4<f32>, }
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 let n=effect_normal(ctx.uv);
 let m=f32(effect_mask(ctx.uv));
 return vec3(n.x*0.5+0.5,n.y*0.5+0.5,m+n.z*0.25+0.5);
}"
            .into(),
            label: "parity".into(),
        })
        .unwrap();
    let applied = scene.hdr_effect(effect_id, &[0u8; 16]).unwrap();
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
        eye: Vec3::ZERO,
    });
    input.hdr_effect = Some(applied);
    let output = crate::view::targets::target(&device, "parity out", size, gbuffer::COLOR);

    let mut captures = Vec::new();
    for disable_fused in [false, true] {
        let mut settings = Settings {
            antialiasing: settings::Antialiasing::Off,
            bloom: settings::Bloom::Off,
            ..Settings::default()
        };
        settings.diagnostics.disable.fused_opaque = disable_fused;
        let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
        if !disable_fused && !renderer.test_fused_supported() {
            let limits = device.limits();
            eprintln!(
                "skipping fused/split HDR effect parity: device lacks fused opaque ({} attachments, {} bytes/sample)",
                limits.max_color_attachments, limits.max_color_attachment_bytes_per_sample
            );
            return;
        }
        render_once(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            &output,
        );
        let bytes = test_support::read(
            &device,
            &queue,
            renderer
                .view
                .hdr_effect
                .output()
                .expect("effect ran")
                .texture(),
            8,
        );
        captures.push(bytes);
    }
    assert_eq!(
        captures[0], captures[1],
        "fused and split opaque produced different effect_normal / effect_mask outputs"
    );
    // Spot-check coated quadrant (bottom-right: x = 48, y = 48): base normal
    // tilts in +X (nx > 0.25, ny near 0), whereas coat normal tilts in +Y.
    let at = ((48 * size[0] + 48) * 8) as usize;
    let nx = test_support::half(&captures[0][at..]) * 2. - 1.;
    let ny = test_support::half(&captures[0][at + 2..]) * 2. - 1.;
    let packed_z_m = test_support::half(&captures[0][at + 4..]);
    assert!(
        nx > 0.25 && ny.abs() < 0.05,
        "coated opaque quadrant must report base normal, got ({nx}, {ny})"
    );
    assert!(
        (packed_z_m - 255.7).abs() < 0.3,
        "coated opaque quadrant must report mask 255, got {packed_z_m}"
    );
}

// Plausible defects: bind-group cache growing unboundedly across TAA parity
// and receiver toggles, stale depth views lingering after TAA turns off,
// unchanged set_instance_effect_mask uploading to GPU, or effect disable /
// resize leaking old groups or output targets.
#[test]
fn hdr_effect_reuses_bind_groups_and_releases_on_resize_or_disable() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let size = [32u32, 32];
    let mut settings = Settings {
        antialiasing: settings::Antialiasing::Taa,
        bloom: settings::Bloom::Off,
        ..Settings::default()
    };
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut scene = Scene::new(&device, &queue);
    let opaque_ids = scene
        .add_asset(
            &device,
            &queue,
            quad_asset(
                [-4., 4.],
                [-4., 4.],
                -4.,
                crate::asset::Material {
                    unlit: true,
                    base: [0.5, 0.5, 0.5, 1.],
                    ..Default::default()
                },
                Vec::new(),
            ),
        )
        .unwrap();
    let opaque_inst = scene
        .add_instance(
            &device,
            &queue,
            crate::InstanceState::new(opaque_ids.model),
            crate::Mobility::Static,
        )
        .unwrap();
    let receiver_ids = scene
        .add_asset(
            &device,
            &queue,
            quad_asset(
                [-2., 2.],
                [-2., 2.],
                -2.,
                crate::asset::Material {
                    alpha: crate::AlphaMode::Blend {
                        receives_screen_space_reflections: true,
                        keeps_specular: true,
                    },
                    base: [0.3, 0.4, 0.5, 0.5],
                    ..Default::default()
                },
                Vec::new(),
            ),
        )
        .unwrap();
    let receiver_inst = scene
        .add_instance(
            &device,
            &queue,
            crate::InstanceState::new(receiver_ids.model),
            crate::Mobility::Static,
        )
        .unwrap();
    let effect_id = scene
        .add_hdr_effect(ShaderSource {
            wgsl: "struct EffectParams { unused:vec4<f32>, }
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 return color+effect_normal(ctx.uv)*0.01+vec3(f32(effect_mask(ctx.uv))*0.001);
}"
            .into(),
            label: "cache test".into(),
        })
        .unwrap();
    let applied = scene.hdr_effect(effect_id, &[0u8; 16]).unwrap();
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
        eye: Vec3::ZERO,
    });
    input.hdr_effect = Some(applied);
    let output = crate::view::targets::target(&device, "cache test out", size, gbuffer::COLOR);

    // Warm up across both TAA parities with receiver present, then absent.
    for _ in 0..4 {
        render_once(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            &output,
        );
    }
    let mut hidden_receiver = *scene.instance(receiver_inst).unwrap();
    hidden_receiver.visible = false;
    scene
        .set_instance(&queue, receiver_inst, hidden_receiver)
        .unwrap();
    for _ in 0..4 {
        render_once(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            &output,
        );
    }
    let warmed_groups = renderer.view.hdr_effect.pass.as_ref().unwrap().groups.len();
    assert!(
        (2..=8).contains(&warmed_groups),
        "expected bounded parity/receiver bind groups, got {warmed_groups}"
    );

    // Setting the same mask uploads nothing and triggers no scene edits.
    scene.set_instance_effect_mask(opaque_inst, 9).unwrap();
    render_once(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        &output,
    );
    let edits_before = scene.gi_edits.revision();
    let footprints_before = scene.footprints.is_empty();
    let before_noop = crate::diagnostics::counters().uploaded_bytes();
    scene.set_instance_effect_mask(opaque_inst, 9).unwrap();
    let attempt = scene.begin_frame(&device, &queue);
    assert!(scene.finish_frame(attempt));
    assert_eq!(
        crate::diagnostics::counters().uploaded_bytes() - before_noop,
        0,
        "unchanged set_instance_effect_mask must upload nothing"
    );

    // Changing mask uploads only the object record, with no ray/footprint edits.
    let before_edit = crate::diagnostics::counters().uploaded_bytes();
    scene.set_instance_effect_mask(opaque_inst, 10).unwrap();
    assert_eq!(
        scene.gi_edits.revision(),
        edits_before,
        "mask edit must not dirty GI/rays"
    );
    assert_eq!(
        scene.footprints.is_empty(),
        footprints_before,
        "mask edit must not add a temporal footprint"
    );
    let attempt = scene.begin_frame(&device, &queue);
    assert!(scene.finish_frame(attempt));
    assert_eq!(
        crate::diagnostics::counters().uploaded_bytes() - before_edit,
        size_of::<crate::shading::uniforms::ObjectUniform>() as u64,
        "mask edit should upload exactly one ObjectUniform record"
    );

    // Warm up the current (TAA parity, depth parity) phase after the
    // skipped-view scene frames above (F-12 resets TAA's frame counter).
    for _ in 0..2 {
        render_once(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            &output,
        );
    }
    let steady_groups = renderer.view.hdr_effect.pass.as_ref().unwrap().groups.len();
    assert!(
        steady_groups <= 8,
        "expected bounded parity/receiver bind groups, got {steady_groups}"
    );

    // Steady-state frames across alternating parities and mask edits create
    // no new bind groups.
    for mask in 11u8..17 {
        scene.set_instance_effect_mask(opaque_inst, mask).unwrap();
        render_once(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            &output,
        );
    }
    assert_eq!(
        renderer.view.hdr_effect.pass.as_ref().unwrap().groups.len(),
        steady_groups,
        "steady-state frames must reuse cached bind groups"
    );

    // Turning TAA off drops previous_depth and prunes retired depth views.
    settings.antialiasing = settings::Antialiasing::Off;
    render_once(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        &output,
    );
    assert_eq!(
        renderer.view.hdr_effect.pass.as_ref().unwrap().groups.len(),
        1,
        "switching TAA off should prune retired depth views to 1 active group"
    );

    // Resize clears cached groups and recreates output at the new size.
    let smaller = [24u32, 20];
    let small_out =
        crate::view::targets::target(&device, "cache test small", smaller, gbuffer::COLOR);
    renderer.view.resize(&device, smaller, 1., &settings);
    assert!(
        renderer
            .view
            .hdr_effect
            .pass
            .as_ref()
            .unwrap()
            .groups
            .is_empty(),
        "resize must forget cached HDR effect bind groups"
    );
    render_once(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        &small_out,
    );
    assert_eq!(
        renderer.view.hdr_effect.output().unwrap().texture().size(),
        wgpu::Extent3d {
            width: smaller[0],
            height: smaller[1],
            depth_or_array_layers: 1,
        }
    );

    // Disabling HDR effect releases output and cached groups.
    input.hdr_effect = None;
    render_once(
        &device,
        &queue,
        &mut renderer,
        &mut scene,
        &input,
        &settings,
        &small_out,
    );
    assert!(renderer.view.hdr_effect.output().is_none());
    assert!(
        renderer
            .view
            .hdr_effect
            .pass
            .as_ref()
            .unwrap()
            .groups
            .is_empty()
    );
}
