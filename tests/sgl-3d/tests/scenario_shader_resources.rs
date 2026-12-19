//! A compute producer, two camera views and raster shadows. Projection and
//! mask readback distinguish stale submissions from overwritten fields.
//! Ray intersections and producer-specific simulations are outside this suite.
#![cfg(not(target_arch = "wasm32"))]
mod scenario;
use scenario::geometry::Pose;
use scenario::rig::{Gpu, Rig, Shape, floor_gpu, gpu};
use scenario::temporal::VIEW;
use sgl_3d::diagnostics::{self, DiagnosticTarget as Target};
use sgl_3d::glam::{Vec2, Vec3};
use sgl_3d::settings::Antialiasing;
use sgl_3d::shader::ShaderError;
use sgl_3d::{
    AlphaMode, Light, LightShape, SceneError, ShaderResource, ShaderResourceId, ShaderSource,
};

type Fields = [ShaderResourceId; 2];

fn source(text: &str) -> ShaderSource {
    ShaderSource {
        wgsl: text.into(),
        label: "ramp".into(),
    }
}

const CARD: &str = r#"
struct ShaderParams { unused:vec4<f32> }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {
 var out=v;
 out.position.x+=shader_vertex_1(ctx,0u).x;
 out.position.z+=shader_vertex_0(ctx,vec2u(2,0)).x;
 return out;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {
 var out=s;
 out.base_color.r=shader_input_0(vec2u(1,0)).x;
 out.base_color.g=shader_input_1(0u).y;
 return out;
}
"#;

// texel x holds (x+1)*step. The producer's writes finish before SGL
// consumes either allocation, with no readback or CPU copy between them.
fn fields(rig: &mut Rig, step: f32, x: f32) -> (Fields, wgpu::Buffer) {
    let Gpu { device, queue } = &rig.gpu;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ramp"),
        size: wgpu::Extent3d {
            width: 4,
            height: 1,
            depth_or_array_layers: 1,
        },
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        sample_count: 1,
        mip_level_count: 1,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("offset"),
        size: 16,
        mapped_at_creation: false,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("producer"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                r#"
@group(0) @binding(0) var ramp:texture_storage_2d<r32float,write>;
@group(0) @binding(1) var<storage,read_write> offset:vec4f;
@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) i:vec3u) {{
 textureStore(ramp,i.xy,vec4f(f32(i.x+1u)*{step:?}));
 if i.x==0u {{
  offset=vec4f({x:?},0.75,0.,0.);
 }}
}}"#
            )
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: None,
        compilation_options: Default::default(),
        cache: None,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(
                    &texture.create_view(&Default::default()),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buffer.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    queue.submit([encoder.finish()]);
    let ids = [
        ShaderResource::Texture2d(texture),
        ShaderResource::Buffer(buffer.clone()),
    ]
    .map(|r| rig.scene.add_shader_resource(r).unwrap());
    (ids, buffer)
}

fn history(gpu: &Gpu) {
    let mut rig = Rig::new(gpu, VIEW, Antialiasing::Off, 0.);
    rig.add_view(VIEW, Antialiasing::Off);
    let (a, _) = fields(&mut rig, 0.125, -0.25);
    let (b, _) = fields(&mut rig, 0.25, 0.25);
    let shader = rig
        .scene
        .add_shader(source(CARD).with_resources(a))
        .unwrap();
    rig.add_shaded(
        &Shape::card(Vec2::splat(2.), 0., 1.),
        Pose::at(-Vec3::Z * 4.),
        0,
        (shader, 1.),
        &[0; 16],
    );
    // An ordinary batch following a resource draw must regain group 1.
    rig.add_static(
        &Shape::card(Vec2::splat(0.5), 0., 1.),
        Pose::at(Vec3::new(2., 0., -4.)),
        0,
    );
    let check = |rig: &Rig, x: f32, depth: f32, old_x: f32, old_depth: f32| {
        let pixel = [96, 54];
        for view in 0..2 {
            let d = rig.read_view(view, Target::Depth);
            assert!((d.at(pixel)[0] - VIEW.near / depth).abs() < 1e-6);
            let colour = rig.read_view(view, Target::Composite).at(pixel);
            assert!(
                (colour[0] - 2. * (4. - depth) / 3.).abs() < 0.001
                    && (colour[1] - 0.75).abs() < 0.001,
                "{colour:?}"
            );
            let m = rig.read_view(view, Target::Motion).at(pixel);
            // Intersect the centre texel's ray with the displaced plane,
            // undo the translation, and project through the previous lens.
            let world = 0.5 * VIEW.pixel_metres(depth);
            let old = (world - x + old_x) / VIEW.pixel_metres(old_depth);
            let dx = (0.5 - old) / VIEW.size[0] as f32;
            assert!(
                (m[0] - dx).abs() < 0.00006
                    && (m[2] - (old_depth - depth)).abs() < 0.001
                    && m[3] == 1.,
                "{m:?}, expected {dx} and {}",
                old_depth - depth
            );
        }
    };
    rig.render(0);
    check(&rig, -0.25, 3.625, -0.25, 3.625);
    rig.scene.set_shader_resources(shader, &b).unwrap();
    rig.render_unsubmitted(1);
    rig.render_then(2, |r| r.scene.set_shader_resources(shader, &a).unwrap());
    check(&rig, 0.25, 3.25, -0.25, 3.625);
    rig.render_order(3, &[1, 0]);
    check(&rig, -0.25, 3.625, 0.25, 3.25);
    rig.scene.set_shader_resources(shader, &b).unwrap();
    rig.render_unfinished(4);
    rig.render(5);
    check(&rig, 0.25, 3.25, -0.25, 3.625);
    for id in a {
        rig.scene.remove_shader_resource(id).unwrap();
    }
    assert!(matches!(
        rig.scene.set_shader_resources(shader, &a),
        Err(SceneError::UnknownShaderResource)
    ));
    rig.render(6);
    check(&rig, 0.25, 3.25, 0.25, 3.25);
}

#[test]
fn submitted_motion_at_webgpu_limits() {
    if let Some(gpu) = floor_gpu() {
        history(&gpu)
    }
}
#[test]
fn submitted_motion_at_adapter_limits() {
    if let Some(gpu) = gpu() {
        history(&gpu)
    }
}

#[test]
fn overwritten_displacement_rejects_only_its_coverage() {
    let Some(gpu) = floor_gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Taa, 0.);
    let (a, b) = fields(&mut rig, 0.125, 0.);
    let (next, _) = fields(&mut rig, 0.125, -0.25);
    let vertex_only = CARD.split(" var out=s;").next().unwrap().to_owned() + " return s;\n}";
    let shader = rig
        .scene
        .add_shader(source(&vertex_only).with_resources(a))
        .unwrap();
    rig.add_shaded(
        &Shape::card(Vec2::splat(1.), 0., 1.),
        Pose::at(-Vec3::Z * 4.),
        0,
        (shader, 1.),
        &[0; 16],
    );
    rig.add_static(
        &Shape::card(Vec2::splat(1.), 0., 1.),
        Pose::at(Vec3::new(3., 0., -4.)),
        0,
    );
    for frame in 0..4 {
        rig.render(frame)
    }
    gpu.queue
        .write_buffer(&b, 0, bytemuck::bytes_of(&[0.75f32, 0., 0., 0.]));
    rig.scene.shader_resource_written(a[1]).unwrap();
    rig.render(4);
    let mask = rig.views[0]
        .view
        .diagnostic_target(Target::TemporalComposition)
        .unwrap();
    let data = diagnostics::read(&gpu.device, &gpu.queue, mask.texture(), 1);
    let row = 54 * 192;
    assert_eq!(data[row + 96], 255); // vacated centre
    assert_eq!(data[row + 115], 255); // new card
    assert_eq!(data[row + 170], 0);
    assert!(rig.read(Target::Motion).at([115, 54])[0].abs() < 1e-5);
    // After submitting the other slot the game can produce the next
    // offset into the retired allocation, even before finish_frame.
    rig.scene.set_shader_resources(shader, &next).unwrap();
    rig.render_then(5, |r| {
        gpu.queue
            .write_buffer(&b, 0, bytemuck::bytes_of(&[0.25f32, 0., 0., 0.]));
        r.scene.shader_resource_written(a[1]).unwrap();
        r.scene.set_shader_resources(shader, &a).unwrap();
    });
    rig.render(6);
    let dx = 0.5 / VIEW.pixel_metres(3.625) / VIEW.size[0] as f32;
    assert!((rig.read(Target::Motion).at([96, 54])[0] - dx).abs() < 0.0001);
    assert!(
        rig.views[0]
            .view
            .diagnostic_target(Target::TemporalComposition)
            .is_none()
    );
}

// Both cards cross the same depth threshold. The left one changes
// colour and the right one disappears, with intact displacement history.
#[test]
fn displaced_surface_position_and_view_depth_reject_history() {
    let Some(gpu) = floor_gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Taa, 0.);
    let (a, _) = fields(&mut rig, 0., 0.);
    let (b, _) = fields(&mut rig, 0., 0.5);
    let mut shaders = Vec::new();
    for (x, change) in [
        (
            -1.,
            "out.base_color.r=select(0.,1.,ctx.position.z > -3.75);",
        ),
        (1., "out.base_color.a=select(0.,1.,depth(ctx) > 3.75);"),
    ] {
        let wgsl = format!(
            r#"
struct ShaderParams {{ unused:vec4f }}
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {{
 var out=v;
 out.position.z+=shader_vertex_0(ctx,0u).x;
 return out;
}}
fn depth(c:SurfaceContext)->f32 {{ return c.view_depth; }}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {{
 var out=s;
 {change}
 return out;
}}"#
        );
        let shader = rig
            .scene
            .add_shader(source(&wgsl).with_resources([a[1]]))
            .unwrap();
        shaders.push(shader);
        let (_, ids) = rig.add_shaded(
            &Shape::card(Vec2::splat(1.5), 0., 1.),
            Pose::at(Vec3::new(x, 0., -4.)),
            0,
            (shader, 0.5),
            &[0; 16],
        );
        let mut material = rig.scene.material(ids[0]).unwrap();
        material.alpha = AlphaMode::Mask { cutoff: 0.5 };
        rig.scene
            .set_material(&gpu.queue, ids[0], material)
            .unwrap();
    }
    for frame in 0..4 {
        rig.render(frame);
    }
    assert_eq!(rig.read(Target::Composite).at([69, 54])[0], 0.);
    assert!(rig.read(Target::Depth).at([123, 54])[0] > 0.);
    for shader in shaders {
        rig.scene.set_shader_resources(shader, &[b[1]]).unwrap();
    }
    rig.render(4);
    assert_eq!(rig.read(Target::Composite).at([69, 54])[0], 1.);
    assert_eq!(rig.read(Target::Depth).at([123, 54])[0], 0.);
    let mask = rig.views[0]
        .view
        .diagnostic_target(Target::TemporalComposition)
        .unwrap();
    let data = diagnostics::read(&gpu.device, &gpu.queue, mask.texture(), 1);
    let row = 54 * 192;
    assert_eq!(
        [data[row + 69], data[row + 123], data[row + 96]],
        [255, 255, 0]
    );
    rig.render(5);
    assert!(
        rig.views[0]
            .view
            .diagnostic_target(Target::TemporalComposition)
            .is_none()
    );
}

#[test]
fn invalid_inputs_fail_before_drawing() {
    let Some(gpu) = floor_gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let (a, buffer) = fields(&mut rig, 0.125, 0.);
    assert!(matches!(
        rig.scene
            .add_shader_resource(ShaderResource::Buffer(buffer)),
        Err(SceneError::ShaderResourceAlias)
    ));
    let invalid = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    assert!(matches!(
        rig.scene
            .add_shader_resource(ShaderResource::Buffer(invalid)),
        Err(SceneError::InvalidShaderResource(_))
    ));
    assert!(matches!(
        rig.scene.add_shader(source(CARD)),
        Err(SceneError::Shader(ShaderError::Parse { .. }))
    ));
    let extra = CARD.replace(
        "out.base_color.g=",
        "out.base_color.g=shader_input_2(vec2u()).x+",
    );
    assert!(matches!(
        rig.scene
            .add_shader(source(&extra).with_resources([a[0], a[1], a[0]])),
        Err(SceneError::Shader(ShaderError::Limit { .. }))
    ));
    let too_many = CARD.replace(
        "out.position.x+=",
        "out.position.x+=shader_vertex_2(ctx,0u).x+shader_vertex_3(ctx,0u).x+",
    );
    assert!(matches!(
        rig.scene
            .add_shader(source(&too_many).with_resources([a[0], a[1], a[1], a[1]])),
        Err(SceneError::Shader(ShaderError::Limit { .. }))
    ));
    let bad = CARD.replace("shader_vertex_1(ctx,0u)", "shader_input_1(0u)");
    assert!(matches!(
        rig.scene.add_shader(source(&bad).with_resources(a)),
        Err(SceneError::Shader(ShaderError::Input { .. }))
    ));
    let shader = rig
        .scene
        .add_shader(source(CARD).with_resources(a))
        .unwrap();
    assert!(matches!(
        rig.scene.set_shader_resources(shader, &[]),
        Err(SceneError::ShaderInputCount { .. })
    ));
    assert!(matches!(
        rig.scene.set_shader_resources(shader, &[a[1], a[0]]),
        Err(SceneError::Shader(ShaderError::Input { .. }))
    ));
    assert!(matches!(
        rig.scene.remove_shader_resource(a[0]),
        Err(SceneError::ShaderResourceInUse)
    ));
}

#[test]
fn masked_static_shadow_follows_the_projected_cut() {
    let Some(gpu) = floor_gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let (a, b) = fields(&mut rig, 0.125, -0.25);
    let shader = rig
        .scene
        .add_shader(
            source(
                r#"
struct ShaderParams { unused:vec4f }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {
 var out=v;
 out.position.x+=shader_vertex_1(ctx,0u).x;
 out.custom.x=v.position.x;
 return out;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {
 var out=s;
 out.base_color.a=select(0.,1.,ctx.custom.x<shader_input_0(vec2u(1,0)).x);
 return out;
}"#,
            )
            .with_resources(a),
        )
        .unwrap();
    let (_, caster) = rig.add_placed_as(
        &Shape::card(Vec2::splat(1.5), 0., 1.),
        Pose::at(-Vec3::Z * 3.),
        0,
        true,
        sgl_3d::Mobility::Static,
    );
    let mut material = rig.scene.material(caster[0]).unwrap();
    material.shader = Some(sgl_3d::MaterialShader {
        shader,
        displacement_bound: 0.5,
    });
    material.alpha = AlphaMode::Mask { cutoff: 0.5 };
    rig.scene
        .set_material(&gpu.queue, caster[0], material)
        .unwrap();
    let (_, wall) = rig.add_editable(
        &Shape::card(Vec2::splat(12.), 0., 1.),
        Pose::at(-Vec3::Z * 6.),
        0,
    );
    let mut values = rig.scene.material(wall[0]).unwrap();
    values.unlit = false;
    rig.scene.set_material(&gpu.queue, wall[0], values).unwrap();
    let lamp = Vec3::new(-3., 0., 0.);
    rig.views[0].settings.soft_shadows = sgl_3d::settings::SoftShadows::Off;
    rig.views[0].settings.shadow_quality = sgl_3d::settings::ShadowQuality::Low;
    let mut spotlight = Light {
        position: lamp,
        intensity: 400.,
        range: 18.,
        casts_shadow: false,
        shape: LightShape::Spot {
            direction: Vec3::new(1., 0., -1.).normalize(),
            inner_angle: 0.2,
            outer_angle: 0.25,
            radius: 0.,
        },
        ..Default::default()
    };
    let light_id = rig
        .scene
        .add_light(&gpu.device, &gpu.queue, spotlight)
        .unwrap();
    rig.render(0);
    let reference = rig.read(Target::Composite);
    spotlight.casts_shadow = true;
    rig.scene
        .set_light(&gpu.queue, light_id, spotlight)
        .unwrap();
    let check = |rig: &Rig, cut: f32| {
        // The receiver is twice as far from the light along -Z as the
        // card. At the projected cut, bracket the filter by three pixels.
        let edge = lamp.x + 2. * (cut - lamp.x);
        let column = (96. + edge / VIEW.pixel_metres(6.)).round() as u32;
        let light = rig.read(Target::Composite);
        let visibility = |x| light.at([x, 54])[0] / reference.at([x, 54])[0];
        // The half-visibility crossing follows the projected boundary.
        assert!(
            visibility(column - 3) < 0.5 && visibility(column + 3) > 0.5,
            "cut {cut}, column {column}, visibility {} vs {}",
            visibility(column - 3),
            visibility(column + 3)
        );
    };
    rig.render(1);
    check(&rig, 0.);
    rig.render(2);
    assert_eq!(rig.views[0].view.local_shadow_stats().layers_drawn, 0);
    gpu.queue
        .write_buffer(&b, 0, bytemuck::bytes_of(&[0.25f32, 0., 0., 0.]));
    rig.scene.shader_resource_written(a[1]).unwrap();
    rig.render(3);
    check(&rig, 0.5);
    assert_eq!(rig.views[0].view.local_shadow_stats().layers_drawn, 1);
}

#[test]
fn hdr_reads_array_layers_volume_slices_and_a_shared_offset() {
    let Some(gpu) = floor_gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.5);
    rig.add_view(VIEW, Antialiasing::Off);
    let (a, _) = fields(&mut rig, 0.125, 0.25);
    let (b, _) = fields(&mut rig, 0.125, 0.5);
    let [array, volume] =
        [wgpu::TextureDimension::D2, wgpu::TextureDimension::D3].map(|dimension| {
            let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 2,
                },
                dimension,
                format: wgpu::TextureFormat::R32Float,
                mip_level_count: 1,
                sample_count: 1,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let array = dimension == wgpu::TextureDimension::D2;
            gpu.queue.write_texture(
                texture.as_image_copy(),
                bytemuck::cast_slice(&[0f32, if array { 0.125 } else { 0.875 }]),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4),
                    rows_per_image: Some(1),
                },
                texture.size(),
            );
            rig.scene
                .add_shader_resource(if array {
                    ShaderResource::Texture2dArray(texture)
                } else {
                    ShaderResource::Texture3d(texture)
                })
                .unwrap()
        });
    let shader = source(
        r#"
struct EffectParams {unused:vec4f}
fn hdr_effect(color:vec3f,ctx:EffectContext,p:EffectParams)->vec3f{
 return vec3f(shader_input_0(vec3u(0,0,1)).x,shader_input_1(vec3u(0,0,1)).x,shader_input_2(0u).x);
}"#,
    );
    let effect = rig
        .scene
        .add_hdr_effect(shader.with_resources([array, volume, a[1]]))
        .unwrap();
    rig.render(0);
    let off = rig.display_rgba8();
    let applied = rig.scene.hdr_effect(effect, &[0; 16]).unwrap();
    for (frame, field, offset) in [(1, a, 0.25), (2, b, 0.5), (3, a, 0.25)] {
        rig.views[0].input.hdr_effect = Some(applied);
        rig.scene
            .set_hdr_effect_resources(effect, &[array, volume, field[1]])
            .unwrap();
        rig.render(frame);
        assert_eq!(
            &rig.read(Target::HdrEffect).at([96, 54])[..3],
            &[0.125, 0.875, offset]
        );
        assert!(
            rig.views[1]
                .view
                .diagnostic_target(Target::HdrEffect)
                .is_none()
        );
    }
    rig.views[0].input.hdr_effect = None;
    rig.render(4);
    assert_eq!(rig.display_rgba8(), off);
    rig.scene.remove_hdr_effect(effect).unwrap();
    rig.scene.remove_shader_resource(array).unwrap();
}

#[test]
fn full_basic_layout_can_disable_and_reactivate() {
    let Some(gpu) = floor_gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let (_, materials) = rig.add_editable(
        &Shape::card(Vec2::splat(2.), 0., 1.),
        Pose::at(-Vec3::Z * 4.),
        0,
    );
    let id = materials[0];
    let plain = rig.scene.material(id).unwrap();
    rig.views[0].input.directional_lights[0] = Some(sgl_3d::DirectionalLight {
        direction: Vec3::new(-0.4, -1., -0.3).normalize(),
        illuminance: 3.,
        shadow: Some(sgl_3d::DirectionalShadow {
            distance: 12.,
            cascades: 1,
        }),
        ..Default::default()
    });
    rig.views[0].settings.shadow_quality = sgl_3d::settings::ShadowQuality::Low;
    let sample = |rig: &mut Rig, frame| {
        // Compare shader allocations at equal GPU backlog. Otherwise the
        // warmup can leave every statistics readback buffer in flight.
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let before = diagnostics::counters();
        rig.render(frame);
        let delta = diagnostics::counters().since(&before);
        let draws = rig.views[0].view.diagnostic_draws();
        (
            rig.read(Target::Composite).texels,
            draws.camera,
            draws.blended,
            delta.uploaded_bytes(),
            delta.buffers_created,
        )
    };
    for frame in 0..6 {
        rig.render(frame);
    }
    let off = sample(&mut rig, 6);
    let (a, _) = fields(&mut rig, 0.125, 0.25);
    // Both buffers are visible to both stages. The pulled caster reaches
    // eight storage buffers and the blended draw reaches sixteen textures.
    let text = CARD
        .replace(
            "shader_vertex_1(ctx,0u).x",
            "0.5*(shader_vertex_1(ctx,0u).x+shader_vertex_2(ctx,0u).x)",
        )
        .replace(
            "shader_input_1(0u).y",
            "0.5*(shader_input_1(0u).y+shader_input_2(0u).y)",
        );
    let shader = rig
        .scene
        .add_shader(source(&text).with_resources([a[0], a[1], a[1]]))
        .unwrap();
    let same = |current: (Vec<[f32; 4]>, usize, usize, u64, u64)| {
        assert_eq!(
            (current.1, current.2, current.3, current.4),
            (off.1, off.2, off.3, off.4)
        );
        assert!(current.0 == off.0);
    };
    same(sample(&mut rig, 7));
    let mut shaded = plain;
    shaded.shader = Some(sgl_3d::MaterialShader {
        shader,
        displacement_bound: 1.,
    });
    shaded.alpha = AlphaMode::Mask { cutoff: 0.5 };
    rig.scene.set_material(&gpu.queue, id, shaded).unwrap();
    rig.render(8);
    assert!(
        rig.views[0]
            .view
            .diagnostic_draws()
            .cascades
            .iter()
            .sum::<usize>()
            > 0
    );
    let on = rig.read(Target::Composite).texels;
    assert!(on != off.0);
    let mut blended = shaded;
    blended.alpha = AlphaMode::Blend {
        receives_screen_space_reflections: false,
        keeps_specular: false,
    };
    rig.scene.set_material(&gpu.queue, id, blended).unwrap();
    rig.render(9);
    assert_eq!(rig.views[0].view.diagnostic_draws().blended, 1);
    assert!((rig.read(Target::Composite).at([96, 54])[1] - 0.75).abs() < 0.001);
    rig.scene.set_material(&gpu.queue, id, plain).unwrap();
    rig.render(10);
    same(sample(&mut rig, 11));
    rig.scene.set_material(&gpu.queue, id, shaded).unwrap();
    rig.views[0].input.camera_cut = true;
    rig.render(12);
    assert!(rig.read(Target::Composite).texels == on);
    assert!(rig.read(Target::Motion).at([96, 54])[0].abs() < 1e-5);
}

// The two existing cards share a pipeline and, after frame zero, a
// shader. Only the left one's previous position came from allocation A.
#[test]
fn joining_a_shader_uses_the_new_materials_own_first_position() {
    let Some(gpu) = floor_gpu() else { return };
    let mut rig = Rig::new(&gpu, VIEW, Antialiasing::Off, 0.);
    let (a, _) = fields(&mut rig, 0.125, -0.25);
    let (b, _) = fields(&mut rig, 0.125, 0.25);
    let shader = rig
        .scene
        .add_shader(source(CARD).with_resources(a))
        .unwrap();
    let card = Shape::card(Vec2::splat(1.5), 0., 1.);
    rig.add_shaded(
        &card,
        Pose::at(Vec3::new(-1., 0., -4.)),
        0,
        (shader, 1.),
        &[0; 16],
    );
    let (_, right) = rig.add_editable(&card, Pose::at(Vec3::new(1., 0., -4.)), 0);
    rig.render(0);
    rig.scene.set_shader_resources(shader, &b).unwrap();
    let mut material = rig.scene.material(right[0]).unwrap();
    material.shader = Some(sgl_3d::MaterialShader {
        shader,
        displacement_bound: 1.,
    });
    rig.scene
        .set_material(&gpu.queue, right[0], material)
        .unwrap();
    rig.render_unsubmitted(1);
    rig.render(2);
    let dx = 0.5 / VIEW.pixel_metres(3.625) / VIEW.size[0] as f32;
    let check = |rig: &Rig, expected: [f32; 2]| {
        let motion = rig.read(Target::Motion);
        for (x, expected) in [69, 123].into_iter().zip(expected) {
            let m = motion.at([x, 54]);
            assert!(
                m[3] == 1. && (m[0] - expected).abs() < 0.00006,
                "x {x}: {m:?}, expected {expected}"
            );
        }
    };
    check(&rig, [dx, 0.]);
    rig.scene.set_shader_resources(shader, &a).unwrap();
    rig.render(3);
    check(&rig, [-dx, -dx]);
}

// The vertex stage alone reads the buffer. After an intact swap the
// left half disappears and the right half changes radiance at rest.
fn vertex_colour_and_cutout(method: Antialiasing) {
    use scenario::temporal::{HOLD, SETTLE, device, stores};
    let Some(gpu) = device(method) else { return };
    let sky = 0.125;
    let mut rig = Rig::new(&gpu, VIEW, method, sky);
    let (a, _) = fields(&mut rig, 0., 0.75);
    let (b, _) = fields(&mut rig, 0., 0.25);
    let shader = rig
        .scene
        .add_shader(
            source(
                r#"
struct ShaderParams { unused:vec4f }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {
 var out=v;
 out.custom.x=shader_vertex_0(ctx,0u).x;
 return out;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {
 var out=s;
 out.base_color=vec4f(vec3f(ctx.custom.x),select(1.,0.,ctx.position.x<0. && ctx.custom.x<0.5));
 return out;
}"#,
            )
            .with_resources([a[1]]),
        )
        .unwrap();
    let (_, ids) = rig.add_shaded(
        &Shape::card(Vec2::splat(2.), 0., 1.),
        Pose::at(-Vec3::Z * 4.),
        0,
        (shader, 0.),
        &[0; 16],
    );
    let mut material = rig.scene.material(ids[0]).unwrap();
    material.alpha = AlphaMode::Mask { cutoff: 0.5 };
    rig.scene
        .set_material(&gpu.queue, ids[0], material)
        .unwrap();
    let check = |rig: &Rig, expected: [f32; 2]| {
        let resolved = rig.read(Target::Antialiased);
        for (x, truth) in [84, 108].into_iter().zip(expected) {
            let colour = resolved.at([x, 54])[0];
            assert!(
                (colour - truth).abs() <= stores(method) * truth * scenario::rig::HALF_STEP,
                "{method:?} x {x}: resolved {colour}, expected {truth}"
            );
        }
    };
    for frame in 0..SETTLE {
        rig.render(frame);
    }
    check(&rig, [0.75, 0.75]);
    rig.scene.set_shader_resources(shader, &[b[1]]).unwrap();
    rig.render(SETTLE);
    let mask = rig.views[0]
        .view
        .diagnostic_target(Target::TemporalComposition)
        .expect("a vertex edit marks coverage");
    let data = diagnostics::read(&gpu.device, &gpu.queue, mask.texture(), 1);
    let row = 54 * 192;
    assert_eq!(
        [data[row + 84], data[row + 108], data[row + 160]],
        [255, 255, 0]
    );
    assert!(rig.read(Target::Motion).at([108, 54])[0].abs() < 1e-5);
    for frame in SETTLE + 1..=SETTLE + HOLD {
        rig.render(frame);
    }
    check(&rig, [sky, 0.25]);
    if let Some(mask) = rig.views[0]
        .view
        .diagnostic_target(Target::TemporalComposition)
    {
        let data = diagnostics::read(&gpu.device, &gpu.queue, mask.texture(), 1);
        assert_eq!(data[row + 108], 0);
    }
}

#[test]
fn vertex_only_edit_rejects_taa_history() {
    vertex_colour_and_cutout(Antialiasing::Taa)
}

#[test]
fn vertex_only_edit_rejects_fsr3_history() {
    vertex_colour_and_cutout(Antialiasing::Fsr3)
}

// End-to-end GPU check of primary directional light slot selection across all
// 8 cases in both `SurfaceContext` and `EffectContext`: absent, zero-length,
// zero-illuminance, second-only, two active, brighter second, shadow-casting
// second, and active black light (preserves direction, returns black).
#[test]
fn primary_sun_follows_active_slot_order() {
    let Some(gpu) = gpu() else { return };
    let lens = scenario::geometry::View {
        size: [32, 32],
        fov_y: 1.0,
        near: 0.1,
    };
    let mut rig = Rig::new(&gpu, lens, Antialiasing::Off, 0.);
    const SURFACE: &str = r#"
struct ShaderParams { unused:vec4<f32>, }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {
 return v;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {
 var out=s;
 out.base_color=vec4(0.,0.,0.,1.);
 out.emission=select(ctx.sun_dir*0.5+vec3(0.5),ctx.sun_color,ctx.pixel.y>=16.);
 return out;
}
"#;
    const EFFECT: &str = r#"
struct EffectParams { unused:vec4<f32>, }
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,p:EffectParams)->vec3<f32> {
 return select(ctx.sun_dir*0.5+vec3(0.5),ctx.sun_color,ctx.pixel.y>=16.);
}
"#;
    let shader = rig.scene.add_shader(source(SURFACE)).unwrap();
    let effect_id = rig.scene.add_hdr_effect(source(EFFECT)).unwrap();
    let effect = rig.scene.hdr_effect(effect_id, &[0u8; 16]).unwrap();
    rig.add_shaded(
        &Shape::card(Vec2::splat(20.), 0., 0.),
        Pose::at(-Vec3::Z * 2.),
        0,
        (shader, 0.),
        &[0u8; 16],
    );
    rig.views[0].input.hdr_effect = Some(effect);

    let light =
        |dir: Vec3, color: [f32; 3], illuminance: f32, shadow: bool| sgl_3d::DirectionalLight {
            direction: dir,
            color,
            illuminance,
            shadow: shadow.then(sgl_3d::DirectionalShadow::default),
            ..Default::default()
        };
    let cases = [
        ("absent", [None, None], [0.; 3], [0.; 3]),
        (
            "zero-length",
            [Some(light(Vec3::ZERO, [1.; 3], 4., false)), None],
            [0.; 3],
            [0.; 3],
        ),
        (
            "zero-illuminance",
            [
                Some(light(Vec3::new(3., -4., 0.), [1.; 3], 0., false)),
                None,
            ],
            [0.; 3],
            [0.; 3],
        ),
        (
            "second-only",
            [
                None,
                Some(light(Vec3::new(3., -4., 0.), [0.25, 0.5, 0.75], 4., false)),
            ],
            [-0.6, 0.8, 0.],
            [1., 2., 3.],
        ),
        (
            "two-active",
            [
                Some(light(Vec3::new(3., -4., 0.), [0.25, 0.5, 0.75], 4., false)),
                Some(light(Vec3::new(0., -3., 4.), [1.; 3], 2., false)),
            ],
            [-0.6, 0.8, 0.],
            [1., 2., 3.],
        ),
        (
            "brighter-second",
            [
                Some(light(Vec3::new(3., -4., 0.), [0.25, 0.5, 0.75], 1., false)),
                Some(light(Vec3::new(0., -3., 4.), [1.; 3], 100., false)),
            ],
            [-0.6, 0.8, 0.],
            [0.25, 0.5, 0.75],
        ),
        (
            "shadow-casting-second",
            [
                Some(light(Vec3::new(3., -4., 0.), [0.5, 0.25, 0.75], 2., false)),
                Some(light(Vec3::new(0., -3., 4.), [1.; 3], 10., true)),
            ],
            [-0.6, 0.8, 0.],
            [1., 0.5, 1.5],
        ),
        (
            "active-black",
            [
                Some(light(Vec3::new(3., -4., 0.), [0.; 3], 4., false)),
                Some(light(Vec3::new(0., -3., 4.), [1.; 3], 10., false)),
            ],
            [-0.6, 0.8, 0.],
            [0.; 3],
        ),
    ];

    for (frame, (label, lights, expected_dir, expected_color)) in cases.into_iter().enumerate() {
        rig.views[0].input.directional_lights = lights;
        rig.render(frame as u32);
        for (kind, image) in [
            ("surface", rig.read(Target::Composite)),
            ("HDR effect", rig.read(Target::HdrEffect)),
        ] {
            let dir_texel = image.at([16, 8]);
            let col_texel = image.at([16, 24]);
            for c in 0..3 {
                let got_dir = dir_texel[c] * 2. - 1.;
                assert!(
                    (got_dir - expected_dir[c]).abs() <= 0.01,
                    "{label} {kind} dir[{c}] = {got_dir}, expected {}",
                    expected_dir[c]
                );
                assert!(
                    (col_texel[c] - expected_color[c]).abs() <= 0.01 * expected_color[c].max(1.),
                    "{label} {kind} color[{c}] = {}, expected {}",
                    col_texel[c],
                    expected_color[c]
                );
            }
        }
    }
}
