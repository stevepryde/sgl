//! Local-light shadows observed at real boundaries: frames rendered,
//! submitted and finished through `Renderer::render`, the draws its encoder
//! issued into the atlas, and a light's visibility at receivers sampled
//! through the frame's own lit groups 0: the camera's, and ray hits', which
//! sample the static layers.
use crate::asset::{self, Vertex};
use crate::renderer::test_frame::TestRenderer;
use crate::scene::buffer;
use crate::settings::{Antialiasing, Settings, ShadowQuality};
use crate::shading;
use crate::{
    AssetIds, Camera, FrameInput, InstanceId, InstanceState, Light, LightId, LightShape,
    LocalShadowStats, Mobility, ModelMesh, PreparedModel, Scene, test_support,
};
use glam::{Mat4, Vec3};

fn plane(center: Vec3, u: Vec3, v: Vec3) -> asset::CpuMesh {
    asset::CpuMesh {
        vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .map(|(x, y)| Vertex {
                uv1: [0.0; 2],
                tangent: [0.0; 4],
                position: (center + u * x + v * y).to_array(),
                normal: u.cross(v).normalize().to_array(),
                uv: [0.; 2],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    }
}

/// `meshes` as one double-sided asset.
fn asset(meshes: Vec<asset::CpuMesh>) -> asset::Asset {
    let mut asset = test_support::cube();
    asset.meshes = meshes;
    asset.materials[0].double_sided = true;
    asset
}

/// A square blocker of half size 0.25 at the origin, facing +Z.
fn blocker() -> asset::Asset {
    asset(vec![plane(Vec3::ZERO, Vec3::X * 0.25, Vec3::Y * 0.25)])
}

fn point(position: Vec3, range: f32) -> Light {
    Light {
        position,
        shape: LightShape::Point {
            radius: LightShape::DEFAULT_RADIUS,
        },
        color: [1.; 3],
        intensity: 8.,
        range,
        specular: 1.,
        casts_shadow: true,
        ..Default::default()
    }
}

fn at(model: crate::ModelId, position: Vec3) -> InstanceState {
    InstanceState {
        model,
        pose: Mat4::from_translation(position),
        visible: false,
        capture_visible: true,
    }
}

/// An identity camera: an orthographic view of the unit cube around the
/// origin, which every light here reaches.
fn input() -> FrameInput {
    FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: Mat4::IDENTITY,
        eye: Vec3::ZERO,
    })
}

/// A renderer whose frames are rendered, submitted and finished as a game's
/// are, and an observer of a light's visibility through the last frame's
/// lit group 0.
struct Harness {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: TestRenderer,
    /// What its frames render with: the defaults, unless a test changes
    /// them.
    settings: Settings,
    output: wgpu::TextureView,
    /// Observers of the camera's view and of ray hits', for each `Side` in
    /// turn.
    observers: [wgpu::ComputePipeline; 7],
}

/// Which side of a receiver an observation takes the light on.
#[derive(Clone, Copy)]
enum Side {
    /// Its own, of a receiver that passes no light through.
    Own,
    /// Its own, of a receiver that passes diffuse light through.
    OwnPassing,
    /// The other side of a receiver that passes diffuse light through.
    Other,
}

/// Whose view an observation takes.
#[derive(Clone, Copy, PartialEq)]
enum Seen {
    /// The frame's camera, through its lit group 0 and the frame's atlas.
    Camera,
    /// World-space ray hits, through theirs and the static layers.
    RayHit,
    /// Fog reads the frame atlas with its medium filter.
    Fog,
}

impl Harness {
    fn new() -> Option<Self> {
        let (device, queue) = test_support::device()?;
        Some(Self::on(device, queue))
    }

    /// A harness whose frames trace ray-traced shadows in hardware, on a
    /// device with ray queries.
    fn traced() -> Option<Self> {
        let (device, queue) = test_support::ray_tracing_device(|limits| limits)?;
        let mut harness = Self::on(device, queue);
        harness.settings.hardware_ray_tracing = true;
        harness.settings.ray_traced_shadows = true;
        Some(harness)
    }

    fn on(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        let renderer = TestRenderer::for_test(&device, &queue, [64, 64], &Settings::default());
        let output = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("local shadow frames"),
                size: wgpu::Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: shading::gbuffer::COLOR,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        // The production scene-light sample at receivers facing the light:
        // its visibility observes light-to-receiver occlusion, independently
        // of shading.
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("local shadow visibility observation"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    r#"{}
override receiver_kind:u32=SHADOW_RECEIVER_CAMERA;
// Whether the receiver passes diffuse light through, and whether the
// observation takes the visibility of its other side, which takes the light
// behind it.
override transmits:bool=false;
override other_side:bool=false;
// Each query is a receiver and the light's index, then the receiver's
// normal, or zero for one facing the light, and the pixel it is seen at,
// x in the low 16 bits and y in the high.
@group(1) @binding(0) var<storage,read> queries:array<vec4<f32>>;
@group(1) @binding(1) var<storage,read_write> output:array<f32>;
@compute @workgroup_size(32) fn observe(@builtin(global_invocation_id) id:vec3<u32>) {{
 if id.x<arrayLength(&output) {{
  let index=bitcast<u32>(queries[2u*id.x].w);
  let receiver=queries[2u*id.x].xyz;
  var normal=queries[2u*id.x+1u].xyz;
  if all(normal==vec3(0.)) {{
   normal=normalize(lights[index].position-receiver);
  }}
  let packed=bitcast<u32>(queries[2u*id.x+1u].w);
  let pixel=vec2(f32(packed&0xffffu),f32(packed>>16u));
  let sample=scene_light_sample(index,receiver,normal,normal,normal,pixel,receiver_kind,transmits,receiver,0.,vec3(0.),vec3(0.));
  output[id.x]=select(sample.visibility,sample.transmitted_visibility,other_side);
 }}
}}
"#,
                    shading::compose(&[
                        &shading::BIND_LIT,
                        &shading::LIGHTS,
                        &shading::SHADOW_MASK_NONE,
                        &shading::CONTACT_SHADOW_NONE,
                    ])
                )
                .into(),
            ),
        });
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let queries = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[storage(0, true), storage(1, false)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(renderer.test_lit_layout()), Some(&queries)],
            immediate_size: 0,
        });
        let observers = [
            (1., 0., 0.),
            (0., 0., 0.),
            (1., 1., 0.),
            (0., 1., 0.),
            (1., 1., 1.),
            (0., 1., 1.),
            (2., 0., 0.),
        ]
        .map(|(receiver, transmits, other_side)| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("local shadow observer"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("observe"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[
                        ("receiver_kind", receiver),
                        ("transmits", transmits),
                        ("other_side", other_side),
                    ],
                    ..Default::default()
                },
                cache: None,
            })
        });
        Self {
            device,
            queue,
            renderer,
            settings: Settings::default(),
            output,
            observers,
        }
    }

    fn encode(&mut self, scene: &mut Scene, input: &FrameInput) -> wgpu::CommandEncoder {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.renderer.render(
            &self.device,
            &self.queue,
            &mut encoder,
            scene,
            input,
            &self.settings,
            &self.output,
            None,
        );
        encoder
    }

    /// Renders, submits and finishes a frame, as a game does.
    fn frame(&mut self, scene: &mut Scene, input: &FrameInput) -> LocalShadowStats {
        let encoder = self.encode(scene, input);
        self.queue.submit([encoder.finish()]);
        self.renderer.finish_frame(scene);
        self.renderer.view.local_shadow_stats()
    }

    /// Light `light`'s visibility at `receivers` (positions and normals,
    /// zero for one facing the light) after the last frame, as `seen`.
    fn visibility(&self, light: LightId, receivers: &[(Vec3, Vec3)], seen: Seen) -> Vec<f32> {
        self.side_visibility(light, receivers, seen, Side::Own)
    }

    /// Light `light`'s visibility at `receivers` (positions and normals)
    /// after the last frame, as `seen`, on their `side`.
    fn side_visibility(
        &self,
        light: LightId,
        receivers: &[(Vec3, Vec3)],
        seen: Seen,
        side: Side,
    ) -> Vec<f32> {
        let receivers: Vec<_> = receivers.iter().map(|&(p, n)| (p, n, [0; 2])).collect();
        self.pixel_visibility(light, &receivers, seen, side)
    }

    /// Light `light`'s visibility at each of `receivers` (positions facing
    /// the light), as the camera sees it, averaged over a 16×16 block of
    /// pixels, which turns the spiral through its rotations.
    fn mean_visibility(&self, light: LightId, receivers: &[Vec3]) -> Vec<f32> {
        self.mean_visibility_on(light, receivers, Vec3::ZERO)
    }

    /// `mean_visibility` at `receivers` on a surface whose normal is
    /// `normal`, zero for one facing the light.
    fn mean_visibility_on(&self, light: LightId, receivers: &[Vec3], normal: Vec3) -> Vec<f32> {
        const BLOCK: u32 = 16;
        let queries: Vec<_> = receivers
            .iter()
            .flat_map(|&p| (0..BLOCK * BLOCK).map(move |i| (p, normal, [i % BLOCK, i / BLOCK])))
            .collect();
        self.pixel_visibility(light, &queries, Seen::Camera, Side::Own)
            .chunks((BLOCK * BLOCK) as usize)
            .map(|block| block.iter().sum::<f32>() / block.len() as f32)
            .collect()
    }

    /// Light `light`'s visibility at `receivers` (positions, normals, zero
    /// for one facing the light, and the pixels they are seen at) after the
    /// last frame, as `seen`, on their `side`.
    fn pixel_visibility(
        &self,
        light: LightId,
        receivers: &[(Vec3, Vec3, [u32; 2])],
        seen: Seen,
        side: Side,
    ) -> Vec<f32> {
        use crate::content::identity::Identity;
        let index = f32::from_bits(light.index() as u32);
        let queries: Vec<_> = receivers
            .iter()
            .flat_map(|(p, n, [x, y])| {
                [
                    [p.x, p.y, p.z, index],
                    [n.x, n.y, n.z, f32::from_bits(x | y << 16)],
                ]
            })
            .collect();
        let device = &self.device;
        let input = buffer(
            device,
            "receivers",
            bytemuck::cast_slice(&queries),
            wgpu::BufferUsages::STORAGE,
        );
        let bytes = (receivers.len() * 4) as u64;
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.observers[0].get_bind_group_layout(1),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            let side = 2 * side as usize;
            let (observer, lit) = match seen {
                Seen::Camera => (&self.observers[side], self.renderer.test_camera_lit()),
                Seen::RayHit => (&self.observers[side + 1], self.renderer.test_ray_hit_lit()),
                Seen::Fog => (&self.observers[6], self.renderer.test_camera_lit()),
            };
            pass.set_pipeline(observer);
            pass.set_bind_group(0, lit, &[]);
            pass.set_bind_group(1, &group, &[]);
            pass.dispatch_workgroups((receivers.len() as u32).div_ceil(32), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, bytes);
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let data = readback.slice(..).get_mapped_range().unwrap();
        data.chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect()
    }

    /// Asserts light `light`'s visibility at each receiver, as the camera
    /// sees it.
    fn expect(&self, light: LightId, expected: &[(Vec3, f32)], label: &str) {
        self.expect_seen(light, expected, Seen::Camera, label);
    }

    /// Asserts light `light`'s visibility at each receiver, as `seen`.
    fn expect_seen(&self, light: LightId, expected: &[(Vec3, f32)], seen: Seen, label: &str) {
        let receivers: Vec<_> = expected.iter().map(|(p, _)| (*p, Vec3::ZERO)).collect();
        let actual = self.visibility(light, &receivers, seen);
        for ((point, target), actual) in expected.iter().zip(actual) {
            assert!(
                (actual - target).abs() < 0.01,
                "{label}, receiver {point:?}: visibility {actual}, expected {target}"
            );
        }
    }
}

// Plausible defects: a masked material's casters drawn whole (no discard)
// into the frame's faces or their static layers, or discarding other texels
// than the material cuts out. The oracle is geometric: a blocker between a
// point light and two receivers, its base map cut out over its left half;
// the segment from the light to the left receiver crosses the cut-out half,
// the right one's the opaque half. Both views of the shadow see it: the
// camera's (the frame's atlas) and ray hits' (the static layers).
#[test]
fn masked_casters_shadow_with_their_opaque_texels_only() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let mut blocker = blocker();
    for (vertex, uv) in
        blocker.meshes[0]
            .vertices
            .iter_mut()
            .zip([[0., 1.], [1., 1.], [1., 0.], [0., 0.]])
    {
        vertex.uv = uv;
    }
    let (device, queue) = (&harness.device, &harness.queue);
    let mut scene = Scene::new(device, queue);
    let ids = scene
        .add_asset(device, queue, test_support::masked(blocker, 0.5))
        .unwrap();
    scene
        .add_instance(device, queue, at(ids.model, Vec3::ZERO), Mobility::Static)
        .unwrap();
    let light = scene
        .add_light(device, queue, point(Vec3::new(0., 0., 1.), 4.))
        .unwrap();
    harness.frame(&mut scene, &input());
    // The segments cross the blocker at x = -0.075 and +0.075 m, U = 0.35
    // and 0.65.
    let expected = [
        (Vec3::new(-0.15, 0., -1.), 1.),
        (Vec3::new(0.15, 0., -1.), 0.),
    ];
    harness.expect(light, &expected, "the camera's view");
    harness.expect_seen(light, &expected, Seen::RayHit, "ray hits");
}

// The cut-out is taken where the base map's slot samples (Material map
// coordinates): on the second UV set, through its transform. Plausible
// defects: a masked caster's vertex stage passing the first set whatever
// the slot names, or its fragment skipping the transform, in the frame's
// faces or their static layers; for a material with a shader, its masked
// casters (`ShadedMaskedCaster`) not carrying the second set to the
// surface they evaluate. The blocker of the test above, but its first set
// lies wholly in the map's opaque half, and its second set holds the first
// test's coordinates mirrored in U, which the slot's transform (offset
// (1, 0), scale (-1, 1): u' = 1 - u) mirrors back. Read from the first set
// both receivers are shadowed; from the second untransformed, the two
// swap. Drawn by the plain masked casters, then through a shader that
// passes the material's surface through.
#[test]
fn masked_casters_cut_out_where_their_base_map_samples() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    for shaded in [false, true] {
        let mut blocker = blocker();
        for (vertex, [u, v]) in
            blocker.meshes[0]
                .vertices
                .iter_mut()
                .zip([[0., 1.], [1., 1.], [1., 0.], [0., 0.]])
        {
            vertex.uv = [0.9, 0.5];
            vertex.uv1 = [1. - u, v];
        }
        let mut blocker = test_support::masked(blocker, 0.5);
        let base = blocker.materials[0].base_texture.as_mut().unwrap();
        base.uv_set = asset::UvSet::Uv1;
        base.transform = asset::UvTransform {
            offset: [1., 0.],
            rotation: 0.,
            scale: [-1., 1.],
        };
        let (device, queue) = (&harness.device, &harness.queue);
        let mut scene = Scene::new(device, queue);
        let ids = scene.add_asset(device, queue, blocker).unwrap();
        if shaded {
            let shader = scene
                .add_shader(crate::ShaderSource {
                    label: "the material's own coverage".into(),
                    wgsl: r#"
struct ShaderParams { value:vec4<f32>, }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex { return v; }
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface { return s; }
"#
                    .into(),
                })
                .unwrap();
            test_support::set_shader(&mut scene, queue, ids.materials[0], (shader, 0.));
        }
        scene
            .add_instance(device, queue, at(ids.model, Vec3::ZERO), Mobility::Static)
            .unwrap();
        let light = scene
            .add_light(device, queue, point(Vec3::new(0., 0., 1.), 4.))
            .unwrap();
        harness.frame(&mut scene, &input());
        let expected = [
            (Vec3::new(-0.15, 0., -1.), 1.),
            (Vec3::new(0.15, 0., -1.), 0.),
        ];
        let label = if shaded { "with a shader" } else { "plain" };
        harness.expect(light, &expected, &format!("the camera's view, {label}"));
        harness.expect_seen(
            light,
            &expected,
            Seen::RayHit,
            &format!("ray hits, {label}"),
        );
    }
}

/// A scene of `world` as a static instance, and the identities of a
/// double-sided blocker it may place.
fn scene(harness: &Harness, world: Vec<asset::CpuMesh>) -> (Scene, AssetIds) {
    let (device, queue) = (&harness.device, &harness.queue);
    let mut scene = Scene::new(device, queue);
    if !world.is_empty() {
        test_support::add_static(device, queue, &mut scene, asset(world));
    }
    let blocker = scene.add_asset(device, queue, blocker()).unwrap();
    (scene, blocker)
}

// Plausible defects: face sign/axis errors between the face views, their
// atlas slots and the lookup, clip-depth mismatch, static range culling
// omissions, stale moving casters, accidentally hiding capture-visible
// casters, single-sided casters writing from the wrong side, or a cached
// face kept after its static instance, its model or its light changed.
// The oracle is geometric placement: a square lies between source and
// receiver or wholly outside that segment, and faces the source or turns
// away from it. No production sampling math predicts results.
#[test]
fn point_light_shadows_follow_current_opaque_blockers() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let axes = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    let perpendicular = [Vec3::Y, Vec3::Y, Vec3::Z, Vec3::Z, Vec3::X, Vec3::X];
    let (mut scene, moving) = scene(
        &harness,
        axes.into_iter()
            .zip(perpendicular)
            .map(|(axis, p)| plane(axis * 2., p * 0.6, axis.cross(p) * 0.6))
            .collect(),
    );
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let input = input();
    let light = scene
        .add_light(&device, &queue, point(Vec3::ZERO, 9.))
        .unwrap();
    let mut expected = Vec::new();
    for (axis, p) in axes.into_iter().zip(perpendicular) {
        expected.extend([(axis * 4., 0.), (axis, 1.), (axis * 4. + p * 2., 1.)]);
    }
    harness.frame(&mut scene, &input);
    harness.expect(light, &expected, "six face blockers");
    // An instance hidden from the main camera must still occlude the light.
    let blocker = |x| at(moving.model, Vec3::new(x, 0., 2.));
    let instance = scene
        .add_instance(&device, &queue, blocker(1.), Mobility::Moving)
        .unwrap();
    harness.frame(&mut scene, &input);
    harness.expect(
        light,
        &[(Vec3::new(2., 0., 4.), 0.), (Vec3::new(-2., 0., 4.), 1.)],
        "hidden opaque instance",
    );
    scene.set_instance(&queue, instance, blocker(-1.)).unwrap();
    harness.frame(&mut scene, &input);
    harness.expect(
        light,
        &[(Vec3::new(2., 0., 4.), 1.), (Vec3::new(-2., 0., 4.), 0.)],
        "current moving instance",
    );
    // A single-sided blocker casts from its front faces, as the directional
    // light's do: turned away from the light it casts nothing, and facing it,
    // it shadows the receiver behind it.
    let material = moving.materials[0];
    let mut values = scene.material(material).unwrap();
    values.double_sided = false;
    scene.set_material(&queue, material, values).unwrap();
    for (turn, visibility, label) in [
        (0., 1., "single-sided blocker facing away"),
        (
            std::f32::consts::PI,
            0.,
            "single-sided blocker facing the light",
        ),
    ] {
        let pose = Mat4::from_translation(Vec3::new(-1., 0., 2.)) * Mat4::from_rotation_y(turn);
        scene
            .set_instance(
                &queue,
                instance,
                InstanceState {
                    pose,
                    ..blocker(-1.)
                },
            )
            .unwrap();
        harness.frame(&mut scene, &input);
        harness.expect(light, &[(Vec3::new(-2., 0., 4.), visibility)], label);
    }
    values.double_sided = true;
    scene.set_material(&queue, material, values).unwrap();
    scene
        .set_instance(
            &queue,
            instance,
            InstanceState {
                capture_visible: false,
                ..blocker(-1.)
            },
        )
        .unwrap();
    // A static blocker casts through its model's clusters, whose bounds
    // follow its pose and its model's replaced geometry, and its static
    // edits mark the faces it leaves and enters.
    let fixed = scene
        .add_instance(
            &device,
            &queue,
            at(moving.model, Vec3::new(1., 0., 2.)),
            Mobility::Static,
        )
        .unwrap();
    let ahead = [(Vec3::new(2., 0., 4.), 0.), (Vec3::new(4., 0., 2.), 1.)];
    let aside = [(Vec3::new(2., 0., 4.), 1.), (Vec3::new(4., 0., 2.), 0.)];
    harness.frame(&mut scene, &input);
    harness.expect(light, &ahead, "static instance");
    scene
        .set_instance(&queue, fixed, at(moving.model, Vec3::new(2., 0., 1.)))
        .unwrap();
    harness.frame(&mut scene, &input);
    harness.expect(light, &aside, "posed static instance");
    let shifted = plane(Vec3::new(-1., 0., 1.), Vec3::X * 0.25, Vec3::Y * 0.25);
    scene
        .set_model(
            &device,
            &queue,
            moving.model,
            PreparedModel::new(vec![ModelMesh {
                vertices: shifted.vertices,
                indices: shifted.indices,
                material: moving.materials[0],
                deformation: Default::default(),
            }])
            .unwrap(),
        )
        .unwrap();
    harness.frame(&mut scene, &input);
    harness.expect(light, &ahead, "static instance of replaced geometry");
    scene.remove_instance(fixed).unwrap();
    harness.frame(&mut scene, &input);
    harness.expect(light, &aside[..1], "removed static instance");
    // Moving the source requires all faces to use the new light origin.
    scene
        .set_light(&queue, light, point(Vec3::new(6., 0., 0.), 9.))
        .unwrap();
    harness.frame(&mut scene, &input);
    // Receivers the faces drawn from the old origin would shadow, or not.
    harness.expect(
        light,
        &[
            (Vec3::ZERO, 0.),
            (Vec3::new(5., 0., 0.), 1.),
            (Vec3::new(9., 0., 0.), 1.),
            (Vec3::new(6., 0., 4.), 1.),
        ],
        "moving source",
    );
}

// Plausible defects (sgl#945; S-30, S-32): an instance its material
// override fades still drawn into a local light's shadow; its fade, which
// moves nothing, leaving the shadow it cast in the frame face's cache (a
// moving instance) or in the static layer (a static one), or its end leaving
// the hole; a tint, which casts as before, taken for a fade. The oracle is
// geometric and the override's contract: each blocker lies between the
// light and its receiver, and casts unless its override's alpha is under
// 0.999, when it is drawn blended, which casts no shadow.
#[test]
fn an_instance_its_override_fades_casts_no_shadow_from_its_next_frame() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (mut scene, blocker) = scene(&harness, Vec::new());
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let input = input();
    let light = scene
        .add_light(&device, &queue, point(Vec3::ZERO, 9.))
        .unwrap();
    let mut place = |x, mobility| {
        let state = at(blocker.model, Vec3::new(x, 0., 2.));
        scene
            .add_instance(&device, &queue, state, mobility)
            .unwrap()
    };
    let moving = place(1., Mobility::Moving);
    let fixed = place(-1., Mobility::Static);
    let over = |alpha| {
        Some(crate::MaterialOverride {
            tint: [1., 0.3, 0.3],
            alpha,
            emits_into_gi: true,
            emissive: [0.; 3],
        })
    };
    // Each step's overrides of the moving and the static blocker, and the
    // light's visibility behind each.
    let steps = [
        ("plain", None, None, [0., 0.]),
        ("the moving one faded", over(0.5), None, [1., 0.]),
        ("both faded", over(0.5), over(0.2), [1., 1.]),
        ("the moving one tinted", over(1.), over(0.2), [0., 1.]),
        ("both tinted", over(1.), over(1.), [0., 0.]),
        ("the static one faded", None, over(0.99), [0., 1.]),
    ];
    for (label, moving_override, fixed_override, visible) in steps {
        for (instance, over) in [(moving, moving_override), (fixed, fixed_override)] {
            scene
                .set_instance_material_override(&queue, instance, over)
                .unwrap();
        }
        harness.frame(&mut scene, &input);
        harness.expect(
            light,
            &[
                (Vec3::new(2., 0., 4.), visible[0]),
                (Vec3::new(-2., 0., 4.), visible[1]),
            ],
            label,
        );
    }
}

/// A light at the origin reaching 9 m with a static blocker at +X, and a
/// moving blocker far outside its range.
fn cached_scene(harness: &mut Harness) -> (Scene, LightId, InstanceId, crate::ModelId) {
    let (mut scene, moving) = scene(
        harness,
        vec![plane(Vec3::X * 2., Vec3::Y * 0.6, Vec3::Z * 0.6)],
    );
    let (device, queue) = (&harness.device, &harness.queue);
    let light = scene
        .add_light(device, queue, point(Vec3::ZERO, 9.))
        .unwrap();
    let far = scene
        .add_instance(
            device,
            queue,
            at(moving.model, Vec3::new(0., 0., 50.)),
            Mobility::Moving,
        )
        .unwrap();
    (scene, light, far, moving.model)
}

const BEHIND_STATIC: Vec3 = Vec3::new(4., 0., 0.);
const BEHIND_MOVING: Vec3 = Vec3::new(0., 0., 4.);

// Plausible defects: a cache that never hits (every face redrawn each frame,
// the cost the atlas exists to avoid), one that hits when a caster entered or
// left a light's range or moved within it (a stale shadow), or one that
// reuses a static layer for a face whose moving casters changed without
// redrawing them over it. The oracles are the draws the production encoder
// issued into the atlas, and the light's visibility behind each blocker.
#[test]
fn a_frame_in_which_nothing_moved_in_range_draws_no_shadows() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (mut scene, light, far, model) = cached_scene(&mut harness);
    let queue = harness.queue.clone();
    let input = input();
    let first = harness.frame(&mut scene, &input);
    assert!(
        first.layers_drawn > 0 && first.draws > 0,
        "first frame: {first:?}"
    );
    // The far instance moves, but nowhere near the light.
    for z in [51., 52.] {
        scene
            .set_instance(&queue, far, at(model, Vec3::new(0., 0., z)))
            .unwrap();
        let stats = harness.frame(&mut scene, &input);
        assert_eq!(stats.draws, 0, "out of range: {stats:?}");
        assert_eq!(stats.shadowed, 1, "out of range: {stats:?}");
    }
    harness.expect(
        light,
        &[(BEHIND_STATIC, 0.), (BEHIND_MOVING, 1.)],
        "cached static layer",
    );
    // Moving it into range shadows the point behind it, over the cached
    // static layer.
    scene
        .set_instance(&queue, far, at(model, Vec3::new(0., 0., 2.)))
        .unwrap();
    let entered = harness.frame(&mut scene, &input);
    assert!(
        entered.draws > 0 && entered.layers_drawn == 0,
        "entered range: {entered:?}"
    );
    harness.expect(
        light,
        &[(BEHIND_STATIC, 0.), (BEHIND_MOVING, 0.)],
        "moved into range",
    );
    // Staying put draws nothing and keeps its shadow.
    let still = harness.frame(&mut scene, &input);
    assert_eq!(still.draws, 0, "still in range: {still:?}");
    harness.expect(light, &[(BEHIND_MOVING, 0.)], "still in range");
    // Leaving the range redraws the face it left.
    scene
        .set_instance(&queue, far, at(model, Vec3::new(0., 0., 50.)))
        .unwrap();
    let left = harness.frame(&mut scene, &input);
    assert!(left.draws > 0, "left range: {left:?}");
    harness.expect(
        light,
        &[(BEHIND_STATIC, 0.), (BEHIND_MOVING, 1.)],
        "left range",
    );
}

// Plausible defects: a cache that commits what a frame drew before the frame
// is submitted and finished (S3D-4), so a dropped encoder, or a submitted
// frame the game never finished, leaves the cache believing the atlas holds
// what it does not. The oracle is the light's visibility behind the moving
// blocker, which the cache must redraw to its current place.
#[test]
fn unfinished_frames_leave_nothing_reusable() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (mut scene, light, far, model) = cached_scene(&mut harness);
    let queue = harness.queue.clone();
    let input = input();
    harness.frame(&mut scene, &input);
    // A frame with the blocker in range, dropped unsubmitted.
    scene
        .set_instance(&queue, far, at(model, Vec3::new(0., 0., 2.)))
        .unwrap();
    drop(harness.encode(&mut scene, &input));
    let redrawn = harness.frame(&mut scene, &input);
    assert!(redrawn.draws > 0, "after a dropped frame: {redrawn:?}");
    harness.expect(light, &[(BEHIND_MOVING, 0.)], "after a dropped frame");
    // A frame with the blocker out of range, submitted but not finished,
    // then the blocker back where the last finished frame drew it.
    scene
        .set_instance(&queue, far, at(model, Vec3::new(0., 0., 50.)))
        .unwrap();
    let encoder = harness.encode(&mut scene, &input);
    harness.queue.submit([encoder.finish()]);
    scene
        .set_instance(&queue, far, at(model, Vec3::new(0., 0., 2.)))
        .unwrap();
    harness.frame(&mut scene, &input);
    harness.expect(
        light,
        &[(BEHIND_MOVING, 0.)],
        "after a submitted, unfinished frame",
    );
}

// Plausible defects: a change of shadow quality that leaves lit group 0
// binding the old atlas, keeps placements made in the old atlas's layout
// (slots past the new atlas's edge, or records naming the old places), or
// keeps static layers or frame faces the old atlas held as if the new one
// held them, so a shadow vanishes, stays where it was or falls elsewhere.
// The oracle is geometric placement, as above, on the first frame at each
// quality: the moving blocker comes and goes with each change, so an atlas
// kept from the last quality shows where it was.
#[test]
fn shadows_follow_a_change_of_shadow_quality() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (mut scene, light, far, model) = cached_scene(&mut harness);
    let queue = harness.queue.clone();
    let input = input();
    harness.frame(&mut scene, &input);
    for (quality, z) in [
        (ShadowQuality::Low, 2.),
        (ShadowQuality::High, 50.),
        (ShadowQuality::Low, 50.),
        (ShadowQuality::High, 2.),
    ] {
        harness.settings.shadow_quality = quality;
        scene
            .set_instance(&queue, far, at(model, Vec3::new(0., 0., z)))
            .unwrap();
        let stats = harness.frame(&mut scene, &input);
        let label = format!("{quality:?}, moving blocker at z = {z}");
        assert_eq!(stats.shadowed, 1, "{label}: {stats:?}");
        let behind_moving = if z < 9. { 0. } else { 1. };
        harness.expect(
            light,
            &[
                (BEHIND_STATIC, 0.),
                (BEHIND_MOVING, behind_moving),
                (-BEHIND_STATIC, 1.),
            ],
            &label,
        );
    }
}

/// The sizes of the textures `view`'s group 0 binds for the frame's
/// local-light atlas and its static layers, read from the views themselves.
fn bound_atlases(view: &crate::View) -> [[u32; 2]; 2] {
    let maps = &view.bindings.shadow_maps;
    [&maps.local_atlas, &maps.local_layers].map(|atlas| {
        let texture = atlas.texture();
        [texture.width(), texture.height()]
    })
}

/// The camera of `input` moved `offset` along +X: from 100 m, it sees
/// nothing a light near the origin reaches.
fn input_from(offset: Vec3) -> FrameInput {
    FrameInput::new(Camera {
        view: Mat4::from_translation(-offset),
        projection: Mat4::IDENTITY,
        eye: offset,
    })
}

// Plausible defects: atlases created with the view, which holds them
// whether or not a light ever casts in it (the memory a view without local
// shadows does not need); atlases created after the frame that first
// places a shadow draws its faces or samples them, so that frame's light is
// unshadowed or its faces are drawn into nothing; a quality change that
// leaves the old size bound, creates atlases for a view that has no
// shadow, or creates them again at the new size for a view whose atlases
// it released while it places none. The oracles: the textures the view's
// group 0 binds, one texel while nothing is placed since the atlases were
// created or last released, and the shadow quality's atlas once something
// is (4096² at High, 2048² at Low, the README's sizes); and the light's
// visibility behind a static blocker on the frame that first places it, to
// the camera and to ray hits, which sample the static layers, geometric
// as above.
#[test]
fn local_atlases_are_created_by_the_first_placed_shadow_at_the_quality_s_size() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (mut scene, _) = scene(
        &harness,
        vec![plane(Vec3::X * 2., Vec3::Y * 0.6, Vec3::Z * 0.6)],
    );
    let input = input();
    for quality in [ShadowQuality::High, ShadowQuality::Low] {
        harness.settings.shadow_quality = quality;
        let stats = harness.frame(&mut scene, &input);
        assert_eq!(stats.shadowed, 0, "{quality:?} without a light: {stats:?}");
        assert_eq!(
            bound_atlases(&harness.renderer.view),
            [[1, 1]; 2],
            "{quality:?} without a shadowed light"
        );
    }
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let light = scene
        .add_light(&device, &queue, point(Vec3::ZERO, 9.))
        .unwrap();
    for (quality, size) in [
        (ShadowQuality::Low, 2048),
        (ShadowQuality::High, 4096),
        (ShadowQuality::Low, 2048),
    ] {
        harness.settings.shadow_quality = quality;
        if size == 2048 && bound_atlases(&harness.renderer.view)[0] == [4096; 2] {
            // A change of quality while the light is out of view releases
            // the atlases and creates none.
            let away = harness.frame(&mut scene, &input_from(Vec3::X * 100.));
            assert_eq!(away.shadowed, 0, "{quality:?}, the light away: {away:?}");
            assert_eq!(
                bound_atlases(&harness.renderer.view),
                [[1, 1]; 2],
                "{quality:?}, released while no shadow is placed"
            );
        }
        let stats = harness.frame(&mut scene, &input);
        assert_eq!(stats.shadowed, 1, "{quality:?}: {stats:?}");
        assert_eq!(
            bound_atlases(&harness.renderer.view),
            [[size, size]; 2],
            "{quality:?} with a shadowed light"
        );
        let expected = [(BEHIND_STATIC, 0.), (-BEHIND_STATIC, 1.)];
        harness.expect(light, &expected, &format!("{quality:?}, camera"));
        harness.expect_seen(
            light,
            &expected,
            Seen::RayHit,
            &format!("{quality:?}, ray hits"),
        );
    }
}

// Plausible defects: atlases released when no light is shadowed, which
// recreates them, and redraws every static layer, each time a light
// leaves the view and returns; or kept but with their static layers
// forgotten. The oracles: the textures group 0 binds are the same ones
// across frames that place no shadow, and the frame the light returns to
// draws no static layer and the shadow behind the static blocker is still
// there, geometric as above.
#[test]
fn local_atlases_and_their_static_layers_outlast_frames_without_a_shadow() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (mut scene, light, _, _) = cached_scene(&mut harness);
    let input = input();
    harness.frame(&mut scene, &input);
    let maps = &harness.renderer.view.bindings.shadow_maps;
    let created = [maps.local_atlas.clone(), maps.local_layers.clone()];
    for _ in 0..2 {
        let stats = harness.frame(&mut scene, &input_from(Vec3::X * 100.));
        assert_eq!(stats.shadowed, 0, "the light out of view: {stats:?}");
        let maps = &harness.renderer.view.bindings.shadow_maps;
        assert!(
            [&maps.local_atlas, &maps.local_layers] == [&created[0], &created[1]],
            "the atlases were replaced while no shadow was placed"
        );
    }
    let back = harness.frame(&mut scene, &input);
    assert_eq!(back.shadowed, 1, "the light back in view: {back:?}");
    assert_eq!(back.layers_drawn, 0, "the light back in view: {back:?}");
    harness.expect(
        light,
        &[(BEHIND_STATIC, 0.), (BEHIND_MOVING, 1.)],
        "the light back in view",
    );
}

// Plausible defects: one view's placed shadow creating atlases in every
// view of the renderer, or views sharing one pair, so a view whose camera
// sees no shadowed light holds full-size atlases, or two views draw into
// each other's. The oracle: the textures each view's group 0 binds, one
// texel for a view whose camera no shadowed light reaches, and the
// quality's atlas, its own, for each view whose camera one does.
#[test]
fn each_view_creates_its_own_local_atlases_for_its_own_shadows() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (mut scene, _, _, _) = cached_scene(&mut harness);
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let mut other = crate::View::new(
        &harness.renderer.renderer,
        &device,
        &queue,
        shading::gbuffer::COLOR,
        [64, 64],
        1.,
        &harness.settings,
    )
    .unwrap();
    let output =
        crate::view::targets::target(&device, "other view", [64, 64], shading::gbuffer::COLOR);
    for (other_input, other_size) in [(input_from(Vec3::X * 100.), 1), (input(), 4096)] {
        let mut encoder = device.create_command_encoder(&Default::default());
        let renderer = &mut harness.renderer;
        renderer.renderer.render(
            &device,
            &queue,
            &mut encoder,
            &mut scene,
            &mut [
                crate::ViewFrame {
                    view: &mut renderer.view,
                    input: &input(),
                    settings: &harness.settings,
                    output: crate::ViewOutput::Texture(&harness.output),
                    timing: None,
                },
                crate::ViewFrame {
                    view: &mut other,
                    input: &other_input,
                    settings: &harness.settings,
                    output: crate::ViewOutput::Texture(&output),
                    timing: None,
                },
            ],
        );
        queue.submit([encoder.finish()]);
        renderer.renderer.finish_frame(&mut scene);
        let first = &renderer.view;
        assert_eq!(bound_atlases(first), [[4096, 4096]; 2], "the first view");
        assert_eq!(
            bound_atlases(&other),
            [[other_size, other_size]; 2],
            "the other view, {} shadowed lights",
            other.local_shadow_stats().shadowed
        );
        let (mine, theirs) = (&first.bindings.shadow_maps, &other.bindings.shadow_maps);
        assert!(
            mine.local_atlas != theirs.local_atlas && mine.local_layers != theirs.local_layers,
            "two views bind one atlas"
        );
    }
}

// Plausible defects: the Low quality's camera shadows taking Castaño's
// kernel, as High's do, rather than Godot's hard filter. The oracle is the
// filters' footprints: one hardware 2×2 comparison blends the four texels
// about a point, so the light rises from none to full across one texel; the
// 9-tap kernel spans five. Low's texels are twice High's, so across the
// static blocker's shadow edge Low's camera penumbra is narrower than
// High's, where the kernel's would be twice as wide.
#[test]
fn the_low_quality_takes_its_camera_shadows_with_one_hardware_tap() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    // Castaño's fixed 9-tap Gaussian kernel at High (soft shadows off).
    harness.settings.antialiasing = Antialiasing::Off;
    harness.settings.soft_shadows = crate::settings::SoftShadows::Off;
    let (mut scene, light, _, _) = cached_scene(&mut harness);
    let input = input();
    // The blocker's edge at z = 0.6, 2 m from the light, falls at z = 1.2 on
    // receivers 4 m from it.
    let receivers: Vec<_> = (0..=120)
        .map(|step| (Vec3::new(4., 0., 0.9 + step as f32 * 0.005), Vec3::ZERO))
        .collect();
    let mut penumbra = |quality| {
        harness.settings.shadow_quality = quality;
        harness.frame(&mut scene, &input);
        let visibility = harness.visibility(light, &receivers, Seen::Camera);
        assert!(
            visibility[0] < 0.01 && visibility[120] > 0.99,
            "{quality:?}: the receivers do not cross the shadow's edge: {visibility:?}"
        );
        visibility
            .iter()
            .filter(|v| (0.01..0.99).contains(*v))
            .count()
    };
    let high = penumbra(ShadowQuality::High);
    let low = penumbra(ShadowQuality::Low);
    assert!(
        low > 0 && low < high,
        "the penumbra spans {low} receivers at Low and {high} at High"
    );
}

// Plausible defects: static edits that mark nothing stale (a static instance
// added or removed in a light's range leaves its old shadow), or that mark
// every face stale wherever they are, beyond the light's range or in its
// range but outside a face. The oracles are the light's visibility behind
// the added instance, and the static layers and draws the encoder issued.
#[test]
fn static_edits_restale_only_the_faces_they_reach() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (mut scene, light, _, model) = cached_scene(&mut harness);
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let input = input();
    harness.frame(&mut scene, &input);
    let away = scene
        .add_instance(
            &device,
            &queue,
            at(model, Vec3::new(30., 0., 0.)),
            Mobility::Static,
        )
        .unwrap();
    let stats = harness.frame(&mut scene, &input);
    assert_eq!(stats.draws, 0, "static edit out of range: {stats:?}");
    scene.remove_instance(away).unwrap();
    // In range, and only in the -Z face's view.
    let behind = scene
        .add_instance(
            &device,
            &queue,
            at(model, Vec3::new(0., 0., -4.)),
            Mobility::Static,
        )
        .unwrap();
    let stats = harness.frame(&mut scene, &input);
    assert_eq!(stats.layers_drawn, 1, "static edit in one face: {stats:?}");
    scene.remove_instance(behind).unwrap();
    harness.frame(&mut scene, &input);
    let near = scene
        .add_instance(
            &device,
            &queue,
            at(model, Vec3::new(0., 0., 2.)),
            Mobility::Static,
        )
        .unwrap();
    let stats = harness.frame(&mut scene, &input);
    assert!(stats.layers_drawn > 0, "static edit in range: {stats:?}");
    harness.expect(
        light,
        &[(BEHIND_MOVING, 0.), (BEHIND_STATIC, 0.)],
        "static instance added in range",
    );
    scene.remove_instance(near).unwrap();
    harness.frame(&mut scene, &input);
    harness.expect(
        light,
        &[(BEHIND_MOVING, 1.), (BEHIND_STATIC, 0.)],
        "static instance removed in range",
    );
}

// Plausible defects: a frame's static edits merged into fewer boxes than
// there are edits, so a box that joins edits on either side of a light
// restales faces that none of them reaches; Godot b130438 dirties only the
// lights an edited instance pairs with. The oracle is each edit's place:
// seventeen static instances added in one frame, every one beyond the
// light's range, the last 30 m to one side of it and the one before 30 m to
// the other (the pair a 16-box merge joined across the light), leave every
// face untouched.
#[test]
fn edits_beyond_a_light_leave_its_faces_however_many_there_are() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (mut scene, _, _, model) = cached_scene(&mut harness);
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let input = input();
    harness.frame(&mut scene, &input);
    let ring = (0..15).map(|step| {
        let angle = (step as f32 * 24.).to_radians();
        Vec3::new(angle.cos(), 0., angle.sin()) * 100.
    });
    for position in ring.chain([Vec3::X * 30., Vec3::NEG_X * 30.]) {
        scene
            .add_instance(&device, &queue, at(model, position), Mobility::Static)
            .unwrap();
    }
    let stats = harness.frame(&mut scene, &input);
    assert_eq!(
        (stats.layers_drawn, stats.draws),
        (0, 0),
        "edits beyond the light's range: {stats:?}"
    );
}

// Plausible defects: a spot's face projected differently when drawn and when
// sampled, or a spot wider than one face missing the faces its cone reaches.
// The oracle is geometric placement within each cone.
#[test]
fn spot_lights_shadow_within_their_cones() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let side = Vec3::new(0.866, -0.5, 0.);
    let (mut scene, _) = scene(
        &harness,
        vec![
            plane(Vec3::X * 2., Vec3::Y * 0.3, Vec3::Z * 0.3),
            plane(Vec3::new(0.75, -2., 0.), Vec3::X * 0.3, Vec3::Z * 0.3),
            plane(side * 2., Vec3::Z * 0.3, side.cross(Vec3::Z) * 0.3),
        ],
    );
    let spot = |direction, outer_angle| Light {
        shape: LightShape::Spot {
            direction,
            inner_angle: 0.,
            outer_angle,
            radius: LightShape::DEFAULT_RADIUS,
        },
        ..point(Vec3::ZERO, 9.)
    };
    let narrow = scene
        .add_light(&device, &queue, spot(Vec3::X, 0.4))
        .unwrap();
    let input = input();
    harness.frame(&mut scene, &input);
    // Receivers just inside and just outside the blocker's shadow, which
    // spans 0.6 m either side of the axis 4 m away, across the face.
    harness.expect(
        narrow,
        &[
            (Vec3::X * 4., 0.),
            (Vec3::X, 1.),
            (Vec3::new(4., 0.5, 0.), 0.),
            (Vec3::new(4., -0.5, 0.), 0.),
            (Vec3::new(4., 0., 0.5), 0.),
            (Vec3::new(4., 0., -0.5), 0.),
            (Vec3::new(4., 0.7, 0.), 1.),
            (Vec3::new(4., -0.7, 0.), 1.),
            (Vec3::new(4., 0., 0.7), 1.),
            (Vec3::new(4., 0., -0.7), 1.),
        ],
        "narrow spot",
    );
    scene
        .set_light(&queue, narrow, spot(Vec3::NEG_Y, 1.2))
        .unwrap();
    harness.frame(&mut scene, &input);
    harness.expect(
        narrow,
        &[
            (Vec3::new(1.5, -4., 0.), 0.),
            (Vec3::new(-1.5, -4., 0.), 1.),
            (side * 4., 0.),
            (side * 4. + Vec3::Z, 1.),
        ],
        "wide spot",
    );
}

// Plausible defects: a rectangle that draws the cube face behind it, which
// nothing it lights samples, misses a face its half-space reaches, or casts
// from anywhere but its centre. The oracles are the faces the production
// encoder drew into the static atlas, five for a face looking down an axis,
// and geometric placement of blockers between its centre and receivers.
#[test]
fn rect_lights_shadow_their_half_space_from_their_centres() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let (mut scene, _) = scene(
        &harness,
        vec![
            plane(Vec3::new(0., -2., 0.), Vec3::X * 0.3, Vec3::Z * 0.3),
            plane(Vec3::new(2., -0.5, 0.), Vec3::Y * 0.3, Vec3::Z * 0.3),
        ],
    );
    let rect = scene
        .add_light(
            &device,
            &queue,
            Light {
                shape: LightShape::Rect {
                    direction: Vec3::NEG_Y,
                    width_axis: Vec3::X,
                    width: 0.4,
                    height: 0.2,
                },
                ..point(Vec3::ZERO, 9.)
            },
        )
        .unwrap();
    let stats = harness.frame(&mut scene, &input());
    assert_eq!(stats.layers_drawn, 5, "a downward rectangle: {stats:?}");
    harness.expect(
        rect,
        &[
            (Vec3::new(0., -4., 0.), 0.),
            (Vec3::new(1.5, -4., 0.), 1.),
            (Vec3::new(4., -1., 0.), 0.),
            (Vec3::new(4., -1., 1.5), 1.),
        ],
        "rectangle",
    );
}

// A missing map used to let the far light shine through its own blocker.
// Compare opposite receivers of that light and of the nearest light, then
// move past enough competitors to bring the far light back into the atlas.
// This distinguishes a closed fallback from permanently suppressing lights.
#[test]
fn atlas_overflow_withholds_shadowed_light_and_recovers() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    // Point lights 2 m apart down the camera's view, each with a blocker
    // half a metre to its side; the nearest are added last.
    let count = 240;
    let position = |i: usize| Vec3::new(0., 0., -5. - 2. * (count - 1 - i) as f32);
    let (mut scene, _) = scene(
        &harness,
        (0..count)
            .map(|i| plane(position(i) + Vec3::X * 0.5, Vec3::Y * 0.2, Vec3::Z * 0.2))
            .collect(),
    );
    let lights: Vec<_> = (0..count)
        .map(|i| {
            scene
                .add_light(&device, &queue, point(position(i), 1.5))
                .unwrap()
        })
        .collect();
    // The second-farthest light deliberately keeps part of its output.
    scene
        .set_light(
            &queue,
            lights[1],
            Light {
                shadow_opacity: 0.75,
                ..point(position(1), 1.5)
            },
        )
        .unwrap();
    let input = |eye: Vec3| {
        FrameInput::new(Camera {
            view: Mat4::from_translation(-eye),
            projection: crate::perspective(1., 1., 0.1),
            eye,
        })
    };
    let stats = harness.frame(&mut scene, &input(Vec3::ZERO));
    assert_eq!(stats.shadowed + stats.unshadowed, count, "{stats:?}");
    assert!(stats.unshadowed >= 2, "{stats:?}");
    let behind = |i: usize| position(i) + Vec3::X;
    let open = |i: usize| position(i) - Vec3::X;
    for seen in [Seen::Camera, Seen::RayHit, Seen::Fog] {
        harness.expect_seen(
            lights[count - 1],
            &[(behind(count - 1), 0.), (open(count - 1), 1.)],
            seen,
            "nearest",
        );
        harness.expect_seen(
            lights[0],
            &[(behind(0), 0.), (open(0), 0.)],
            seen,
            "overflow",
        );
        harness.expect_seen(lights[1], &[(behind(1), 0.25)], seen, "partial opacity");
    }
    let back = [(behind(0), Vec3::X), (open(0), Vec3::NEG_X)];
    let transmitted = harness.side_visibility(lights[0], &back, Seen::Camera, Side::Other);
    assert!(transmitted.iter().all(|v| *v < 0.01), "{transmitted:?}");

    let recovered = harness.frame(&mut scene, &input(Vec3::NEG_Z * 48.));
    assert_eq!(recovered.unshadowed, 0, "{recovered:?}");
    for seen in [Seen::Camera, Seen::RayHit, Seen::Fog] {
        harness.expect_seen(
            lights[0],
            &[(behind(0), 0.), (open(0), 1.)],
            seen,
            "readmitted",
        );
    }
    let transmitted = harness.side_visibility(lights[0], &back, Seen::Camera, Side::Other);
    assert!(
        transmitted[0] < 0.01 && transmitted[1] > 0.99,
        "{transmitted:?}"
    );
}

// A reflection can see the wall even when the camera sees no point in
// this light's range. A missing map must not make the wall transparent.
// An explicitly unshadowed light is the positive off-camera control.
#[test]
fn off_camera_shadow_requests_do_not_leak_into_reflected_hits() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (mut scene, light, _, _) = cached_scene(&mut harness);
    let queue = harness.queue.clone();
    let away = input_from(Vec3::X * 100.);
    for (casts_shadow, shadow_opacity, expected) in [
        (true, 1., 0.),
        (true, 0.75, 0.25),
        (false, 1., 1.),
        (true, 0., 1.),
    ] {
        scene
            .set_light(
                &queue,
                light,
                Light {
                    casts_shadow,
                    shadow_opacity,
                    ..point(Vec3::ZERO, 9.)
                },
            )
            .unwrap();
        let stats = harness.frame(&mut scene, &away);
        assert_eq!(stats.shadowed + stats.unshadowed, 0, "{stats:?}");
        harness.expect_seen(
            light,
            &[(BEHIND_STATIC, expected)],
            Seen::RayHit,
            "outside camera",
        );
    }
    scene
        .set_light(&queue, light, point(Vec3::ZERO, 9.))
        .unwrap();
    harness.frame(&mut scene, &input());
    harness.expect_seen(
        light,
        &[(BEHIND_STATIC, 0.), (-BEHIND_STATIC, 1.)],
        Seen::RayHit,
        "map available",
    );
    harness.frame(&mut scene, &away);
    harness.expect_seen(light, &[(BEHIND_STATIC, 0.)], Seen::RayHit, "culled again");
}

// Probe captures and ray hits show static content: they sample the static
// layers, which hold a face's static casters and none of its moving ones.
// Plausible defects: ray hits bound to the frame's atlas (moving casters
// shadow the static world they reflect), static layers that miss their
// static casters, or a light that moved this frame, whose layers are stale,
// sampled anyway. The oracle is geometric placement behind each blocker.
#[test]
fn ray_hits_sample_the_static_layers() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (mut scene, light, far, model) = cached_scene(&mut harness);
    let queue = harness.queue.clone();
    let input = input();
    scene
        .set_instance(&queue, far, at(model, Vec3::new(0., 0., 2.)))
        .unwrap();
    harness.frame(&mut scene, &input);
    harness.expect(light, &[(BEHIND_STATIC, 0.), (BEHIND_MOVING, 0.)], "camera");
    harness.expect_seen(
        light,
        &[(BEHIND_STATIC, 0.), (BEHIND_MOVING, 1.)],
        Seen::RayHit,
        "ray hits",
    );
    // A light that moved this frame drew every caster into its faces, and
    // its static layers hold nothing yet.
    scene
        .set_light(&queue, light, point(Vec3::new(0., 0.1, 0.), 9.))
        .unwrap();
    harness.frame(&mut scene, &input);
    harness.expect(light, &[(BEHIND_STATIC, 0.)], "camera of a moved light");
    harness.expect_seen(
        light,
        &[(BEHIND_STATIC, 1.)],
        Seen::RayHit,
        "ray hits of a moved light",
    );
}

// Every receiver on a lit surface must see the whole light: the receiver
// offset, not a caster-side bias, keeps a surface from shadowing itself
// (acne), at grazing angles too, and each kernel tap stays inside its face,
// so a receiver whose kernel reaches past a face's edge reads no other
// face's or light's texels. Plausible defects: no or too little offset, an
// offset along the wrong axis or scaled by the wrong texel size, or an
// unclamped kernel at a cube face's edge. The oracle: nothing lies between
// the light and the surface it lights, so every receiver on it sees all of
// it.
#[test]
fn lit_surfaces_do_not_shadow_themselves() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    // A floor a metre below the lights, and a caster near the point light
    // at the edge of its -X face that meets its +X face in the atlas.
    let (mut scene, _) = scene(
        &harness,
        vec![
            plane(Vec3::NEG_Y, Vec3::X * 8., Vec3::Z * 8.),
            plane(Vec3::new(-1., -0.3, -1.), Vec3::Z * 0.2, Vec3::Y * 0.3),
        ],
    );
    let lights = [
        point(Vec3::ZERO, 9.),
        Light {
            shape: LightShape::Spot {
                direction: Vec3::new(1., -1., 0.).normalize(),
                inner_angle: 0.,
                outer_angle: 0.7,
                radius: LightShape::DEFAULT_RADIUS,
            },
            position: Vec3::new(0., 0., 0.5),
            ..point(Vec3::ZERO, 9.)
        },
    ]
    .map(|light| scene.add_light(&device, &queue, light).unwrap());
    let input = input();
    harness.frame(&mut scene, &input);
    // Receivers on the floor from straight below to 74° from its normal,
    // and either side of the edges between the point light's cube faces at
    // 45°. Closer to grazing, a normal offset leaves some acne in every
    // engine, where the cosine already dims the light.
    let floor = [0., 0.4, 0.98, 1., 1.02, 2., 3.5];
    let mut point_receivers: Vec<_> = floor
        .iter()
        .flat_map(|&x| [Vec3::new(x, -1., 0.), Vec3::new(x, -1., x * 0.7)])
        .map(|p| (p, Vec3::Y))
        .collect();
    // Above the floor on the +X face, under two texels from its edge in the
    // atlas, beside the -X face's slot where the near caster lies: a kernel
    // that crossed the edge would read the caster's depth.
    point_receivers.push((Vec3::new(3., -0.5, -2.98), Vec3::ZERO));
    let spot_receivers: Vec<_> = [0.5, 0.8, 1., 1.3, 1.6]
        .into_iter()
        .map(|x| (Vec3::new(x, -1., 0.5), Vec3::Y))
        .collect();
    for (light, receivers, label) in [
        (lights[0], point_receivers, "point light"),
        (lights[1], spot_receivers, "spot light"),
    ] {
        let visibility = harness.visibility(light, &receivers, Seen::Camera);
        for ((receiver, _), visibility) in receivers.iter().zip(visibility) {
            assert!(
                visibility > 0.99,
                "{label}: the receiver at {receiver:?} is shadowed: {visibility}"
            );
        }
    }
}

// Plausible defects: a move of the render origin that leaves the atlas's
// slots and lights recorded in the old render frame, so every light looks
// moved and redraws every caster, or translates them the wrong way, or again
// in a frame after an abandoned one. The oracles are the draws the
// production encoder issued, none for a scene that moved only with its
// origin, and the light's visibility behind each blocker, in the new frame,
// through the frame's atlas and the static layers ray hits sample.
#[test]
fn a_render_origin_move_keeps_every_shadow_in_place_without_drawing() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (mut scene, light, far, model) = cached_scene(&mut harness);
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    scene
        .set_instance(&queue, far, at(model, Vec3::new(0., 0., 2.)))
        .unwrap();
    harness.frame(&mut scene, &input());
    let still = harness.frame(&mut scene, &input());
    assert_eq!(still.draws, 0, "before the move: {still:?}");
    let by = Vec3::new(1000.5, -3.25, 2048.);
    scene.move_origin(&device, &queue, by).unwrap();
    // The game expresses its camera, and its moving instance's pose, in the
    // new frame.
    let mut moved = input();
    moved.camera.view = Mat4::from_translation(by);
    moved.camera.eye = -by;
    scene
        .set_instance(&queue, far, at(model, Vec3::new(0., 0., 2.) - by))
        .unwrap();
    drop(harness.encode(&mut scene, &moved));
    let after = harness.frame(&mut scene, &moved);
    assert_eq!(after.draws, 0, "after the move: {after:?}");
    assert_eq!(after.shadowed, 1, "after the move: {after:?}");
    harness.expect(
        light,
        &[(BEHIND_STATIC - by, 0.), (BEHIND_MOVING - by, 0.)],
        "after the move",
    );
    harness.expect_seen(
        light,
        &[(BEHIND_STATIC - by, 0.), (Vec3::new(-4., 0., 0.) - by, 1.)],
        Seen::RayHit,
        "static layers after the move",
    );
}

// Plausible defects: a light's shadow record written only when the frame
// that changed it finishes, or kept as the last finished frame left it, so a
// record a dropped frame wrote (its writes land with the next submission)
// stays in the buffer when the next frame's record matches the finished
// one; a record not rewritten when its light loses or regains its shadow
// or its static layers; or a buffer grown for more lights whose copy is the
// old buffer's, so the grown buffer's zeros leave placed lights unshadowed. The oracles are the light's visibility behind the
// static blocker through the frame's atlas and through the static layers
// ray hits sample, which need the record's placement and its `layers`.
#[test]
fn shadow_records_follow_changes_and_dropped_frames() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (mut scene, light, _, _) = cached_scene(&mut harness);
    let queue = harness.queue.clone();
    let input = input();
    let lit = |casts_shadow, position| Light {
        casts_shadow,
        ..point(position, 9.)
    };
    let expect = |harness: &Harness, shadowed: bool, label: &str| {
        let behind = if shadowed { 0. } else { 1. };
        harness.expect(light, &[(BEHIND_STATIC, behind)], label);
        harness.expect_seen(light, &[(BEHIND_STATIC, behind)], Seen::RayHit, label);
    };
    harness.frame(&mut scene, &input);
    expect(&harness, true, "shadowed");
    // Its shadow turned off, and back on.
    scene
        .set_light(&queue, light, lit(false, Vec3::ZERO))
        .unwrap();
    harness.frame(&mut scene, &input);
    expect(&harness, false, "shadow off");
    scene
        .set_light(&queue, light, lit(true, Vec3::ZERO))
        .unwrap();
    harness.frame(&mut scene, &input);
    expect(&harness, true, "shadow back on");
    // A dropped frame with the shadow off, then a frame with it on, whose
    // record is the last finished frame's.
    scene
        .set_light(&queue, light, lit(false, Vec3::ZERO))
        .unwrap();
    drop(harness.encode(&mut scene, &input));
    scene
        .set_light(&queue, light, lit(true, Vec3::ZERO))
        .unwrap();
    harness.frame(&mut scene, &input);
    expect(&harness, true, "after a dropped frame without the shadow");
    // A dropped frame with the light moved, which leaves its static layers
    // stale, then a frame with it back, whose layers are redrawn.
    scene
        .set_light(&queue, light, lit(true, Vec3::Y * 0.5))
        .unwrap();
    drop(harness.encode(&mut scene, &input));
    scene
        .set_light(&queue, light, lit(true, Vec3::ZERO))
        .unwrap();
    harness.frame(&mut scene, &input);
    expect(&harness, true, "after a dropped frame with the light moved");
    // The same, the moved frame submitted but never finished.
    scene
        .set_light(&queue, light, lit(true, Vec3::Y * 0.5))
        .unwrap();
    let encoder = harness.encode(&mut scene, &input);
    harness.queue.submit([encoder.finish()]);
    scene
        .set_light(&queue, light, lit(true, Vec3::ZERO))
        .unwrap();
    harness.frame(&mut scene, &input);
    expect(
        &harness,
        true,
        "after an unfinished frame with the light moved",
    );
    // Lights added until the scene holds more than the records written so
    // far: the records move to a larger buffer, which must hold the shadowed
    // light's record too. The added lights cast no shadow, far away.
    let device = harness.device.clone();
    let capacity = scene.lights.capacity();
    while scene.lights.capacity() <= capacity {
        scene
            .add_light(&device, &queue, lit(false, Vec3::new(0., 100., 0.)))
            .unwrap();
    }
    harness.frame(&mut scene, &input);
    expect(
        &harness,
        true,
        "after the scene's lights outgrew the records",
    );
}

// Plausible defects: the light behind a surface that passes diffuse light
// through takes the shadow its own side takes (here the surface's own: that
// side faces away from the light), none at all, or one looked up offset
// toward the receiver's own side; or the sample does not reach the receiver
// because its own side sees none of the light. The oracle is geometric: a
// point light shines on the back of a double-sided leaf, a square blocker
// between them covering its middle. Behind the blocker the other side sees
// none of the light; beside it, all of it, though the leaf's own side, which
// faces away, sees none. Both views of the shadow see it.
#[test]
fn a_surface_passing_light_through_takes_its_other_side_s_shadow() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let leaf = plane(Vec3::new(0., 0., -1.), Vec3::X * 1.5, Vec3::Y * 1.5);
    let (mut scene, blocker) = scene(&harness, vec![leaf]);
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    scene
        .add_instance(
            &device,
            &queue,
            at(blocker.model, Vec3::ZERO),
            Mobility::Static,
        )
        .unwrap();
    let light = scene
        .add_light(&device, &queue, point(Vec3::new(0., 0., 1.), 4.))
        .unwrap();
    harness.frame(&mut scene, &input());
    // The blocker's shadow covers |x| and |y| up to 0.5 m on the leaf.
    let away = Vec3::NEG_Z;
    let receivers = [
        (Vec3::new(0., 0., -1.), away),
        (Vec3::new(0.8, 0., -1.), away),
    ];
    for seen in [Seen::Camera, Seen::RayHit] {
        let other = harness.side_visibility(light, &receivers, seen, Side::Other);
        assert!(
            other[0] < 0.01 && other[1] > 0.99,
            "the leaf's other side behind and beside the blocker: {other:?}"
        );
    }
}

// Plausible defects: a surface that passes diffuse light through takes a
// light on its own side otherwise than one that passes none: none of a
// light its own side faces, all of one behind it, or its shadow looked up
// elsewhere. The oracle is the same receiver passing no light through,
// whose own side light_reach and its shadow alone decide, and geometry: a
// point light shines on a leaf, a square blocker between them covering its
// middle, so the side facing the light sees none of it behind the blocker
// and all of it beside, and the side facing away sees none; a rectangle
// beside the blocker, facing the leaf, reaches a receiver in its
// half-space whose normal faces part of the rectangle and does not reach
// one whose horizon hides the whole rectangle, and nothing stands between
// them. Both views of the shadow see it.
#[test]
fn a_surface_passing_light_through_takes_its_own_side_s_light_as_one_that_does_not() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let leaf = plane(Vec3::new(0., 0., -1.), Vec3::X * 1.5, Vec3::Y * 1.5);
    let (mut scene, blocker) = scene(&harness, vec![leaf]);
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    scene
        .add_instance(
            &device,
            &queue,
            at(blocker.model, Vec3::ZERO),
            Mobility::Static,
        )
        .unwrap();
    let light = scene
        .add_light(&device, &queue, point(Vec3::new(0., 0., 1.), 4.))
        .unwrap();
    let rect = scene
        .add_light(
            &device,
            &queue,
            Light {
                shape: LightShape::Rect {
                    direction: Vec3::NEG_Z,
                    width_axis: Vec3::X,
                    width: 0.2,
                    height: 0.2,
                },
                ..point(Vec3::new(0.8, 0., 0.), 4.)
            },
        )
        .unwrap();
    harness.frame(&mut scene, &input());
    let point_receivers = [Vec3::Z, Vec3::NEG_Z].map(|normal| {
        vec![
            (Vec3::new(0., 0., -1.), normal),
            (Vec3::new(0.8, 0., -1.), normal),
        ]
    });
    let cases = [
        (light, &point_receivers[0], vec![0., 1.]),
        (light, &point_receivers[1], vec![0., 0.]),
        (rect, &vec![(Vec3::new(0.8, 0., -0.5), Vec3::Z)], vec![1.]),
        (
            rect,
            &vec![(Vec3::new(0.8, 0., -0.5), Vec3::NEG_Z)],
            vec![0.],
        ),
    ];
    for seen in [Seen::Camera, Seen::RayHit] {
        for (light, receivers, expected) in &cases {
            let light = *light;
            let opaque = harness.side_visibility(light, receivers, seen, Side::Own);
            let passing = harness.side_visibility(light, receivers, seen, Side::OwnPassing);
            assert!(
                opaque
                    .iter()
                    .zip(expected)
                    .all(|(seen, expected)| (seen - expected).abs() < 0.01),
                "facing {:?}, behind and beside the blocker: {opaque:?}",
                receivers[0].1
            );
            assert_eq!(
                passing, opaque,
                "facing {:?}, behind and beside the blocker: passing light through, against passing none",
                receivers[0].1
            );
        }
    }
}

/// A blocker drawn through the test shader (`test_support::TEST_SHADER`)
/// with `params`, masked where `masked`, at the origin as a static or
/// moving instance, and a point light 1 m in front of it.
fn shaded_blocker(
    harness: &Harness,
    params: test_support::TestShaderParams,
    masked: bool,
    mobility: Mobility,
) -> (Scene, LightId) {
    let (device, queue) = (&harness.device, &harness.queue);
    let mut scene = Scene::new(device, queue);
    let shader = test_support::add_test_shader(&mut scene);
    let mut blocker = blocker();
    if masked {
        blocker.materials[0].alpha = crate::AlphaMode::Mask { cutoff: 0.5 };
    }
    let ids = scene.add_asset(device, queue, blocker).unwrap();
    test_support::set_shader(&mut scene, queue, ids.materials[0], (shader, 1.));
    test_support::set_test_params(&mut scene, queue, ids.materials[0], params);
    scene
        .add_instance(device, queue, at(ids.model, Vec3::ZERO), mobility)
        .unwrap();
    let light = scene
        .add_light(device, queue, point(Vec3::new(0., 0., 1.), 4.))
        .unwrap();
    (scene, light)
}

// Plausible defects: a material's shader not applied to a local light's
// casters, its static layer's (indexed from the slabs) or a moving
// instance's, so its shadow stays at its rest geometry. The oracle is
// geometric: a point light 1 m in front of a blocker the shader moves
// 0.75 m toward it; a receiver 0.5 m in front of the blocker's rest lies
// behind the moved blocker from the light, so it is dark, where the
// blocker at rest would leave it lit.
#[test]
fn a_shaders_casters_cast_where_its_vertex_function_moves_them() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let receiver = [(Vec3::new(0., 0., 0.5), 0.)];
    for mobility in [Mobility::Static, Mobility::Moving] {
        for (lift, expected) in [(0., 1.), (0.75, 0.)] {
            let params = test_support::TestShaderParams {
                direction: [0., 0., 1.],
                lift,
                ..Default::default()
            };
            let (mut scene, light) = shaded_blocker(&harness, params, false, mobility);
            harness.frame(&mut scene, &input());
            let label = format!("a {mobility:?} blocker lifted {lift}");
            harness.expect(light, &[(receiver[0].0, expected)], &label);
        }
    }
}

// Plausible defect: a shader's masked casters cutting out what the
// material's record and maps cut out rather than what its surface function
// does. The oracle is geometric, as for masked casters: the shader cuts the
// blocker out where its world x is negative, so the segment from the light
// to the left receiver crosses a cut-out texel and the right one's a kept
// one.
#[test]
fn a_shaders_masked_casters_take_its_coverage() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let params = test_support::TestShaderParams {
        cutting: 1.,
        ..Default::default()
    };
    let (mut scene, light) = shaded_blocker(&harness, params, true, Mobility::Static);
    harness.frame(&mut scene, &input());
    let expected = [
        (Vec3::new(-0.15, 0., -1.), 1.),
        (Vec3::new(0.15, 0., -1.), 0.),
    ];
    harness.expect(light, &expected, "the camera's view");
}

// A material shader may derive coverage from any evaluated surface field.
// Observe visibility behind a blocker whose MR/normal maps make it wholly
// cut out or wholly kept; the old base-only caster inputs invert these
// outcomes. Both binding tiers exercise their real caster pipelines. Each
// tier's cases share one scene, light and pair of shaders (validating a
// shader composes and validates every program of the tier, most of this
// test's time when done per case); each case's blocker is removed after it,
// and the light seen unblocked before the next is placed, so no case's
// shadow is a blocker left by the one before.
#[test]
fn masked_shader_coverage_reads_material_maps_and_mapped_normals() {
    let Some(adapter) = test_support::adapter() else {
        return;
    };
    for sampled in [16, 48] {
        if adapter.limits().max_sampled_textures_per_shader_stage < sampled {
            continue;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: crate::graphics_device::features(&adapter),
            required_limits: wgpu::Limits {
                max_sampled_textures_per_shader_stage: sampled,
                ..crate::graphics_device::limits(&adapter)
            },
            ..Default::default()
        }))
        .unwrap();
        let mut harness = Harness::on(device, queue);
        let (device, queue) = (&harness.device, &harness.queue);
        let mut scene = Scene::new(device, queue);
        let shader = |scene: &mut Scene, expression: &str| {
            scene.add_shader(crate::ShaderSource {
                label: "map-dependent coverage".into(),
                wgsl: format!(r#"
struct ShaderParams {{ value:vec4<f32>, }}
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {{ return v; }}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {{
 var out=s;
 out.base_color.a=select(0.,1.,{expression});
 return out;
}}
"#),
            }).unwrap()
        };
        let roughness = shader(&mut scene, "s.roughness>=.5");
        let mapped_normal = shader(&mut scene, "s.normal.x>.25");
        let light = scene
            .add_light(device, queue, point(Vec3::new(0., 0., 1.), 4.))
            .unwrap();
        for (normal, texel, visibility, animated) in [
            (false, [255, 0, 255, 255], 1., false),
            (false, [255; 4], 0., false),
            (true, [204, 128, 230, 255], 0., false),
            (true, [128, 128, 255, 255], 1., false),
            (true, [204, 128, 230, 255], 0., true),
        ] {
            harness.frame(&mut scene, &input());
            harness.expect(
                light,
                &[(Vec3::new(0., 0., -1.), 1.)],
                "no blocker before the case's",
            );
            let (device, queue) = (&harness.device, &harness.queue);
            let shader = if normal { mapped_normal } else { roughness };
            let mut asset = blocker();
            asset.images = vec![asset::Image::Rgba8(image::RgbaImage::from_pixel(
                1,
                1,
                image::Rgba(texel),
            ))];
            if animated {
                asset.images[0] = asset::Image::Rgba8(image::RgbaImage::from_fn(2, 1, |x, _| {
                    image::Rgba([if x == 0 { 204 } else { 51 }, 128, 230, 255])
                }));
                asset.materials[0].normal_layers = Some([
                    crate::NormalLayer {
                        velocity: [1., 0.],
                        ..Default::default()
                    },
                    crate::NormalLayer {
                        strength: 0.,
                        ..Default::default()
                    },
                ]);
                for vertex in &mut asset.meshes[0].vertices {
                    vertex.uv = [0.25, 0.5];
                }
            }
            asset.materials[0].alpha = crate::AlphaMode::Mask { cutoff: 0.5 };
            asset.materials[0].roughness = 1.;
            if normal {
                asset.materials[0].normal_texture = Some(crate::asset::MaterialTexture::new(0));
                for vertex in &mut asset.meshes[0].vertices {
                    vertex.tangent = [1., 0., 0., 1.];
                }
                // Select the authored tangent frame, so +X has a known
                // world direction under the shadow camera's projection.
                asset.materials[0].anisotropy_strength = 0.1;
            } else {
                asset.materials[0].mr_texture = Some(crate::asset::MaterialTexture::new(0));
            }
            let ids = scene.add_asset(device, queue, asset).unwrap();
            test_support::set_shader(&mut scene, queue, ids.materials[0], (shader, 0.));
            let instance = scene
                .add_instance(device, queue, at(ids.model, Vec3::ZERO), Mobility::Static)
                .unwrap();
            harness.frame(&mut scene, &input());
            harness.expect(
                light,
                &[(Vec3::new(0., 0., -1.), visibility)],
                &format!("sampled {sampled}, normal {normal}, map {texel:?}"),
            );
            if animated {
                harness.frame(&mut scene, &at_time(0.5));
                harness.expect(
                    light,
                    &[(Vec3::new(0., 0., -1.), 1.)],
                    "normal layers changed coverage without a shader time read",
                );
                harness.frame(&mut scene, &at_time(0.));
                harness.expect(
                    light,
                    &[(Vec3::new(0., 0., -1.), 0.)],
                    "normal layers returned to their first texel",
                );
            }
            // Reuse the finished frame's atlas; scalar edits must not keep
            // a cached coverage result computed from the old full inputs.
            if visibility == 0. {
                let mut values = scene.material(ids.materials[0]).unwrap();
                if normal {
                    values.normal_scale = 0.;
                } else {
                    values.roughness = 0.;
                }
                scene
                    .set_material(&harness.queue, ids.materials[0], values)
                    .unwrap();
                harness.frame(&mut scene, &input());
                harness.expect(
                    light,
                    &[(Vec3::new(0., 0., -1.), 1.)],
                    "cached coverage after scalar edit",
                );
                #[cfg(feature = "diagnostics")]
                if normal {
                    values.normal_scale = 1.;
                    scene
                        .set_material(&harness.queue, ids.materials[0], values)
                        .unwrap();
                    harness.frame(&mut scene, &input());
                    harness.expect(
                        light,
                        &[(Vec3::new(0., 0., -1.), 0.)],
                        "mapped coverage restored",
                    );
                    harness.settings.diagnostics.disable.normal_maps = true;
                    harness.frame(&mut scene, &input());
                    harness.expect(
                        light,
                        &[(Vec3::new(0., 0., -1.), 1.)],
                        "cached coverage after disabling normal maps",
                    );
                    harness.settings.diagnostics.disable.normal_maps = false;
                }
            }
            scene.remove_instance(instance).unwrap();
        }
    }
}

/// A scene whose `blocker()` material is drawn through the test shader
/// (`test_support::TEST_SHADER`), which lifts it along +Z by `lift` plus
/// its instance's data's x, moving it at most `bound`, and a point light
/// at z = 1 m that reaches 4 m: the scene, the light and the blocker's
/// model, of which it holds no instance.
fn reaching_scene(harness: &Harness, lift: f32, bound: f32) -> (Scene, LightId, crate::ModelId) {
    let (device, queue) = (&harness.device, &harness.queue);
    let mut scene = Scene::new(device, queue);
    let shader = test_support::add_test_shader(&mut scene);
    let ids = scene.add_asset(device, queue, blocker()).unwrap();
    test_support::set_shader(&mut scene, queue, ids.materials[0], (shader, bound));
    let params = test_support::TestShaderParams {
        direction: [0., 0., 1.],
        lift,
        ..Default::default()
    };
    test_support::set_test_params(&mut scene, queue, ids.materials[0], params);
    let light = scene
        .add_light(device, queue, point(Vec3::new(0., 0., 1.), 4.))
        .unwrap();
    (scene, light, ids.model)
}

/// Where a reaching scene's blocker rests: 6 m behind its light, beyond its
/// 4 m reach. Lifted 5.5 m, it lies 0.5 m in front of the light, between
/// the light and `REACHED`.
const RESTING: Vec3 = Vec3::new(0., 0., -5.);
const REACHED: Vec3 = Vec3::ZERO;

// Plausible defects: a local light's CPU culling of a shader material's
// casters by their rest bounds (a static instance's caster groups and
// clusters for the light's faces, a moving instance's reach and its
// casters), so a blocker the shader moves into the light's range casts
// nothing. The oracle is geometric: the blocker rests beyond the light's
// reach and the shader lifts it between the light and a receiver. With a
// displacement bound that covers the lift the receiver is dark; with 0,
// which the game promises and the shader breaks, culling by the rest
// bounds drops the blocker and the receiver stays lit.
#[test]
fn a_local_lights_casters_are_culled_by_bounds_grown_by_the_displacement() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    for mobility in [Mobility::Static, Mobility::Moving] {
        for (bound, expected) in [(0., 1.), (6., 0.)] {
            let (mut scene, light, model) = reaching_scene(&harness, 5.5, bound);
            let (device, queue) = (&harness.device, &harness.queue);
            scene
                .add_instance(device, queue, at(model, RESTING), mobility)
                .unwrap();
            harness.frame(&mut scene, &input());
            let label = format!("a {mobility:?} blocker moved at most {bound} m");
            harness.expect(light, &[(REACHED, expected)], &label);
        }
    }
}

// Plausible defects: a static edit of a shader material's instance (added,
// its shader data changed, removed) recorded at its rest bounds, so the
// light's cached static layer, which the edit's displaced geometry reaches
// and its rest bounds do not, keeps the shadow it had. The oracle is
// geometric: the blocker rests beyond the light's reach and the shader
// lifts it between the light and a receiver by its parameters plus its
// instance's data; the receiver is dark exactly while the lifted blocker
// is there.
#[test]
fn static_edits_of_a_shaded_instance_restale_the_faces_its_displacement_reaches() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (mut scene, light, model) = reaching_scene(&harness, 5.5, 6.);
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let input = input();
    harness.frame(&mut scene, &input);
    harness.expect(light, &[(REACHED, 1.)], "no blocker");
    let blocker = scene
        .add_instance(&device, &queue, at(model, RESTING), Mobility::Static)
        .unwrap();
    harness.frame(&mut scene, &input);
    harness.expect(light, &[(REACHED, 0.)], "a lifted blocker added");
    scene
        .set_instance_shader_data(&queue, blocker, [-5.5, 0., 0., 0.])
        .unwrap();
    harness.frame(&mut scene, &input);
    harness.expect(light, &[(REACHED, 1.)], "its data returning it to rest");
    scene
        .set_instance_shader_data(&queue, blocker, [0.; 4])
        .unwrap();
    harness.frame(&mut scene, &input);
    harness.expect(light, &[(REACHED, 0.)], "its data lifting it again");
    scene.remove_instance(blocker).unwrap();
    harness.frame(&mut scene, &input);
    harness.expect(light, &[(REACHED, 1.)], "the lifted blocker removed");
}

/// The identity camera's frame at `seconds`.
fn at_time(seconds: f64) -> FrameInput {
    FrameInput {
        elapsed_seconds: seconds,
        ..input()
    }
}

// Plausible defects: a light's cached static layer or frame face kept when
// what a shader-driven caster casts changed without a static edit or a
// move: its material's shader parameters set, the frame's time advanced
// for a shader that reads it, or a moving instance's shader data set. The
// oracle is geometric, as above: the blocker rests beyond the light's reach
// and the shader lifts it between the light and a receiver by its
// parameters' lift, plus their amplitude times sin(frequency × time), plus
// its instance's data's x; the receiver is dark exactly while the lifted
// blocker is there. Repeating a frame with nothing changed still draws
// nothing, and a scene without such shaders draws nothing as time passes.
#[test]
fn shader_driven_casters_redraw_when_their_shaders_inputs_change() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    for mobility in [Mobility::Static, Mobility::Moving] {
        let (mut scene, light, model) = reaching_scene(&harness, 0., 6.);
        let material = scene.drawn_model(model).meshes[0].material;
        let blocker = scene
            .add_instance(&device, &queue, at(model, RESTING), mobility)
            .unwrap();
        let mut frame = |scene: &mut Scene, seconds, expected, label: &str| {
            let stats = harness.frame(scene, &at_time(seconds));
            let label = format!("{mobility:?}: {label}");
            harness.expect(light, &[(REACHED, expected)], &label);
            stats.draws
        };
        let params = |lift, amplitude| test_support::TestShaderParams {
            direction: [0., 0., 1.],
            lift,
            amplitude,
            frequency: std::f32::consts::FRAC_PI_2,
            ..Default::default()
        };
        frame(&mut scene, 0., 1., "at rest");
        let still = frame(&mut scene, 0., 1., "at rest again");
        assert_eq!(still, 0, "{mobility:?}: nothing changed");
        test_support::set_test_params(&mut scene, &queue, material, params(5.5, 0.));
        assert!(frame(&mut scene, 0., 0., "lifted by its parameters") > 0);
        test_support::set_test_params(&mut scene, &queue, material, params(0., 5.5));
        frame(&mut scene, 0., 1., "lifted by sin(0)");
        let still = frame(&mut scene, 0., 1., "time standing still");
        assert_eq!(still, 0, "{mobility:?}: time standing still");
        assert!(frame(&mut scene, 1., 0., "lifted by sin(π/2)") > 0);
        frame(&mut scene, 2., 1., "lifted by sin(π)");
        test_support::set_test_params(&mut scene, &queue, material, params(0., 0.));
        frame(&mut scene, 3., 1., "at rest");
        scene
            .set_instance_shader_data(&queue, blocker, [5.5, 0., 0., 0.])
            .unwrap();
        assert!(frame(&mut scene, 3., 0., "lifted by its data") > 0);
        scene
            .set_instance_shader_data(&queue, blocker, [0.; 4])
            .unwrap();
        frame(&mut scene, 3., 1., "returned by its data");
    }
    let (mut scene, ..) = cached_scene(&mut harness);
    harness.frame(&mut scene, &at_time(0.));
    for seconds in [1., 2.] {
        let stats = harness.frame(&mut scene, &at_time(seconds));
        assert_eq!(stats.draws, 0, "no shader at {seconds} s: {stats:?}");
    }
}

/// A shader that lifts every vertex along its parameters' `direction` by
/// their `lift`, whatever the time.
const TIMELESS_SHADER: &str = r#"
struct ShaderParams {
 direction:vec3<f32>,
 lift:f32,
}
fn material_vertex(v:MaterialVertex,ctx:VertexContext,params:ShaderParams)->MaterialVertex {
 var out=v;
 out.position+=params.direction*params.lift;
 return out;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,params:ShaderParams)->MaterialSurface {
 return s;
}
"#;

/// A blocker 1 m in front of a point light, as a static or moving
/// instance, its material drawn through `shader` (the test shader when
/// None) moving at most `bound`, with `alpha`: the scene, the light and the
/// blocker's material.
fn shader_scene(
    harness: &Harness,
    shader: Option<&str>,
    bound: f32,
    alpha: crate::AlphaMode,
    mobility: Mobility,
) -> (Scene, LightId, crate::MaterialId) {
    let (device, queue) = (&harness.device, &harness.queue);
    let mut scene = Scene::new(device, queue);
    let shader = match shader {
        Some(wgsl) => scene
            .add_shader(crate::ShaderSource {
                wgsl: wgsl.into(),
                label: "fixture shader".into(),
            })
            .unwrap(),
        None => test_support::add_test_shader(&mut scene),
    };
    let mut blocker = blocker();
    blocker.materials[0].alpha = alpha;
    let ids = scene.add_asset(device, queue, blocker).unwrap();
    test_support::set_shader(&mut scene, queue, ids.materials[0], (shader, bound));
    scene
        .add_instance(device, queue, at(ids.model, Vec3::ZERO), mobility)
        .unwrap();
    let light = scene
        .add_light(device, queue, point(Vec3::new(0., 0., 1.), 4.))
        .unwrap();
    (scene, light, ids.materials[0])
}

// Plausible defects: a shader's masked casters' cached coverage kept when
// its parameters change what its surface function cuts out, where it moves
// no vertex (a displacement bound of 0). The oracle is geometric, as for
// masked casters: with cutting on, the shader cuts the blocker out where
// its world x is negative, so the receiver behind that half is lit, and
// with it off the whole blocker shadows it.
#[test]
fn a_masked_casters_coverage_follows_its_shaders_parameters() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let queue = harness.queue.clone();
    let behind = Vec3::new(-0.15, 0., -1.);
    for mobility in [Mobility::Static, Mobility::Moving] {
        let mask = crate::AlphaMode::Mask { cutoff: 0.5 };
        let (mut scene, light, material) = shader_scene(&harness, None, 0., mask, mobility);
        for (cutting, expected) in [(0., 0.), (1., 1.), (0., 0.)] {
            let params = test_support::TestShaderParams {
                cutting,
                ..Default::default()
            };
            test_support::set_test_params(&mut scene, &queue, material, params);
            harness.frame(&mut scene, &at_time(0.));
            let label = format!("{mobility:?} cutting {cutting}");
            harness.expect(light, &[(behind, expected)], &label);
        }
    }
}

// Plausible defects: casters whose shaders cannot change what they cast
// redrawn every frame the time advances: a blended material's (which casts
// no local shadow), an opaque one's whose shader moves nothing (a
// displacement bound of 0), or one whose shader moves its vertices without
// reading the time. The oracle is the draws the production encoder issued
// into the atlas: after the first frames, none as the time advances.
#[test]
fn casters_whose_shaders_ignore_the_time_keep_their_shadows_as_it_passes() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let blend = crate::AlphaMode::Blend {
        receives_screen_space_reflections: false,
        keeps_specular: true,
    };
    let opaque = crate::AlphaMode::Opaque;
    let cases = [
        ("blended, displaced", None, 1., blend),
        ("opaque, moving nothing", None, 0., opaque),
        ("displaced, timeless", Some(TIMELESS_SHADER), 1., opaque),
    ];
    for (label, shader, bound, alpha) in cases {
        for mobility in [Mobility::Static, Mobility::Moving] {
            let (mut scene, ..) = shader_scene(&harness, shader, bound, alpha, mobility);
            harness.frame(&mut scene, &at_time(0.));
            harness.frame(&mut scene, &at_time(0.));
            for seconds in [1., 2.] {
                let stats = harness.frame(&mut scene, &at_time(seconds));
                assert_eq!(
                    stats.draws, 0,
                    "{label} {mobility:?} at {seconds} s: {stats:?}"
                );
            }
        }
    }
}

// Plausible defects: a masked caster whose `material_surface` reads
// `sun_dir`/`sun_color` keeps stale local shadow coverage when the primary
// directional light changes while clock, geometry, and local light are fixed;
// or a non-sun-reading masked caster (or opaque displaced sun-reading caster)
// loses local shadow cache reuse when the primary light changes.
#[test]
fn primary_sun_updates_masked_shadow_coverage() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    const SUN_MASK_SHADER: &str = r#"
struct ShaderParams { unused:vec4<f32>, }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,params:ShaderParams)->MaterialVertex {
 return v;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,params:ShaderParams)->MaterialSurface {
 var out=s;
 out.base_color.a=select(0.,1.,ctx.sun_color.r>1.5);
 return out;
}
"#;
    let sun_input = |illuminance: f32| {
        let mut frame = at_time(0.);
        frame.directional_lights[0] = Some(crate::DirectionalLight {
            direction: Vec3::NEG_Y,
            color: [1., 1., 1.],
            illuminance,
            shadow: None,
            ..Default::default()
        });
        frame
    };
    let behind = Vec3::new(0., 0., -1.);
    let mask = crate::AlphaMode::Mask { cutoff: 0.5 };
    for mobility in [Mobility::Static, Mobility::Moving] {
        let (mut scene, light, _) =
            shader_scene(&harness, Some(SUN_MASK_SHADER), 0., mask, mobility);
        // Warm at illuminance 2.0 (opaque coverage -> shadowed).
        harness.frame(&mut scene, &sun_input(2.0));
        harness.expect(light, &[(behind, 0.)], &format!("{mobility:?} shadowed"));
        // Unchanged primary sun -> full cache reuse.
        let reused = harness.frame(&mut scene, &sun_input(2.0));
        assert_eq!(reused.draws, 0, "{mobility:?} unchanged sun: {reused:?}");
        // Cross threshold to illuminance 1.0 (cut out -> lit).
        let crossed = harness.frame(&mut scene, &sun_input(1.0));
        assert!(crossed.draws > 0, "{mobility:?} changed sun must redraw");
        harness.expect(light, &[(behind, 1.)], &format!("{mobility:?} lit"));
        // Cross back to illuminance 2.0 (opaque -> shadowed again).
        let back = harness.frame(&mut scene, &sun_input(2.0));
        assert!(back.draws > 0, "{mobility:?} reverted sun must redraw");
        harness.expect(
            light,
            &[(behind, 0.)],
            &format!("{mobility:?} shadowed again"),
        );
    }
    // Non-reading masked caster and opaque displaced sun-reading caster both keep cache reuse.
    for (label, shader, bound, alpha) in [
        ("non-reading masked", TIMELESS_SHADER, 0., mask),
        (
            "opaque displaced reading sun",
            SUN_MASK_SHADER,
            1.,
            crate::AlphaMode::Opaque,
        ),
    ] {
        for mobility in [Mobility::Static, Mobility::Moving] {
            let (mut scene, ..) = shader_scene(&harness, Some(shader), bound, alpha, mobility);
            harness.frame(&mut scene, &sun_input(2.0));
            harness.frame(&mut scene, &sun_input(2.0));
            let stats = harness.frame(&mut scene, &sun_input(1.0));
            assert_eq!(
                stats.draws, 0,
                "{label} {mobility:?} must reuse local shadow across primary sun changes: {stats:?}"
            );
        }
    }
    // Hidden sun-reading masked mesh on a mixed-material model must not
    // invalidate static layers or moving caster keys when its visibility group
    // is masked off.
    for mobility in [Mobility::Static, Mobility::Moving] {
        let (device, queue) = (&harness.device, &harness.queue);
        let mut scene = Scene::new(device, queue);
        let shader = scene
            .add_shader(crate::ShaderSource {
                wgsl: SUN_MASK_SHADER.into(),
                label: "hidden sun mask".into(),
            })
            .unwrap();
        let mut mixed = blocker();
        let mut hidden_mesh = mixed.meshes[0].clone();
        hidden_mesh.material = 1;
        mixed.meshes.push(hidden_mesh);
        let mut hidden_mat = mixed.materials[0].clone();
        hidden_mat.alpha = mask;
        hidden_mat.visibility_group = 1 << 1;
        mixed.materials.push(hidden_mat);
        let ids = scene.add_asset(device, queue, mixed).unwrap();
        test_support::set_shader(&mut scene, queue, ids.materials[1], (shader, 0.));
        scene
            .add_instance(device, queue, at(ids.model, Vec3::ZERO), mobility)
            .unwrap();
        scene
            .add_light(device, queue, point(Vec3::new(0., 0., 1.), 4.))
            .unwrap();
        let mut f1 = sun_input(2.0);
        f1.visibility_mask = 1;
        let mut f2 = sun_input(1.0);
        f2.visibility_mask = 1;
        harness.frame(&mut scene, &f1);
        harness.frame(&mut scene, &f1);
        let stats = harness.frame(&mut scene, &f2);
        assert_eq!(
            stats.draws, 0,
            "hidden sun-reading mesh ({mobility:?}) must not invalidate local shadow cache: {stats:?}"
        );
    }
}

// A closed animated cone must take no slot and draw no NaN shadow view;
// opening and closing it exercises placement and removal of an existing record.
#[test]
fn a_closed_spot_cone_has_no_shadow_slot() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let mut scene = Scene::new(&device, &queue);
    let spot = |outer_angle| Light {
        shape: LightShape::Spot {
            direction: Vec3::NEG_Z,
            inner_angle: 0.,
            outer_angle,
            radius: LightShape::DEFAULT_RADIUS,
        },
        ..point(Vec3::Z * 0.5, 9.)
    };
    let light = scene.add_light(&device, &queue, spot(0.)).unwrap();
    assert_eq!(
        harness.frame(&mut scene, &input()),
        LocalShadowStats::default()
    );
    scene.set_light(&queue, light, spot(0.4)).unwrap();
    assert_eq!(harness.frame(&mut scene, &input()).shadowed, 1);
    scene.set_light(&queue, light, spot(0.)).unwrap();
    assert_eq!(
        harness.frame(&mut scene, &input()),
        LocalShadowStats::default()
    );
}

// An emitting lamp's dielectric shell must not occlude its source, while the
// unrelated opaque wall must still block it. Observe both the camera atlas and
// static ray-hit layers, then change the shell back to opaque to exercise cache
// invalidation. Expectations follow the light/receiver segments, not image taste.
#[test]
fn transmissive_lamp_shell_preserves_unrelated_wall_shadows() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let mut scene = Scene::new(&device, &queue);
    let wall = scene.add_asset(&device, &queue, blocker()).unwrap();
    scene
        .add_instance(
            &device,
            &queue,
            at(wall.model, Vec3::ZERO),
            Mobility::Static,
        )
        .unwrap();
    // Both receiver segments cross this small shell near the source, but only
    // the centre segment crosses the wider, more distant wall at z=0.
    let shell = scene
        .add_asset(
            &device,
            &queue,
            asset(vec![plane(
                Vec3::new(0., 0., 0.8),
                Vec3::X * 0.2,
                Vec3::Y * 0.2,
            )]),
        )
        .unwrap();
    scene
        .add_instance(
            &device,
            &queue,
            at(shell.model, Vec3::ZERO),
            Mobility::Static,
        )
        .unwrap();
    let light = scene
        .add_light(&device, &queue, point(Vec3::new(0., 0., 1.), 4.))
        .unwrap();
    let material = shell.materials[0];
    for transmission in [0., 1., 0., 1.] {
        let mut values = scene.material(material).unwrap();
        values.metallic = 0.;
        values.transmission = transmission;
        scene.set_material(&queue, material, values).unwrap();
        harness.frame(&mut scene, &input());
        let expected = [
            (Vec3::new(0., 0., -1.), 0.),
            (Vec3::new(0.8, 0., -1.), transmission),
        ];
        for seen in [Seen::Camera, Seen::RayHit] {
            harness.expect_seen(
                light,
                &expected,
                seen,
                "shell passes light; wall still blocks",
            );
        }
    }
}

/// A perspective camera at the origin looking along -Z, which every light
/// here reaches, so TAA runs and the camera takes the temporal filter; each
/// frame a cut, so every frame turns the spiral alike.
fn soft_input() -> FrameInput {
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: crate::perspective(1., 1., 0.1),
        eye: Vec3::ZERO,
    });
    input.camera_cut = true;
    input
}

/// A harness whose frames run TAA, with soft shadows on where `soft`.
fn soft_harness(soft: bool) -> Option<Harness> {
    let mut harness = Harness::new()?;
    harness.settings.antialiasing = Antialiasing::Taa;
    harness.settings.soft_shadows = if soft {
        crate::settings::SoftShadows::On
    } else {
        crate::settings::SoftShadows::Off
    };
    Some(harness)
}

/// A floor at y = 0 and a half-plane `height` metres above it over x < 0,
/// whose edge lies along z through x = 0, both turned by `turn` about the
/// point `pivot`.
fn edge_world(height: f32, turn: glam::Quat, pivot: Vec3) -> Vec<asset::CpuMesh> {
    [
        plane(Vec3::ZERO, Vec3::X * 6., Vec3::Z * 6.),
        plane(Vec3::new(-6., height, 0.), Vec3::X * 6., Vec3::Z * 6.),
    ]
    .into_iter()
    .map(|mut mesh| {
        for vertex in &mut mesh.vertices {
            let position = Vec3::from_array(vertex.position);
            vertex.position = (pivot + turn * (position - pivot)).to_array();
            vertex.normal = (turn * Vec3::from_array(vertex.normal)).to_array();
        }
        mesh
    })
    .collect()
}

/// A spot light of `radius` metres 4 m above the floor at the origin,
/// shining straight down.
fn spot_above(radius: f32) -> Light {
    Light {
        shape: LightShape::Spot {
            direction: Vec3::NEG_Y,
            inner_angle: 0.,
            outer_angle: 0.6,
            radius,
        },
        ..point(Vec3::new(0., 4., 0.), 9.)
    }
}

/// The mean visibility of a spot of `radius` at points `offsets` metres
/// across the shadow of an edge `height` metres above the floor, in a frame
/// with soft shadows on where `soft`.
fn spot_profile(soft: bool, radius: f32, height: f32, offsets: &[f32]) -> Option<Vec<f32>> {
    let mut harness = soft_harness(soft)?;
    let (mut scene, _) = scene(
        &harness,
        edge_world(height, glam::Quat::IDENTITY, Vec3::ZERO),
    );
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let light = scene
        .add_light(&device, &queue, spot_above(radius))
        .unwrap();
    harness.frame(&mut scene, &soft_input());
    let receivers: Vec<_> = offsets.iter().map(|&x| Vec3::new(x, 0., 0.)).collect();
    Some(harness.mean_visibility(light, &receivers))
}

// A spot's penumbra follows its radius. Plausible defects: the penumbra
// not scaled by the light's radius or by the blocker's distance from the
// light (the receiver's taken instead, or a face depth taken as metres),
// metres converted to atlas texels at the wrong distance; the soft filter
// not taken. The oracle is similar triangles: a spot of radius 0.2 m 4 m
// above the floor casts from an edge 3.5 m from it a penumbra of
// half-width 0.2 · 0.5 / 3.5 = 0.029 m, and from an edge 1 m from it one of
// 0.2 · 3 / 1 = 0.6 m. 0.1 m either side of the edge's projection from the
// light's centre, within the search's reach of the light's radius, the
// first leaves full light and full shadow, the second partial light on
// both sides (strictly inside 0.05 to 0.95).
#[test]
fn a_spots_penumbra_follows_its_radius() {
    for (height, lit, shadowed) in [
        (0.5, (0.99, 1.), (0., 0.01)),
        (3., (0.05, 0.95), (0.05, 0.95)),
    ] {
        let Some(observed) = spot_profile(true, 0.2, height, &[0.1, -0.1]) else {
            return;
        };
        let label = format!("an edge {height} m above the floor: {observed:?}");
        assert!(
            (lit.0..=lit.1).contains(&observed[0]),
            "{label}: 0.1 m on the lit side"
        );
        assert!(
            (shadowed.0..=shadowed.1).contains(&observed[1]),
            "{label}: 0.1 m on the shadowed side"
        );
    }
}

// A light of no size keeps the fixed filter. Plausible defects: the soft
// filter's floor not restoring the fixed filter for a zero penumbra, which
// a spot of radius 0 gives (its search, of no size, finds no blocker) and
// ray-traced shadows give hard. It guards the floor, not the
// `light_radius` gate, which only skips a search that cannot change the
// result. The oracle is that contract: with the setting on, visibility
// equals the setting off at the same pixels and frame count (each frame a
// cut), across an edge 1 m from the light.
#[test]
fn a_spot_of_no_size_keeps_the_fixed_filter() {
    let offsets = [-0.1, -0.005, 0., 0.005, 0.1];
    let (Some(on), Some(off)) = (
        spot_profile(true, 0., 3., &offsets),
        spot_profile(false, 0., 3., &offsets),
    ) else {
        return;
    };
    assert!(
        off[0] < 0.01 && off[4] > 0.99,
        "the receivers cross the edge's shadow: {off:?}"
    );
    for (offset, (on, off)) in offsets.iter().zip(on.iter().zip(&off)) {
        assert!(
            (on - off).abs() < 1e-5,
            "{offset} m across the edge: {on} with soft shadows, {off} without"
        );
    }
}

// A cube shadow does not depend on its faces. Plausible defects: a cube's
// soft taps looked up in the receiver's face alone (past its edge they
// clamp to it), at the receiver's depth in another face's measure, or with
// another face's corner or bounds; blockers' distances mixed across faces'
// axes. The oracle is equivalence by rotation: a point light of radius
// 0.2 m 2 m above the floor, an edge 1 m below it (a penumbra 0.2 m wide
// each side), observed across the edge's shadow where the receivers lie at
// the centre of the light's downward face, and with the whole arrangement
// turned 45° about the light so they straddle the edge between two faces:
// the profiles agree within 0.15 (one tap of eight, and rounding).
#[test]
fn a_cube_shadow_does_not_depend_on_its_faces() {
    let light_position = Vec3::new(0., 2., 0.);
    let offsets = [-0.3, -0.15, -0.05, 0., 0.05, 0.15, 0.3];
    let profile = |turn: glam::Quat| {
        let mut harness = soft_harness(true)?;
        let (mut scene, _) = scene(&harness, edge_world(1., turn, light_position));
        let (device, queue) = (harness.device.clone(), harness.queue.clone());
        let light = Light {
            shape: LightShape::Point { radius: 0.2 },
            ..point(light_position, 9.)
        };
        let light = scene.add_light(&device, &queue, light).unwrap();
        harness.frame(&mut scene, &soft_input());
        let receivers: Vec<_> = offsets
            .iter()
            .map(|&x| light_position + turn * (Vec3::new(x, 0., 0.) - light_position))
            .collect();
        Some(harness.mean_visibility(light, &receivers))
    };
    let (Some(centred), Some(straddling)) = (
        profile(glam::Quat::IDENTITY),
        profile(glam::Quat::from_rotation_z(45f32.to_radians())),
    ) else {
        return;
    };
    assert!(
        centred[0] < 0.05 && centred[6] > 0.95 && (0.05..0.95).contains(&centred[3]),
        "the receivers cross a wide penumbra: {centred:?}"
    );
    for (offset, (centred, straddling)) in offsets.iter().zip(centred.iter().zip(&straddling)) {
        assert!(
            (centred - straddling).abs() < 0.15,
            "{offset} m across the edge: {centred} at a face's centre, {straddling} across a face's edge"
        );
    }
}

// A surface tilted to a large point or spot light does not shadow itself
// (#841). Plausible defects: every tap of the blocker search or of the
// widened filter compared at the receiver's one depth, so the slope's
// uphill texels count as its blockers and its uphill taps fall beneath it;
// the plane's slope taken along the wrong axis of the face, with the wrong
// sign, as if the face were orthographic, or, for a cube, its taps left in
// the plane across the direction to the light. The oracle is geometric:
// nothing lies between the light and the slope, so every point of it sees
// the whole light. A plane tilted 45°, at a heading off the faces' axes,
// passes 4 m below lights of the radii #841 measured a spot at 0.997 to
// 0.91 at.
#[test]
fn a_slope_under_a_large_light_does_not_shadow_itself() {
    let Some(mut harness) = soft_harness(true) else {
        return;
    };
    let heading = 20f32.to_radians();
    let uphill = Vec3::new(heading.cos(), 0., heading.sin());
    let up = (uphill + Vec3::Y).normalize();
    let normal = (Vec3::Y - uphill).normalize();
    let slope = plane(Vec3::ZERO, up.cross(normal) * 6., up * 6.);
    let (mut scene, _) = scene(&harness, vec![slope]);
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let lights: Vec<_> = [0.7, 0.8, 1.]
        .into_iter()
        .flat_map(|radius| {
            let point = Light {
                shape: LightShape::Point { radius },
                ..point(Vec3::new(0., 4., 0.), 9.)
            };
            [
                ("spot", radius, spot_above(radius)),
                ("point", radius, point),
            ]
        })
        .map(|(label, radius, light)| {
            let light = scene.add_light(&device, &queue, light).unwrap();
            (label, radius, light)
        })
        .collect();
    harness.frame(&mut scene, &soft_input());
    let receivers = [-0.3, 0., 0.3].map(|metres| up * metres);
    for (label, radius, light) in lights {
        let observed = harness.mean_visibility_on(light, &receivers, normal);
        for (receiver, visibility) in receivers.iter().zip(observed) {
            assert!(
                visibility > 0.9999,
                "a slope 4 m below a {label} light of radius {radius} m, at {receiver:?}: visibility {visibility}"
            );
        }
    }
}

// A caster's penumbra on a slope is the one the light's size casts there
// (#841). Plausible defects: the slope's own texels averaged into the
// blockers, which narrows the penumbra and darkens its lit side; the
// search or the filter alone following the plane; a plane followed too
// steeply, which puts the slope's downhill texels above the depth its
// taps are compared at. The oracle is similar triangles from the light's
// rim: a light of radius 1 m 4 m above the point x = 0 of a plane rising
// 45° toward +x, and an edge half way down to it over x < 0. The plane's
// point at x is 4 - x below the light and the edge 2, so its penumbra is
// (2 - x) / 2 wide there: lit from x = 2 / 3 and dark from x = -2. 0.3 m
// either side is partly lit; 0.8 m uphill, wholly lit, as an unoccluded
// slope is, and 2.4 m downhill, dark.
#[test]
fn a_local_penumbra_on_a_slope_is_the_lights() {
    let Some(mut harness) = soft_harness(true) else {
        return;
    };
    let up = (Vec3::X + Vec3::Y).normalize();
    let normal = (Vec3::Y - Vec3::X).normalize();
    let world = vec![
        plane(Vec3::ZERO, up.cross(normal) * 6., up * 6.),
        plane(Vec3::new(-6., 2., 0.), Vec3::X * 6., Vec3::Z * 6.),
    ];
    let (mut scene, _) = scene(&harness, world);
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let lights = [
        ("spot", spot_above(1.)),
        (
            "point",
            Light {
                shape: LightShape::Point { radius: 1. },
                ..point(Vec3::new(0., 4., 0.), 9.)
            },
        ),
    ]
    .map(|(label, light)| (label, scene.add_light(&device, &queue, light).unwrap()));
    harness.frame(&mut scene, &soft_input());
    let receivers = [0.8, 0.3, -0.3, -2.4].map(|x| Vec3::new(x, x, 0.));
    for (label, light) in lights {
        let observed = harness.mean_visibility_on(light, &receivers, normal);
        let label = format!("a {label} light's edge over a slope: {observed:?}");
        assert!(observed[0] > 0.9999, "{label}: 0.8 m uphill");
        for partial in &observed[1..3] {
            assert!((0.05..0.95).contains(partial), "{label}: 0.3 m either side");
        }
        assert!(observed[3] < 0.01, "{label}: 2.4 m downhill");
    }
}

// What lies behind a receiver on a slope does not change its penumbra
// (#948). Plausible defect: the blocker search compares its downhill taps
// at the depth the receiver's plane has there, farther from the light than
// the receiver, so a surface beyond the slope's foot that lies between the
// two counts as a blocker and pulls the blockers' mean distance toward the
// receiver, narrowing the penumbra. The oracle is geometric: a point lit
// by part of a light is occluded only by what lies between it and the
// light, nearer the light than itself, so a surface farther from the light
// than the receiver cannot change what reaches it. A light of radius 1 m
// hangs 4 m above a 45° slope rising toward +x through the origin, which
// ends 0.4 m either side of it; an edge 0.5 m above the floor covers
// z > 0, casting a penumbra (1 · 0.5 / 3.5 = 0.14 m) across z = 0. A ledge
// 0.2 m below the receiver, beyond the slope's foot, lies 0.36 m and more
// from it in the light's view, within the search's 1 m and beyond the
// filter's 0.14 m. With and without the ledge, the receivers across the
// penumbra take the same light.
#[test]
fn what_lies_behind_a_receiver_on_a_slope_does_not_change_its_penumbra() {
    let offsets = [-0.1, -0.05, 0.05, 0.1];
    let (Some(open), Some(ledged)) = (
        slope_penumbra(false, &offsets),
        slope_penumbra(true, &offsets),
    ) else {
        return;
    };
    for ((label, open), (_, ledged)) in open.iter().zip(&ledged) {
        assert!(
            open[0] > 0.55 && open[3] < 0.45,
            "a {label} light's receivers cross the edge's penumbra: {open:?}"
        );
        for (offset, (open, ledged)) in offsets.iter().zip(open.iter().zip(ledged)) {
            assert!(
                (open - ledged).abs() < 1e-4,
                "a {label} light, {offset} m across the edge: {open} alone, {ledged} with a ledge behind the receiver"
            );
        }
    }
}

/// The mean visibility of a spot and a point light, in turn, at the points
/// `offsets` along z on the slope of
/// `what_lies_behind_a_receiver_on_a_slope_does_not_change_its_penumbra`,
/// with the ledge behind it where `ledge`.
fn slope_penumbra(ledge: bool, offsets: &[f32]) -> Option<[(&'static str, Vec<f32>); 2]> {
    let mut harness = soft_harness(true)?;
    let up = (Vec3::X + Vec3::Y).normalize();
    let normal = (Vec3::Y - Vec3::X).normalize();
    let mut world = vec![
        plane(
            Vec3::ZERO,
            up * 0.4 * std::f32::consts::SQRT_2,
            Vec3::Z * 6.,
        ),
        plane(Vec3::new(0., 0.5, 3.), Vec3::X * 6., Vec3::Z * 3.),
    ];
    if ledge {
        world.push(plane(Vec3::new(-3.4, -0.2, 0.), Vec3::X * 3., Vec3::Z * 6.));
    }
    let (mut scene, _) = scene(&harness, world);
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let point_light = Light {
        shape: LightShape::Point { radius: 1. },
        ..point(Vec3::new(0., 4., 0.), 9.)
    };
    let lights = [("spot", spot_above(1.)), ("point", point_light)]
        .map(|(label, light)| (label, scene.add_light(&device, &queue, light).unwrap()));
    harness.frame(&mut scene, &soft_input());
    let receivers: Vec<_> = offsets.iter().map(|&z| Vec3::new(0., 0., z)).collect();
    Some(
        lights.map(|(label, light)| (label, harness.mean_visibility_on(light, &receivers, normal))),
    )
}

// A surface a point or spot light meets almost edge on, beneath a roof,
// stays in the roof's shadow (#905). Plausible defect: the receiver's
// plane followed without bound, so that for a plane nearly parallel to the
// direction to the light its uphill taps are compared nearer the light
// than the roof and count as lit, along a spot's face or along a cube's
// taps' rays. The oracle is geometric: a double-sided wall in the plane
// x = 0 hangs from a roof 1.5 m above the floor that reaches 3 m either
// side of it and 6 m along it; lights of radius 0.1 and 0.2 m hang 4 m up,
// in the wall's plane and 0.03 m to either side of it. From points 0.3 and
// 0.5 m beneath the roof a ray toward any part of such a light meets the
// roof within 0.04 m of the wall: no light reaches them. Unbounded, they
// took 0.19 to 0.47 of the spots and up to 0.26 of the point lights.
#[test]
fn a_surface_a_light_meets_edge_on_beneath_a_roof_takes_its_shadow() {
    let Some(mut harness) = soft_harness(true) else {
        return;
    };
    let world = vec![
        plane(Vec3::new(0., 1.5, 0.), Vec3::X * 3., Vec3::Z * 6.),
        plane(Vec3::new(0., 0.75, 0.), Vec3::Y * 0.75, Vec3::Z * 6.),
    ];
    let (mut scene, _) = scene(&harness, world);
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let lights: Vec<_> = [-0.03, 0., 0.03]
        .into_iter()
        .flat_map(|x| [0.1, 0.2].map(|radius| (x, radius)))
        .flat_map(|(x, radius)| {
            let position = Vec3::new(x, 4., 0.);
            let spot = Light {
                position,
                ..spot_above(radius)
            };
            let point = Light {
                shape: LightShape::Point { radius },
                ..point(position, 9.)
            };
            [("spot", x, radius, spot), ("point", x, radius, point)]
        })
        .map(|(label, x, radius, light)| {
            let light = scene.add_light(&device, &queue, light).unwrap();
            (label, x, radius, light)
        })
        .collect();
    harness.frame(&mut scene, &soft_input());
    let receivers = [(0., 1.2), (0., 1.), (0.5, 1.2), (-0.5, 1.)].map(|(z, y)| Vec3::new(0., y, z));
    for (label, x, radius, light) in lights {
        let observed = harness.mean_visibility_on(light, &receivers, Vec3::X);
        for (receiver, visibility) in receivers.iter().zip(observed) {
            assert!(
                visibility < 0.01,
                "a {label} light of radius {radius} m at x = {x}, at {receiver:?} beneath the roof: visibility {visibility}"
            );
        }
    }
}

// A wide spot reads nothing from the cube faces its cone does not reach
// (#947). Plausible defect: a light that changes shape keeps its six slots
// and redraws only the faces it now draws, so a face it no longer draws
// keeps the depth an earlier shadow left there, and a soft filter's taps
// that cross the edge of a drawn face read it as a blocker. The oracle is
// geometric: on the second frame nothing in the scene casts, so every
// receiver sees the whole light. On the first a point light of radius 1 m
// draws a blocker 0.5 m away into its -X face; on the second the same light
// is a spot 50° wide, tilted 10° from -Z toward +X, which draws the faces
// its cone reaches but not -X (55° from its axis at the nearest), and the
// blocker has gone. Receivers 2 m away, 45° from the spot's axis toward -X
// and so 10° short of the -X face, take taps up to 27° across, well into
// it. With that face's stale depth they read 0.72.
#[test]
fn a_wide_spot_reads_no_stale_depth_from_the_faces_it_does_not_draw() {
    let Some(mut harness) = soft_harness(true) else {
        return;
    };
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let (mut scene, _) = scene(&harness, Vec::new());
    let wall = scene
        .add_asset(
            &device,
            &queue,
            asset(vec![plane(Vec3::ZERO, Vec3::Y * 0.45, Vec3::Z * 0.45)]),
        )
        .unwrap();
    let blocker = scene
        .add_instance(
            &device,
            &queue,
            at(wall.model, Vec3::NEG_X * 0.5),
            Mobility::Moving,
        )
        .unwrap();
    let point_light = Light {
        shape: LightShape::Point { radius: 1. },
        ..point(Vec3::ZERO, 9.)
    };
    let light = scene.add_light(&device, &queue, point_light).unwrap();
    let input = soft_input();
    harness.frame(&mut scene, &input);
    // The -X face holds the blocker: 2 m behind it, it hides about half of
    // the light.
    let behind = harness.mean_visibility(light, &[Vec3::NEG_X * 2.]);
    assert!(
        behind[0] < 0.6,
        "behind the point light's blocker: {behind:?}"
    );
    let tilt = 10f32.to_radians();
    let spot = Light {
        shape: LightShape::Spot {
            direction: Vec3::new(tilt.sin(), 0., -tilt.cos()),
            inner_angle: 0.,
            outer_angle: 50f32.to_radians(),
            radius: 1.,
        },
        ..point_light
    };
    let super::shape::Shape::Cube { faces } = super::shape::LightView::new(&spot).unwrap().shape
    else {
        panic!("a spot 50° wide casts through cube faces");
    };
    assert_eq!(
        faces & 0b10_0010,
        0b10_0000,
        "the spot draws -Z but not -X: {faces:#08b}"
    );
    scene.set_light(&queue, light, spot).unwrap();
    scene
        .set_instance(&queue, blocker, at(wall.model, Vec3::Z * 50.))
        .unwrap();
    harness.frame(&mut scene, &input);
    let receivers = [-0.15, 0., 0.15].map(|lift: f32| {
        let angle = 35f32.to_radians();
        Vec3::new(-angle.sin(), lift, -angle.cos()) * 2.
    });
    let observed = harness.mean_visibility(light, &receivers);
    for (receiver, visibility) in receivers.iter().zip(observed) {
        assert!(
            visibility > 0.9999,
            "an unoccluded receiver at {receiver:?} beside the spot's undrawn -X face: visibility {visibility}"
        );
    }
}

// A receiver its normal offset carries past a light's range takes the
// shadow at the range, where the map holds nothing beyond its casters
// (#947). Plausible defects: the offset point's depth taken beyond the
// faces' far plane, below the empty texels' 0, so an unoccluded receiver
// within range reads as shadowed; or such a receiver taken as lit outright,
// so one behind a caster loses its shadow. The oracle is geometric: point
// and spot lights of radius 3 m at the origin reach 9 m, a wall 6 m wide
// stands 4 m along +Z, and nothing lies along +X. Receivers 8.995 m along
// each axis, within range, face 17.5° beyond a right angle from the light,
// which a light that size still reaches (its sphere spans 19.5° there).
// Low quality's 256-texel slots offset them 0.18 m (cube) and 0.12 m (spot)
// along their normals, 0.054 m and 0.037 m away from the light, against
// 0.02 m toward it: to 9.029 and 9.012 m. The one along +X sees the light,
// the one behind the wall does not.
#[test]
fn a_receiver_offset_past_the_range_keeps_the_shadow_at_the_range() {
    let Some(mut harness) = Harness::new() else {
        return;
    };
    harness.settings.shadow_quality = ShadowQuality::Low;
    harness.settings.soft_shadows = crate::settings::SoftShadows::Off;
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let (mut scene, _) = scene(
        &harness,
        vec![plane(Vec3::Z * 4., Vec3::X * 3., Vec3::Y * 3.)],
    );
    let wide = Light {
        shape: LightShape::Point { radius: 3. },
        ..point(Vec3::ZERO, 9.)
    };
    let spot = |direction| Light {
        shape: LightShape::Spot {
            direction,
            inner_angle: 0.,
            outer_angle: 0.6,
            radius: 3.,
        },
        ..wide
    };
    let lights = [
        ("point", wide, wide),
        ("spot", spot(Vec3::X), spot(Vec3::Z)),
    ]
    .map(|(label, open, walled)| {
        let open = scene.add_light(&device, &queue, open).unwrap();
        let walled = scene.add_light(&device, &queue, walled).unwrap();
        (label, open, walled)
    });
    harness.frame(&mut scene, &input());
    let away = 0.3;
    let across = (1f32 - away * away).sqrt();
    for (label, open, walled) in lights {
        let lit = harness.visibility(
            open,
            &[(Vec3::X * 8.995, Vec3::new(away, across, 0.))],
            Seen::Camera,
        );
        assert!(
            lit[0] > 0.9999,
            "a {label} light's unoccluded receiver at its range: visibility {}",
            lit[0]
        );
        let shadowed = harness.visibility(
            walled,
            &[(Vec3::Z * 8.995, Vec3::new(0., across, away))],
            Seen::Camera,
        );
        assert!(
            shadowed[0] < 0.0001,
            "a {label} light's receiver behind the wall at its range: visibility {}",
            shadowed[0]
        );
    }
}

/// A narrow casting spot light at `position` shining down, one face in the
/// atlas, that reaches the identity camera's view.
fn narrow_spot(position: Vec3) -> Light {
    Light {
        shape: LightShape::Spot {
            direction: Vec3::NEG_Y,
            inner_angle: 0.,
            outer_angle: 0.3,
            radius: LightShape::DEFAULT_RADIUS,
        },
        ..point(position, 3.)
    }
}

// Plausible defects: the atlas's faces skipped while something still reads
// them (a blended surface, a light the ray-traced slots cannot hold, a
// surface that passes
// diffuse light through), or placed while the slots hold every eligible
// light and nothing else reads the atlas (the cost the skip removes); and a
// cache that records faces it skipped as drawn, or forgets what the atlas
// still holds, so that the frame that reads the atlas again shows a stale
// or missing shadow. The oracles: the faces the production encoder drew,
// the atlases group 0 binds (one texel until a frame draws a face), and the
// light's visibility through the frame's atlas behind each blocker on the
// frame that reads it again, geometric as above, with the moving blocker
// moved while the atlas went unread. Fifteen local lights fill the slots;
// a sixteenth is left to the maps.
#[test]
fn the_local_atlas_is_drawn_only_while_something_reads_it() {
    let Some(mut harness) = Harness::traced() else {
        return;
    };
    let (mut scene, light, far, model) = cached_scene(&mut harness);
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let input = input();
    let skips = |stats: LocalShadowStats, shadowed: usize, label: &str| {
        assert_eq!(stats.shadowed, shadowed, "{label}: {stats:?}");
        assert_eq!(
            (stats.faces_drawn, stats.layers_drawn, stats.draws),
            (0, 0, 0),
            "{label}: {stats:?}"
        );
    };
    // The rays alone: no face drawn, and no atlas made, with the moving
    // blocker coming into range.
    skips(harness.frame(&mut scene, &input), 1, "rays alone");
    let atlas = harness.renderer.view.shadows.local.test_allocation();
    assert!(!atlas.holds(light), "an unread atlas placed the light");
    scene
        .set_instance(&queue, far, at(model, Vec3::new(0., 0., 2.)))
        .unwrap();
    skips(harness.frame(&mut scene, &input), 1, "rays alone, moved");
    assert_eq!(bound_atlases(&harness.renderer.view), [[1, 1]; 2]);
    // A blended surface in view, out of the light's way, reads the atlas:
    // every face is drawn as it stands now.
    let mut glass = asset(vec![plane(
        Vec3::new(0., 0.5, 0.5),
        Vec3::X * 0.1,
        Vec3::Y * 0.1,
    )]);
    glass.materials[0].alpha = crate::AlphaMode::Blend {
        receives_screen_space_reflections: false,
        keeps_specular: false,
    };
    let glass_model = scene.add_asset(&device, &queue, glass).unwrap().model;
    let glass = scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                model: glass_model,
                pose: Mat4::IDENTITY,
                visible: true,
                capture_visible: false,
            },
            Mobility::Static,
        )
        .unwrap();
    let read = harness.frame(&mut scene, &input);
    assert!(read.faces_drawn > 0, "a blended surface: {read:?}");
    harness.expect(
        light,
        &[(BEHIND_STATIC, 0.), (BEHIND_MOVING, 0.)],
        "a blended surface",
    );
    // A live probe has its own atlas. The camera still needs none while
    // the blocker leaves. The sixteenth light below makes it read again.
    scene.remove_instance(glass).unwrap();
    skips(
        harness.frame(&mut scene, &input),
        1,
        "the blended surface gone",
    );
    scene
        .set_instance(&queue, far, at(model, Vec3::new(0., 0., 50.)))
        .unwrap();
    skips(
        harness.frame(&mut scene, &input),
        1,
        "unread, the blocker gone",
    );
    let probe = scene
        .add_live_specular_probe(
            &device,
            &queue,
            crate::LiveSpecularProbe {
                center: Vec3::new(0., 3., 0.),
                world_to_local: Mat4::from_translation(Vec3::new(0., -3., 0.)),
                influence: crate::SpecularProbeBox {
                    min: Vec3::splat(-1.),
                    max: Vec3::splat(1.),
                },
                blend: Vec3::ZERO,
                proxy: None,
                face_size: 64,
                hidden_groups: 0,
            },
        )
        .unwrap();
    skips(harness.frame(&mut scene, &input), 1, "a live probe");
    scene
        .remove_live_specular_probe(&device, &queue, probe)
        .unwrap();
    skips(harness.frame(&mut scene, &input), 1, "the live probe gone");
    // Fifteen spots beside the point light are one light more than the
    // fifteen local slots hold, which the maps then shadow; with one spot
    // fewer, the slots hold every light.
    let spots: Vec<_> = (0..15)
        .map(|index| {
            let x = -0.9 + 0.12 * index as f32;
            scene
                .add_light(&device, &queue, narrow_spot(Vec3::new(x, 0.8, 0.5)))
                .unwrap()
        })
        .collect();
    let crowded = harness.frame(&mut scene, &input);
    assert_eq!(crowded.shadowed, 16, "sixteen lights: {crowded:?}");
    assert!(crowded.faces_drawn > 0, "sixteen lights: {crowded:?}");
    harness.expect(
        light,
        &[(BEHIND_STATIC, 0.), (BEHIND_MOVING, 1.)],
        "sixteen lights",
    );
    let mut fading = *scene.light(spots[0]).unwrap();
    fading.shadow_opacity = 0.001;
    scene.set_light(&queue, spots[0], fading).unwrap();
    skips(
        harness.frame(&mut scene, &input),
        15,
        "at the opacity cutoff",
    );
    scene.remove_light(spots[0]).unwrap();
    scene
        .set_instance(&queue, far, at(model, Vec3::new(0., 0., 2.)))
        .unwrap();
    skips(
        harness.frame(&mut scene, &input),
        15,
        "fifteen lights, moved",
    );
    // Fog brings back the maps. A moving light must compare against the
    // previous unread frame, even if it returns to its old atlas position.
    scene.set_light(&queue, light, point(Vec3::Y, 9.)).unwrap();
    skips(harness.frame(&mut scene, &input), 15, "unread, light moved");
    scene
        .set_light(&queue, light, point(Vec3::ZERO, 9.))
        .unwrap();
    let mut foggy = input;
    foggy.camera.projection = crate::perspective(1., 1., 0.1);
    foggy.atmosphere = true;
    foggy.fog.density = 0.05;
    harness.settings.atmosphere = true;
    let read = harness.frame(&mut scene, &foggy);
    assert_eq!(read.faces_drawn, 6, "moving light in fog: {read:?}");
    harness.expect_seen(
        light,
        &[(BEHIND_STATIC, 0.), (BEHIND_MOVING, 0.)],
        Seen::Fog,
        "fog",
    );
    skips(harness.frame(&mut scene, &input), 15, "fog gone");
    // A material that passes diffuse light through reads the atlas for its
    // other side, wherever it is.
    let mut leaf = asset(vec![plane(Vec3::new(0., 0., 40.), Vec3::X, Vec3::Y)]);
    leaf.materials[0].diffuse_transmission = 1.;
    scene.add_asset(&device, &queue, leaf).unwrap();
    let read = harness.frame(&mut scene, &input);
    assert!(read.faces_drawn > 0, "diffuse transmission: {read:?}");
    harness.expect(
        light,
        &[(BEHIND_STATIC, 0.), (BEHIND_MOVING, 0.)],
        "diffuse transmission",
    );
}

// A local soft shadow (both spot and point cube) must have exact zero
// per-frame variance at individual pixels across 16 consecutive TAA frames
// as `frame_count` advances 0..15.
#[test]
fn local_soft_shadows_are_temporally_invariant_across_frames() {
    let Some(mut harness) = soft_harness(true) else {
        return;
    };
    let (mut scene, _) = scene(&harness, edge_world(3., glam::Quat::IDENTITY, Vec3::ZERO));
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let spot = scene.add_light(&device, &queue, spot_above(0.2)).unwrap();
    let point_light = scene
        .add_light(
            &device,
            &queue,
            Light {
                shape: LightShape::Point { radius: 0.2 },
                ..point(Vec3::new(0., 4., 0.), 9.)
            },
        )
        .unwrap();
    let mut frame_in = soft_input();
    frame_in.camera_cut = false;
    let queries: Vec<_> = (0..64u32)
        .map(|i| (Vec3::new(0.1, 0., 0.), Vec3::Y, [i % 8, i / 8]))
        .collect();
    let mut base_spot: Option<Vec<f32>> = None;
    let mut base_point: Option<Vec<f32>> = None;
    let mut max_spot_delta = 0.0_f32;
    let mut max_point_delta = 0.0_f32;
    for _ in 0..16 {
        harness.frame(&mut scene, &frame_in);
        let s = harness.pixel_visibility(spot, &queries, Seen::Camera, Side::Own);
        let p = harness.pixel_visibility(point_light, &queries, Seen::Camera, Side::Own);
        if let Some(base) = &base_spot {
            for (&v, &b) in s.iter().zip(base) {
                max_spot_delta = max_spot_delta.max((v - b).abs());
            }
        } else {
            base_spot = Some(s);
        }
        if let Some(base) = &base_point {
            for (&v, &b) in p.iter().zip(base) {
                max_point_delta = max_point_delta.max((v - b).abs());
            }
        } else {
            base_point = Some(p);
        }
    }
    let spot_mean = base_spot.as_ref().unwrap().iter().sum::<f32>() / 64.;
    let point_mean = base_point.as_ref().unwrap().iter().sum::<f32>() / 64.;
    assert!(
        (0.05..0.95).contains(&spot_mean) && (0.05..0.95).contains(&point_mean),
        "receivers must sit inside the penumbra: spot={spot_mean:.4}, point={point_mean:.4}"
    );
    assert_eq!(
        max_spot_delta, 0.0,
        "spot soft PCSS must have exact zero per-frame variance"
    );
    assert_eq!(
        max_point_delta, 0.0,
        "point cube soft PCSS must have exact zero per-frame variance"
    );
}

// Guards the local soft-shadow pre-check's shadowed early-out, which holds
// only where the taps at the capped penumbra's reach are dark too (D-171;
// a blocker-distance condition before it): when a caster lies closer to the
// light than halfway (1 m below a light 4 m above the floor, radius 0.2 m),
// the penumbra (0.2 * 3 / 1 = 0.6 m) is 3x wider than the search disc (0.2 m).
// At x = -0.30 m (outside the 0.2 m search disc, so all 9 pre-check taps are
// occluded, yet strictly inside the 0.6 m penumbra), visibility must remain
// partial rather than falsely early-outing to 0.0, for both spot and point
// lights, while deep interiors (-0.90 m and +0.90 m) reach 0.0 and 1.0.
#[test]
fn local_soft_pcss_perspective_close_blocker_wide_penumbra_not_clipped() {
    let Some(mut harness) = soft_harness(true) else {
        return;
    };
    let (mut scene, _) = scene(&harness, edge_world(3., glam::Quat::IDENTITY, Vec3::ZERO));
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let spot = scene.add_light(&device, &queue, spot_above(0.2)).unwrap();
    let point_light = scene
        .add_light(
            &device,
            &queue,
            Light {
                shape: LightShape::Point { radius: 0.2 },
                ..point(Vec3::new(0., 4., 0.), 9.)
            },
        )
        .unwrap();
    harness.frame(&mut scene, &soft_input());
    // [-0.90 m (deep shadow), -0.30 m (dark-side wide penumbra outside search=0.2 m), +0.90 m (fully lit)]
    let receivers = [
        Vec3::new(-0.90, 0., 0.),
        Vec3::new(-0.30, 0., 0.),
        Vec3::new(0.90, 0., 0.),
    ];
    for (label, light) in [("spot", spot), ("point", point_light)] {
        let vis = harness.mean_visibility(light, &receivers);
        assert!(
            vis[0] < 0.01,
            "{label}: deep shadow interior at -0.90 m should be dark: {vis:?}"
        );
        assert!(
            (0.05..0.5).contains(&vis[1]),
            "{label}: dark-side wide penumbra at -0.30 m (outside search=0.2 m, inside penumbra=0.6 m) must stay partial: {vis:?}"
        );
        assert!(
            vis[2] > 0.99,
            "{label}: fully lit interior at +0.90 m should be lit: {vis:?}"
        );
    }
}

// Guards the multi-caster contact-hardening blocker ratio (f^2 weighting),
// the shadowed early-out at the capped penumbra's reach, the regular-octagon precheck,
// and the wide-penumbra antipodal Vogel expansion + Hilbert-golden rotation:
// A close fixture blocker (0.365 m below a light of radius 0.18 m at y = 0.20 m)
// sits over a wider plinth (y = -1.25 m) whose edge projects 0.12 m past the
// fixture's silhouette onto a floor at y = -2.10 m. Across a dense line of
// receivers spanning from lit floor (+0.30 m past the plinth edge) deep into
// the overlapped shadow (-0.60 m):
// 1. Visibility stays monotonic with zero bright cutout inside the plinth's
//    shadow, and reaches <= 0.02 where the plinth alone occludes the full disc.
// 2. Across an 8x8 pixel block at every world point (including the lit-side
//    precheck boundary d in [0.65 R, 0.98 R]), rotational spread stays smooth
//    (stddev < 0.035, max - min < 0.12) with no checkerboard stippling.
#[test]
fn close_fixture_caster_overlapping_far_contact_caster_stays_monotonic_and_unstippled() {
    let Some(mut harness) = soft_harness(true) else {
        return;
    };
    let light_y = 0.20_f32;
    let fixture_y = -0.165_f32;
    let plinth_y = -1.25_f32;
    let floor_y = -2.10_f32;
    let d_floor = light_y - floor_y; // 2.30 m
    let d_fixture = light_y - fixture_y; // 0.365 m
    let d_plinth = light_y - plinth_y; // 1.45 m
    // Place the plinth edge so it projects to x = 0.0 on the floor, and a
    // realistic finite close fixture (brazier rim / sconce bracket projecting a
    // 0.16 m silhouette across [-0.28 m, -0.12 m] inside the plinth shadow).
    let plinth_edge_x = 0.0_f32;
    let fixture_near_x = -0.12 * (d_fixture / d_floor);
    let fixture_width = 0.16 * (d_fixture / d_floor);
    let meshes = vec![
        plane(Vec3::new(0., floor_y, 0.), Vec3::X * 6., Vec3::Z * 6.),
        plane(
            Vec3::new(plinth_edge_x - 3., plinth_y, 0.),
            Vec3::X * 3.,
            Vec3::Z * 3.,
        ),
        plane(
            Vec3::new(fixture_near_x - fixture_width, fixture_y, 0.),
            Vec3::X * fixture_width,
            Vec3::Z * 1.5,
        ),
    ];
    let (mut scene, _) = scene(&harness, meshes);
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let radius = 0.18_f32;
    let spot = scene
        .add_light(
            &device,
            &queue,
            Light {
                shape: LightShape::Spot {
                    direction: Vec3::NEG_Y,
                    inner_angle: 0.,
                    outer_angle: 0.9,
                    radius,
                },
                ..point(Vec3::new(0., light_y, 0.), 9.)
            },
        )
        .unwrap();
    let point_light = scene
        .add_light(
            &device,
            &queue,
            Light {
                shape: LightShape::Point { radius },
                ..point(Vec3::new(0., light_y, 0.), 9.)
            },
        )
        .unwrap();
    harness.frame(&mut scene, &soft_input());

    // Plinth's own geometric penumbra half-width on the floor:
    // R * (d_floor - d_plinth) / d_plinth = 0.18 * 0.85 / 1.45 = 0.1055 m.
    let plinth_penumbra = radius * (d_floor - d_plinth) / d_plinth;
    let xs: Vec<f32> = (0..25).map(|i| 0.30 - i as f32 * (0.90 / 24.0)).collect();
    let mut queries = Vec::with_capacity(xs.len() * 64);
    for &x in &xs {
        for py in 0..8u32 {
            for px in 0..8u32 {
                queries.push((Vec3::new(x, floor_y, 0.), Vec3::Y, [px, py]));
            }
        }
    }

    for (label, light) in [("spot", spot), ("point", point_light)] {
        let samples = harness.pixel_visibility(light, &queries, Seen::Camera, Side::Own);
        let mut prev_mean = 1.0_f32;
        for (i, &x) in xs.iter().enumerate() {
            let block = &samples[i * 64..(i + 1) * 64];
            let mean = block.iter().sum::<f32>() / 64.0;
            let min_v = block.iter().copied().fold(f32::INFINITY, f32::min);
            let max_v = block.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let var = block.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / 64.0;
            let stddev = var.sqrt();

            assert!(
                mean <= prev_mean + 0.025,
                "{label} at x={x:+.3} m: non-monotonic rebound / bright cutout inside shadow (mean={mean:.4} > prev={prev_mean:.4})"
            );
            if x < -(plinth_penumbra + 0.05) {
                assert!(
                    mean <= 0.03,
                    "{label} at x={x:+.3} m: overlapped plinth shadow must stay dark (mean={mean:.4})"
                );
            }
            let (sd_limit, spread_limit) = if x >= -0.15 {
                (0.035, 0.12)
            } else {
                (0.05, 0.16)
            };
            assert!(
                stddev < sd_limit && (max_v - min_v) < spread_limit,
                "{label} at x={x:+.3} m: rotational stippling too high (mean={mean:.4}, stddev={stddev:.4}, spread={:.4})",
                max_v - min_v
            );
            prev_mean = mean;
        }
    }
}

// Guards the regular-octagon precheck and lit-side coverage taper for a single
// close caster (b = 1 m, D = 4 m, R = 0.20 m): across the lit-side precheck
// and search-rim band x in [0.60 R, 1.05 R], visibility must decrease
// monotonically toward the shadow edge with low rotational variance (no 41%
// diamond-precheck checkerboard and no k = 1 -> 0 lit-side cliff).
#[test]
fn local_soft_lit_precheck_boundary_has_no_rotational_stipple_or_cliff() {
    let Some(mut harness) = soft_harness(true) else {
        return;
    };
    let (mut scene, _) = scene(&harness, edge_world(3., glam::Quat::IDENTITY, Vec3::ZERO));
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let radius = 0.20_f32;
    let spot = scene
        .add_light(&device, &queue, spot_above(radius))
        .unwrap();
    let point_light = scene
        .add_light(
            &device,
            &queue,
            Light {
                shape: LightShape::Point { radius },
                ..point(Vec3::new(0., 4., 0.), 9.)
            },
        )
        .unwrap();
    harness.frame(&mut scene, &soft_input());

    let xs: Vec<f32> = (0..10).map(|i| (1.05 - i as f32 * 0.05) * radius).collect();
    let mut queries = Vec::with_capacity(xs.len() * 64);
    for &x in &xs {
        for py in 0..8u32 {
            for px in 0..8u32 {
                queries.push((Vec3::new(x, 0., 0.), Vec3::Y, [px, py]));
            }
        }
    }
    for (label, light) in [("spot", spot), ("point", point_light)] {
        let samples = harness.pixel_visibility(light, &queries, Seen::Camera, Side::Own);
        let mut prev_mean = 1.0_f32;
        for (i, &x) in xs.iter().enumerate() {
            let block = &samples[i * 64..(i + 1) * 64];
            let mean = block.iter().sum::<f32>() / 64.0;
            let min_v = block.iter().copied().fold(f32::INFINITY, f32::min);
            let max_v = block.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let var = block.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / 64.0;
            let stddev = var.sqrt();
            assert!(
                mean <= prev_mean + 0.02,
                "{label} at x={x:+.3} m: non-monotonic lit-side rim ({mean:.4} > {prev_mean:.4})"
            );
            assert!(
                stddev < 0.04 && (max_v - min_v) < 0.14,
                "{label} at x={x:+.3} m: lit-side precheck stippling too high (mean={mean:.4}, sd={stddev:.4}, spread={:.4})",
                max_v - min_v
            );
            prev_mean = mean;
        }
    }
}

/// A point light of `radius` metres 4 m above the floor at the origin.
fn point_above(radius: f32) -> Light {
    Light {
        shape: LightShape::Point { radius },
        ..point(Vec3::new(0., 4., 0.), 9.)
    }
}

/// `spot_profile` for any `light` above the floor: its mean visibility at
/// points `offsets` metres across the shadow of an edge `height` metres
/// above the floor, as a camera `back` metres behind the origin sees it,
/// with soft shadows on where `soft`.
fn light_profile(
    soft: bool,
    light: Light,
    height: f32,
    back: f32,
    offsets: &[f32],
) -> Option<Vec<f32>> {
    let mut harness = soft_harness(soft)?;
    let (mut scene, _) = scene(
        &harness,
        edge_world(height, glam::Quat::IDENTITY, Vec3::ZERO),
    );
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let light = scene.add_light(&device, &queue, light).unwrap();
    let eye = Vec3::Z * back;
    let mut input = soft_input();
    input.camera.view = Mat4::from_translation(-eye);
    input.camera.eye = eye;
    harness.frame(&mut scene, &input);
    let receivers: Vec<_> = offsets.iter().map(|&x| Vec3::new(x, 0., 0.)).collect();
    Some(harness.mean_visibility(light, &receivers))
}

// A caster far nearer its light than its receiver keeps its whole capped
// penumbra, and is fully dark only beyond it (#1050). Plausible defects of
// the full-shadow rule: returning 0 wherever the search disc is dark, which
// cuts the penumbra off at the light's radius from the hard edge; its
// further taps placed nearer than the widest filter, compared at the wrong
// depth or clamped onto dark texels, which cuts its tail off in a step; or
// never dark, leaving a residue in the umbra. The fixture: lights of radius
// 0.2 m 4 m above the floor and an edge 0.3 m below them (0.075 of the way
// to the floor), whose hard shadow edge lies beneath the lights. On the
// shadowed side, beyond the 0.2 m search disc, every search tap finds the
// caster, so the filter is the capped disc of 2.25 x 0.2 = 0.45 m (the cap
// 144522b9 states). The oracles there:
// - analytic: 0.25 m in, a disc of radius 0.45 m is lit over the segment
//   beyond a chord at u = 0.25 / 0.45, 0.5 - (u sqrt(1 - u^2) + asin u) / pi
//   = 0.165, which the 16-tap disc matches within D-149's 0.06;
// - continuity: across steps of 0.025 m the mean never rises (but for 0.02
//   of noise) and never falls by more than 0.064, twice the disc's steepest
//   fall there (2 sqrt(1 - u^2) / (pi 0.45) = 1.27 per metre at u = 0.44),
//   where a cut-off tail steps by the 0.1 to 0.2 it removes;
// - full shadow: from 0.5 m in, past the disc's 0.45 m and a texel of the
//   maps (under 2 cm), every pixel reads exactly 0.
#[test]
fn a_close_casters_capped_penumbra_is_whole_to_its_reach_and_dark_beyond() {
    let Some(mut harness) = soft_harness(true) else {
        return;
    };
    let (mut scene, _) = scene(&harness, edge_world(3.7, glam::Quat::IDENTITY, Vec3::ZERO));
    let (device, queue) = (harness.device.clone(), harness.queue.clone());
    let radius = 0.2_f32;
    let reach = 2.25 * radius;
    let spot = scene
        .add_light(&device, &queue, spot_above(radius))
        .unwrap();
    let point_light = scene
        .add_light(&device, &queue, point_above(radius))
        .unwrap();
    harness.frame(&mut scene, &soft_input());
    const STEP: f32 = 0.025;
    const BLOCK: u32 = 16;
    let depths: Vec<f32> = (0..17).map(|i| 0.2 + i as f32 * STEP).collect();
    let queries: Vec<_> = depths
        .iter()
        .flat_map(|&depth| {
            (0..BLOCK * BLOCK).map(move |i| {
                (
                    Vec3::new(-depth, 0., 0.),
                    Vec3::ZERO,
                    [i % BLOCK, i / BLOCK],
                )
            })
        })
        .collect();
    let lit_segment = |depth: f32| {
        let u = depth / reach;
        0.5 - (u * (1. - u * u).sqrt() + u.asin()) / std::f32::consts::PI
    };
    for (label, light) in [("spot", spot), ("point", point_light)] {
        let samples = harness.pixel_visibility(light, &queries, Seen::Camera, Side::Own);
        let blocks: Vec<_> = samples.chunks((BLOCK * BLOCK) as usize).collect();
        let means: Vec<f32> = blocks
            .iter()
            .map(|block| block.iter().sum::<f32>() / block.len() as f32)
            .collect();
        let partial = means[2];
        assert!(
            (partial - lit_segment(depths[2])).abs() < 0.06,
            "{label}: {partial} at {} m into the shadow, where the capped disc is lit over {}: {means:?}",
            depths[2],
            lit_segment(depths[2])
        );
        for (pair, depth) in means.windows(2).zip(&depths[1..]) {
            assert!(
                pair[1] <= pair[0] + 0.02 && pair[0] - pair[1] <= 0.064,
                "{label}: a step from {} to {} at {depth} m into the shadow: {means:?}",
                pair[0],
                pair[1]
            );
        }
        for (block, &depth) in blocks.iter().zip(&depths) {
            if depth >= 0.5 {
                let most = block.iter().copied().fold(0f32, f32::max);
                assert!(
                    most == 0.,
                    "{label}: {most} at {depth} m into the shadow, beyond the filter's {reach} m"
                );
            }
        }
    }
}

// The full-shadow rule does not depend on a cube's faces (#1050). Plausible
// defects: its taps at the filter's reach looked up in the receiver's face
// alone (past its edge they clamp to it), or at the receiver's depth in
// another face's measure, so a shadow whose lit side lies in the next face
// reads fully dark near the faces' edge, or one in a face not drawn reads
// dark. The oracle is equivalence by rotation, as
// `a_cube_shadow_does_not_depend_on_its_faces`: the close caster's fixture
// above (an edge 0.3 m below a point light of radius 0.2 m, 4 m above the
// floor) observed across its capped penumbra's dark side where the
// receivers lie at the centre of the light's downward face, and with the
// whole arrangement turned 45 degrees about the light so they straddle the
// edge between two faces: the profiles agree within 0.08 (one tap of
// sixteen, and rounding), and hold the partial light the rule must keep.
#[test]
fn a_close_casters_capped_penumbra_does_not_depend_on_a_cubes_faces() {
    let light_position = Vec3::new(0., 4., 0.);
    let offsets = [-0.6, -0.45, -0.35, -0.25, -0.15, 0.];
    let profile = |turn: glam::Quat| {
        let mut harness = soft_harness(true)?;
        let (mut scene, _) = scene(&harness, edge_world(3.7, turn, light_position));
        let (device, queue) = (harness.device.clone(), harness.queue.clone());
        let light = scene.add_light(&device, &queue, point_above(0.2)).unwrap();
        harness.frame(&mut scene, &soft_input());
        let receivers: Vec<_> = offsets
            .iter()
            .map(|&x| light_position + turn * (Vec3::new(x, 0., 0.) - light_position))
            .collect();
        Some(harness.mean_visibility(light, &receivers))
    };
    let (Some(centred), Some(straddling)) = (
        profile(glam::Quat::IDENTITY),
        profile(glam::Quat::from_rotation_z(45f32.to_radians())),
    ) else {
        return;
    };
    assert!(
        centred[0] == 0. && (0.05..0.4).contains(&centred[3]),
        "the receivers cross the capped penumbra's dark side: {centred:?}"
    );
    for (offset, (centred, straddling)) in offsets.iter().zip(centred.iter().zip(&straddling)) {
        assert!(
            (centred - straddling).abs() < 0.08,
            "{offset} m across the edge: {centred} at a face's centre, {straddling} across a face's edge"
        );
    }
}

// A penumbra that cannot pass the fixed filter's radius is the fixed
// filter (#1050). Plausible defects: the soft filter's pre-check returning
// its 0 or 1 where the fixed kernel, wider than the search disc, still
// holds partial light, so a small light's shadow edge is harder with soft
// shadows on than off; or the rule comparing the wrong radii, so it takes
// the fixed filter from a light whose penumbra does pass it. The oracle is
// the contract's equivalence: lights of radius 5 mm, 4 m above the floor,
// cast from an edge 1 m below them a capped penumbra of 2.25 x 5 mm = 1.1
// cm, inside the fixed filter's 1.9 texels of at least 1 cm each, so their
// visibility with the setting on equals the setting off at the same pixels,
// across the fixed kernel's partial light; lights of radius 0.2 m there,
// whose penumbra is 45 cm, differ from the fixed filter 0.3 m into the
// shadow, as `local_soft_pcss_perspective_close_blocker_wide_penumbra_not_clipped`
// requires.
#[test]
fn a_penumbra_within_the_fixed_filter_is_the_fixed_filter() {
    let offsets = [-0.3, -0.03, -0.02, -0.01, 0., 0.01, 0.02, 0.03];
    for (label, light) in [
        ("spot", spot_above as fn(f32) -> Light),
        ("point", point_above),
    ] {
        let profile = |soft, radius| light_profile(soft, light(radius), 3., 0., &offsets);
        let (Some(small_on), Some(small_off), Some(large_on)) = (
            profile(true, 0.005),
            profile(false, 0.005),
            profile(true, 0.2),
        ) else {
            return;
        };
        assert!(
            small_off[1..]
                .iter()
                .filter(|v| (0.05..0.95).contains(*v))
                .count()
                >= 2,
            "{label}: the receivers cross the fixed kernel's partial light: {small_off:?}"
        );
        for (offset, (on, off)) in offsets.iter().zip(small_on.iter().zip(&small_off)) {
            assert!(
                (on - off).abs() < 1e-5,
                "{label}, {offset} m across the edge: {on} with soft shadows, {off} without"
            );
        }
        assert!(
            small_off[0] < 0.01 && large_on[0] > 0.05,
            "{label}: 0.3 m into the shadow a 0.2 m light's penumbra reads {}, the fixed filter {}",
            large_on[0],
            small_off[0]
        );
    }
}

// A light in one of the atlas's small slots keeps its soft penumbra (D-191).
// Plausible defects: re-introducing a slot-size cutoff (such as disabling
// PCSS at <= 128 texels) so a light reallocating between 256- and 128-texel
// slots pops discontinuously between wide soft PCSS shadows and the fixed
// Castaño '13 filter. The oracle compares a point light of radius 0.2 m
// reaching 9 m, 4 m above the floor, with an edge 1 m below it: seen from
// the origin its coverage takes a 512-texel slot; seen from 300 m its 18 m
// reach covers 18 / (1.09 x 300) = 0.055 of the view's half extents, which
// takes a 128-texel slot (`Atlas::update`). In both slots, 0.3 m into the
// shadow holds partial soft penumbra (`> 0.05`) while the fixed filter
// (`soft_shadows: Off`) stays dark (`< 0.01`), and the soft profile stays
// consistent across the slot-size transition.
#[test]
fn a_light_in_a_small_slot_keeps_soft_shadows() {
    let offsets = [-0.6, -0.3, -0.15, 0., 0.15, 0.3, 0.6];
    let profile = |soft, back| light_profile(soft, point_above(0.2), 3., back, &offsets);
    let (Some(near_on), Some(near_off), Some(far_on), Some(far_off)) = (
        profile(true, 0.),
        profile(false, 0.),
        profile(true, 300.),
        profile(false, 300.),
    ) else {
        return;
    };
    assert!(
        near_on[1] > 0.05 && near_off[1] < 0.01,
        "in the largest slot the soft filter widens the penumbra: {near_on:?} against {near_off:?}"
    );
    assert!(
        far_off[0] < 0.01 && far_off[6] > 0.99,
        "the receivers cross the edge's shadow in the small slot: {far_off:?}"
    );
    assert!(
        far_on[1] > 0.05 && far_off[1] < 0.01,
        "in a 128-texel slot a 0.2 m light must keep its soft penumbra instead of popping to fixed: {far_on:?} against {far_off:?}"
    );
    assert!(
        (far_on[1] - near_on[1]).abs() < 0.12,
        "soft penumbra at -0.3 m must stay consistent between 512-texel ({}) and 128-texel ({}) slots",
        near_on[1],
        far_on[1]
    );
}
