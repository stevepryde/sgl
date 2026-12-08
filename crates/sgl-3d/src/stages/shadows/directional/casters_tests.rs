//! What a GPU-built cascade's casters draw, against the CPU-built casters
//! probe captures keep.
use crate::asset::{Asset, CpuMesh, Vertex};
use crate::shading::uniforms::{FrameUniform, ViewUniform};
use crate::stages::cull::Cull;
use crate::view::draw_list::gpu::camera_cull;
use crate::view::draw_list::{DrawInstances, DrawList};
use crate::view::pipelines::{GeometryPass, GeometryPipelines, LayerConstants};
use crate::view::population::Population;
use crate::view::{FrameViews, ViewData};
use crate::{InstanceState, Mobility, Scene, test_support};
use bytemuck::Zeroable;
use glam::{Mat4, Vec3, camera};

/// The cascade's texels a side.
const TEXELS: u32 = 256;
/// The positions slabs' largest size here: 174,762 vertices.
const SLAB_BYTES: u64 = 2 << 20;

/// A `cells`² grid of shared vertices across `side` metres about the
/// origin in x and z, its heights a hash of each vertex's cell, so the
/// casters' depths vary across it.
fn grid(cells: u32, side: f32, seed: u32, material: usize) -> CpuMesh {
    let mut vertices = Vec::new();
    for row in 0..=cells {
        for column in 0..=cells {
            let hash = (row * 7919 + column * 104_729 + seed * 1_299_709) % 1000;
            let at = |cell: u32| (cell as f32 / cells as f32 - 0.5) * side;
            vertices.push(Vertex {
                uv1: [0.0; 2],
                tangent: [0.; 4],
                lightmap_bounds: [0., 0., 1., 1.],
                lightmap_uv: [0.; 2],
                position: [at(column), hash as f32 * 1e-3, at(row)],
                normal: [0., 1., 0.],
                uv: [column as f32 / cells as f32, row as f32 / cells as f32],
                color: [1.; 4],
            });
        }
    }
    let mut indices = Vec::new();
    let corner = |row: u32, column: u32| row * (cells + 1) + column;
    for row in 0..cells {
        for column in 0..cells {
            let [a, b, c, d] = [
                corner(row, column),
                corner(row + 1, column),
                corner(row + 1, column + 1),
                corner(row, column + 1),
            ];
            indices.extend([a, b, c, a, c, d]);
        }
    }
    CpuMesh {
        vertices,
        indices,
        material,
        deformation: Default::default(),
    }
}

/// `mesh` with each pair of triangles, (a, b, c) and (a, c, d), given as
/// (a, b, c) and (c, d, a): the same triangles, which do not pair
/// (`SECTION_PAIRED`).
fn unpaired(mut mesh: CpuMesh) -> CpuMesh {
    for pair in mesh.indices.chunks_exact_mut(6) {
        pair.copy_from_slice(&[pair[0], pair[1], pair[2], pair[2], pair[5], pair[0]]);
    }
    mesh
}

/// `mesh` with a lone last triangle of its own, 2 m above its first corner.
fn with_lone_triangle(mut mesh: CpuMesh) -> CpuMesh {
    let first = mesh.vertices.len() as u32;
    let corner = Vec3::from_array(mesh.vertices[0].position) + Vec3::Y * 2.;
    for offset in [Vec3::ZERO, Vec3::Z, Vec3::X] {
        mesh.vertices.push(Vertex {
            position: (corner + offset).to_array(),
            ..mesh.vertices[0]
        });
    }
    mesh.indices.extend([first, first + 1, first + 2]);
    mesh
}

/// An asset of three grids, `seed`'s: a large single-sided opaque one whose
/// triangles pair, with a lone last triangle; a small double-sided one
/// masked over `test_support::half_cut_out`, whose triangles pair; and a
/// single-sided opaque one whose triangles do not.
fn terrain(seed: u32) -> Asset {
    let mut asset = test_support::masked(test_support::cube(), 0.5);
    let mut opaque = asset.materials[0].clone();
    opaque.alpha = crate::AlphaMode::Opaque;
    opaque.base_texture = None;
    opaque.double_sided = false;
    asset.materials.push(opaque);
    asset.meshes = vec![
        with_lone_triangle(grid(200, 9., seed, 1)),
        grid(90, 6., seed + 1, 0),
        unpaired(grid(60, 3., seed + 2, 1)),
    ];
    asset
}

/// An asset of one small grid, `seed`'s, of two sections whose triangles
/// do not pair, so a static instance's cascades draw it from their indexed
/// list (`Mesh::indexed_caster`): single-sided and opaque, or double-sided
/// and masked over `test_support::half_cut_out`.
fn patch(seed: u32, masked: bool) -> Asset {
    let mut asset = test_support::masked(test_support::cube(), 0.5);
    if !masked {
        let material = &mut asset.materials[0];
        material.alpha = crate::AlphaMode::Opaque;
        material.base_texture = None;
        material.double_sided = false;
    }
    asset.meshes = vec![unpaired(grid(10, 1.2, seed, 0))];
    asset
}

// Plausible defects: a GPU-built cascade's caster reading another mesh's
// positions (the cull carrying no first vertex, or another mesh's), reading
// at the wrong stride, reading another slab's (sets not keyed by their slab,
// or the executor binding one set's slab for another's), or a slab's group
// left over its buffer from before the slab grew, so meshes placed since
// read stale positions. The oracle is the CPU builder that probe captures
// keep, an independent path to the same positions: the cascade's casters
// drawn indexed through the vertex fetch from the same slabs, unculled.
// Culling drops only what lies outside the cascade, so the two depth maps
// agree texel for texel. The scene's slabs are small, so its models, 52,406
// vertices each, fill two: the first slab grows at the second and third
// models, and the fourth model's large grid starts the second slab while
// its smaller ones fit the first's last room. One instance mirrors, so its
// sets differ. The opaque sets' sections whose triangles pair draw
// indexed, the rest pulled, the masked set's all; the large grid's last
// section is its lone triangle.
#[test]
fn a_gpu_built_cascade_draws_the_depth_its_cpu_built_casters_draw() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    scene.geometry.limit_positions(SLAB_BYTES);
    for (index, x) in [-15., -5., 5., 15.].into_iter().enumerate() {
        let model = scene
            .add_asset(&device, &queue, terrain(index as u32))
            .unwrap()
            .model;
        let mirror = if index == 2 { -1. } else { 1. };
        let pose = Mat4::from_translation(Vec3::new(x, 0., 0.))
            * Mat4::from_scale(Vec3::new(mirror, 1., 1.))
            * Mat4::from_rotation_x(0.3 * index as f32);
        let state = InstanceState {
            model,
            pose,
            visible: true,
            capture_visible: true,
        };
        scene
            .add_instance(&device, &queue, state, Mobility::Static)
            .unwrap();
    }
    assert_eq!(
        scene.geometry.positions_slabs(),
        2,
        "the models fill two slabs"
    );
    scene.begin_frame(&device, &queue);

    // A light shining straight down onto all four, the cascade's x across
    // 40 m and depth across 20 m.
    let light = camera::rh::view::look_at_mat4(Vec3::new(0., 10., 0.), Vec3::ZERO, Vec3::NEG_Z);
    let cascade = camera::rh::proj::directx::orthographic(-20., 20., -6., 6., 20., 0.) * light;
    let mask = u32::MAX;
    let mut views = FrameViews::new(&device);
    // The cull stage encodes the camera's list with the cascades': a camera
    // over the same ground, whose list nothing here draws.
    let camera = ViewData::camera(ViewUniform {
        view: light.to_cols_array_2d(),
        projection: crate::perspective(1., 1., 0.1).to_cols_array_2d(),
        ..ViewUniform::zeroed()
    });
    views.camera.list.prepare(
        &device,
        &queue,
        &scene,
        camera_cull(&camera, [TEXELS; 2], mask, true),
        false,
        None,
    );
    crate::stages::prepare::set_cascades(
        (&device, &queue),
        &scene,
        &mut views,
        mask,
        std::iter::once(cascade),
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    Cull::new(&device).encode(
        (&device, &crate::view::compile::Compiler::new(&device)),
        &mut encoder,
        &scene,
        &views,
        None,
    );
    queue.submit([encoder.finish()]);

    let tier = crate::shading::bind::BindingTier::of(&device.limits());
    let mut pipelines = GeometryPipelines::new(
        &device,
        &crate::view::compile::Compiler::new(&device),
        &crate::shading::bind::lit(&device, tier),
        [
            &crate::shading::bind::shadow(&device),
            &crate::shading::bind::scene(&device),
            &crate::shading::bind::blended(&device, tier),
            &crate::shading::bind::shadow_mask(&device),
            &crate::shading::bind::contact_shadow(&device),
            &crate::shading::bind::caster_positions(&device),
        ],
    );
    pipelines.specialise(LayerConstants::ALL, &scene);
    let frame = crate::scene::buffer(
        &device,
        "frame",
        bytemuck::bytes_of(&FrameUniform::zeroed()),
        wgpu::BufferUsages::UNIFORM,
    );
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("cascade"),
        layout: &crate::shading::bind::shadow(&device),
        entries: &crate::shading::bind::uniforms(&views.cascades[0].buffer, &frame),
    });
    let depth = |draw: &mut dyn FnMut(&mut wgpu::RenderPass<'_>)| -> Vec<f32> {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cascade"),
            size: wgpu::Extent3d {
                width: TEXELS,
                height: TEXELS,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cascade"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &group, &[]);
            draw(&mut pass);
        }
        queue.submit([encoder.finish()]);
        bytemuck::cast_slice(&test_support::read(&device, &queue, &texture, 4)).to_vec()
    };
    let gpu_built = depth(&mut |pass| {
        views.cascades[0].list.draw(
            &scene,
            &mut pipelines,
            pass,
            GeometryPass::DirectionalShadow,
        );
    });
    let mut captured = DrawList::default();
    let mut instances = DrawInstances::default();
    captured.build(
        &mut instances,
        &scene,
        &ViewData::shadow_cascade(cascade),
        Some(mask),
        Population::CaptureShadow(crate::view::population::Casters::Static),
    );
    instances.upload(&device, &queue);
    let cpu_built = depth(&mut |pass| {
        captured.draw(
            &scene,
            &mut pipelines,
            &instances,
            pass,
            GeometryPass::CaptureShadow,
        );
    });
    let covered = cpu_built.iter().filter(|&&depth| depth > 0.).count();
    assert!(
        covered > (TEXELS * TEXELS) as usize / 4,
        "the casters cover the cascade: {covered} texels"
    );
    let differing = gpu_built
        .iter()
        .zip(&cpu_built)
        .filter(|(gpu, cpu)| gpu.to_bits() != cpu.to_bits())
        .count();
    assert_eq!(
        differing, 0,
        "texels where the GPU-built cascade's depth differs from the CPU-built casters'"
    );
    let ([pulled, paired], _) =
        crate::view::draw_list::gpu::read_early(&views.cascades[0].list, &device, &queue, &scene);
    assert!(
        !pulled.is_empty() && !paired.is_empty(),
        "the cascade drew sections of both kinds"
    );
}

/// Renders one directional shadow cascade through both `GpuList`
/// (`GeometryPass::DirectionalShadow`) and CPU-built `DrawList`
/// (`GeometryPass::CaptureShadow`), returning `(gpu_depth, cpu_depth)`.
fn render_cascade_pair(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut Scene,
    cascade: Mat4,
    light: Mat4,
) -> (Vec<f32>, Vec<f32>) {
    scene.begin_frame(device, queue);
    let mask = u32::MAX;
    let compiler = crate::view::compile::Compiler::new(device);
    let mut views = FrameViews::new(device);
    let camera = ViewData::camera(ViewUniform {
        view: light.to_cols_array_2d(),
        projection: crate::perspective(1., 1., 0.1).to_cols_array_2d(),
        ..ViewUniform::zeroed()
    });
    views.camera.list.prepare(
        device,
        queue,
        scene,
        camera_cull(&camera, [TEXELS; 2], mask, true),
        false,
        None,
    );
    crate::stages::prepare::set_cascades(
        (device, queue),
        scene,
        &mut views,
        mask,
        std::iter::once(cascade),
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    crate::stages::deform::Deform::new(device).dispatch(
        (device, &compiler),
        queue,
        &mut encoder,
        scene,
        None,
    );
    Cull::new(device).encode((device, &compiler), &mut encoder, scene, &views, None);
    queue.submit([encoder.finish()]);

    let tier = crate::shading::bind::BindingTier::of(&device.limits());
    let mut pipelines = GeometryPipelines::new(
        device,
        &compiler,
        &crate::shading::bind::lit(device, tier),
        [
            &crate::shading::bind::shadow(device),
            &crate::shading::bind::scene(device),
            &crate::shading::bind::blended(device, tier),
            &crate::shading::bind::shadow_mask(device),
            &crate::shading::bind::contact_shadow(device),
            &crate::shading::bind::caster_positions(device),
        ],
    );
    pipelines.specialise(LayerConstants::ALL, scene);
    let frame = crate::scene::buffer(
        device,
        "frame",
        bytemuck::bytes_of(&FrameUniform::zeroed()),
        wgpu::BufferUsages::UNIFORM,
    );
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("cascade"),
        layout: &crate::shading::bind::shadow(device),
        entries: &crate::shading::bind::uniforms(&views.cascades[0].buffer, &frame),
    });
    let depth = |draw: &mut dyn FnMut(&mut wgpu::RenderPass<'_>)| -> Vec<f32> {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cascade"),
            size: wgpu::Extent3d {
                width: TEXELS,
                height: TEXELS,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cascade"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &group, &[]);
            draw(&mut pass);
        }
        queue.submit([encoder.finish()]);
        bytemuck::cast_slice(&test_support::read(device, queue, &texture, 4)).to_vec()
    };
    let mut issued = 0;
    let gpu_built = depth(&mut |pass| {
        issued = views.cascades[0].list.draw(
            scene,
            &mut pipelines,
            pass,
            GeometryPass::DirectionalShadow,
        );
    });
    assert_eq!(
        issued,
        views.cascades[0].list.draws(),
        "cascade draws() matches issued draws"
    );
    let mut captured = DrawList::default();
    let mut instances = DrawInstances::default();
    captured.build(
        &mut instances,
        scene,
        &ViewData::shadow_cascade(cascade),
        Some(mask),
        Population::CaptureShadow(crate::view::population::Casters::All),
    );
    instances.upload(device, queue);
    let cpu_built = depth(&mut |pass| {
        captured.draw(
            scene,
            &mut pipelines,
            &instances,
            pass,
            GeometryPass::CaptureShadow,
        );
    });
    (gpu_built, cpu_built)
}

// Plausible defects: moving cascade frustum or moving/deforming instances
// using stale instance uploads, wrong deformed vertex buffer slice/base_vertex,
// or cluster culling dropping visible moving or morphed casters. The oracle
// is CPU-built CaptureShadow at each frame step: depth agrees texel for texel.
#[test]
fn moving_cascade_and_moving_and_deforming_casters_match_cpu_built_depth() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    // Static background grid.
    let static_model = scene.add_asset(&device, &queue, terrain(10)).unwrap().model;
    scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                model: static_model,
                pose: Mat4::IDENTITY,
                visible: true,
                capture_visible: true,
            },
            Mobility::Static,
        )
        .unwrap();
    // Moving opaque cube.
    let moving_model = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap()
        .model;
    let moving_inst = scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                model: moving_model,
                pose: Mat4::from_translation(Vec3::new(-3., 3., 0.)),
                visible: true,
                capture_visible: true,
            },
            Mobility::Moving,
        )
        .unwrap();
    // Deforming (morphed) mesh whose morph target shifts it +2 m in Y and X.
    let mut morphed = test_support::cube();
    let deltas = vec![
        crate::deformation::MorphDelta {
            position: [2., 2., 0.],
            normal: [0.; 3],
            tangent: [0.; 3],
        };
        morphed.meshes[0].vertices.len()
    ];
    morphed.meshes[0].deformation.morph_targets =
        vec![crate::deformation::MorphTarget { deltas, weight: 0 }];
    let morph_model = scene.add_asset(&device, &queue, morphed).unwrap().model;
    let morph_inst = scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                model: morph_model,
                pose: Mat4::from_translation(Vec3::new(2., 2., 1.)),
                visible: true,
                capture_visible: true,
            },
            Mobility::Moving,
        )
        .unwrap();
    scene
        .set_instance_deformation(&queue, morph_inst, &[], &[0.75])
        .unwrap();

    // Step both the cascade frustum (moving camera) and the moving instance.
    for step in 0..3 {
        let shift = step as f32 * 2.5 - 2.5;
        scene
            .set_instance(
                &queue,
                moving_inst,
                InstanceState {
                    model: moving_model,
                    pose: Mat4::from_translation(Vec3::new(-3. + shift, 3., 0.5 * step as f32)),
                    visible: true,
                    capture_visible: true,
                },
            )
            .unwrap();
        let light = camera::rh::view::look_at_mat4(
            Vec3::new(shift, 10., 0.),
            Vec3::new(shift, 0., 0.),
            Vec3::NEG_Z,
        );
        let cascade = camera::rh::proj::directx::orthographic(-8., 8., -8., 8., 20., 0.) * light;
        let (gpu_built, cpu_built) =
            render_cascade_pair(&device, &queue, &mut scene, cascade, light);
        let covered = cpu_built.iter().filter(|&&d| d > 0.).count();
        assert!(covered > 100, "step {step}: casters cover cascade");
        let differing = gpu_built
            .iter()
            .zip(&cpu_built)
            .filter(|(g, c)| g.to_bits() != c.to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "step {step}: moving/deforming cascade depth differs from CPU oracle"
        );
    }
}

// Plausible defects: without DEPTH_CLIP_CONTROL, MaskedUnclippedCaster or
// shadow_unclipped_vs failing to clamp depth above 1.0 or corrupting alpha
// cutout. The oracle is CPU-built CaptureShadow on the same !DEPTH_CLIP_CONTROL
// device, plus verifying casters behind the near plane write depth 1.0.
#[test]
fn unclipped_depth_emulation_without_depth_clip_control_matches_cpu_built_depth() {
    let Some(adapter) = test_support::adapter() else {
        return;
    };
    let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("no depth clip control"),
        required_features: wgpu::Features::empty(),
        required_limits: crate::graphics_device::limits(&adapter),
        ..Default::default()
    })) else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    // Opaque and masked indexed casters and a cube the GPU-built list draws,
    // placed at y = 14 (4 m behind the cascade's near plane at y = 10,
    // toward the light at y = 10 -> z > 1 in reversed-Z).
    for (asset, at) in [
        (patch(0, false), Vec3::new(-1.5, 14., 0.)),
        (patch(1, true), Vec3::new(1.5, 14., 0.)),
        (test_support::cube(), Vec3::new(0., 14., -2.5)),
    ] {
        let model = scene.add_asset(&device, &queue, asset).unwrap().model;
        scene
            .add_instance(
                &device,
                &queue,
                InstanceState {
                    model,
                    pose: Mat4::from_translation(at),
                    visible: true,
                    capture_visible: true,
                },
                Mobility::Static,
            )
            .unwrap();
    }
    let light = camera::rh::view::look_at_mat4(Vec3::new(0., 10., 0.), Vec3::ZERO, Vec3::NEG_Z);
    let cascade = camera::rh::proj::directx::orthographic(-5., 5., -5., 5., 20., 0.) * light;
    let (gpu_built, cpu_built) = render_cascade_pair(&device, &queue, &mut scene, cascade, light);
    let clamped = gpu_built
        .iter()
        .filter(|&&d| (d - 1.0).abs() < 1e-6)
        .count();
    assert!(
        clamped > 50,
        "casters behind the near plane clamp to depth 1.0 ({clamped} texels)"
    );
    let differing = gpu_built
        .iter()
        .zip(&cpu_built)
        .filter(|(g, c)| g.to_bits() != c.to_bits())
        .count();
    assert_eq!(
        differing, 0,
        "unclipped-depth cascade differs from CPU oracle"
    );
}

// Plausible defects: a cascade's cull leaving an indexed caster that its
// indexed list then does not draw (an instance missing from the scene's
// index of them, or a cap on the instances the list walks, as the 64 the
// list once had), or the list's plain opaque, masked or mirrored casters
// diverging in depth from the CPU-built ones. Past 64 static instances,
// cubes of one section stay on the GPU-built list while the patches are
// indexed casters. The oracle is CPU-built CaptureShadow: depth agrees
// texel for texel.
#[test]
fn a_cascade_of_many_instances_draws_its_indexed_casters_as_cpu_built_casters_draw() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let cube_model = scene
        .add_asset(&device, &queue, test_support::cube())
        .unwrap()
        .model;
    let opaque_model = scene
        .add_asset(&device, &queue, patch(0, false))
        .unwrap()
        .model;
    let masked_model = scene
        .add_asset(&device, &queue, patch(1, true))
        .unwrap()
        .model;
    // 72 instances: cubes and opaque and masked patches, some mirrored.
    for i in 0..72 {
        let row = (i / 9) as f32 - 3.5;
        let col = (i % 9) as f32 - 4.0;
        let mirror = if i % 5 == 0 { -1. } else { 1. };
        let model = [cube_model, opaque_model, masked_model][i % 3];
        scene
            .add_instance(
                &device,
                &queue,
                InstanceState {
                    model,
                    pose: Mat4::from_translation(Vec3::new(
                        col * 1.6,
                        (i % 4) as f32 * 0.4,
                        row * 1.6,
                    )) * Mat4::from_scale(Vec3::new(mirror * 0.5, 0.5, 0.5)),
                    visible: true,
                    capture_visible: true,
                },
                Mobility::Static,
            )
            .unwrap();
    }
    let light = camera::rh::view::look_at_mat4(Vec3::new(0., 12., 0.), Vec3::ZERO, Vec3::NEG_Z);
    let cascade = camera::rh::proj::directx::orthographic(-9., 9., -9., 9., 24., 0.) * light;
    let (gpu_built, cpu_built) = render_cascade_pair(&device, &queue, &mut scene, cascade, light);
    let mut check_views = FrameViews::new(&device);
    crate::stages::prepare::set_cascades(
        (&device, &queue),
        &scene,
        &mut check_views,
        u32::MAX,
        std::iter::once(cascade),
    );
    // 48 indexed patch instances coalesce into 3 instanced indexed draws
    // (unmirrored opaque, mirrored opaque, double-sided masked), plus 4
    // GPU-built draws for the unmirrored and mirrored cube sets (pulled + paired).
    assert_eq!(
        check_views.cascades[0].list.draws(),
        7,
        "48 indexed patch instances coalesce into 3 instanced draws + 4 cube draws"
    );
    let covered = cpu_built.iter().filter(|&&d| d > 0.).count();
    assert!(covered > 1000, "72 instances cover the cascade ({covered})");
    let differing = gpu_built
        .iter()
        .zip(&cpu_built)
        .filter(|(g, c)| g.to_bits() != c.to_bits())
        .count();
    assert_eq!(
        differing, 0,
        "a cascade of many instances differs from CPU oracle"
    );
}

// Plausible defects: plain-caster !caster_has_shader fast path accidentally
// skipping material_vertex on custom-shader materials, or the indexed list's
// cluster culling omitting displacement_bound growth.
#[test]
fn custom_material_vertex_shader_casters_match_cpu_built_depth() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let shader = test_support::add_test_shader(&mut scene);
    let params = test_support::TestShaderParams {
        direction: [-1., 0., 0.],
        lift: 5.0,
        ..Default::default()
    };
    let opaque_ids = scene.add_asset(&device, &queue, patch(0, false)).unwrap();
    let masked_ids = scene.add_asset(&device, &queue, patch(1, true)).unwrap();
    for mat in [opaque_ids.materials[0], masked_ids.materials[0]] {
        test_support::set_shader(&mut scene, &queue, mat, (shader, 6.0));
        test_support::set_test_params(&mut scene, &queue, mat, params);
    }
    // Place both outside the cascade's +X edge at rest (x = 6.5, cascade edge = 4.0);
    // the vertex shader moves them -5 m into x = 1.5, well inside the cascade.
    for (model, z) in [(opaque_ids.model, -1.5), (masked_ids.model, 1.5)] {
        scene
            .add_instance(
                &device,
                &queue,
                InstanceState {
                    model,
                    pose: Mat4::from_translation(Vec3::new(6.5, 2.0, z)),
                    visible: true,
                    capture_visible: true,
                },
                Mobility::Static,
            )
            .unwrap();
    }
    let light = camera::rh::view::look_at_mat4(Vec3::new(0., 10., 0.), Vec3::ZERO, Vec3::NEG_Z);
    let cascade = camera::rh::proj::directx::orthographic(-4., 4., -4., 4., 20., 0.) * light;
    let (gpu_built, cpu_built) = render_cascade_pair(&device, &queue, &mut scene, cascade, light);
    let covered = cpu_built.iter().filter(|&&d| d > 0.).count();
    assert!(
        covered > 100,
        "displaced custom-shader casters enter the cascade ({covered})"
    );
    let differing = gpu_built
        .iter()
        .zip(&cpu_built)
        .filter(|(g, c)| g.to_bits() != c.to_bits())
        .count();
    assert_eq!(
        differing, 0,
        "custom-shader cascade differs from CPU oracle"
    );
}
