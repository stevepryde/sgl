//! Shared GPU readback and caller-generated geometry for renderer fixtures.
pub(crate) fn read(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    bpp: u32,
) -> Vec<u8> {
    let size = texture.size();
    let row = (size.width * bpp).div_ceil(256) * 256;
    // A 3D texture's slices, and a 2D array's layers, follow one another.
    let slices = match texture.dimension() {
        wgpu::TextureDimension::D1 => 1,
        _ => size.depth_or_array_layers,
    };
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("frame evidence"),
        size: u64::from(row * size.height * slices),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(size.height),
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buffer.map_async(wgpu::MapMode::Read, .., move |r| {
        tx.send(r).unwrap();
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let mapped = buffer.get_mapped_range(..).unwrap();
    let mut pixels = Vec::new();
    for line in mapped.chunks(row as usize) {
        pixels.extend_from_slice(&line[..(size.width * bpp) as usize]);
    }
    pixels
}
/// The texels of `source`, `size` texels of a float format that a pass may
/// sample but nothing can copy from, as a compute pass loads them: linear
/// f32, rows from the top.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn read_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    source: &wgpu::TextureView,
    size: [u32; 2],
) -> Vec<[f32; 4]> {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("view readback"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> pixels: array<vec4<f32>>;
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) id:vec3<u32>) {
 let size=textureDimensions(source); if any(id.xy>=size) {return;}
 pixels[id.y*size.x+id.x]=textureLoad(source,vec2<i32>(id.xy),0);
}"#
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(size[0] * size[1] * 16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(source),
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
        pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
    }
    queue.submit([encoder.finish()]);
    bytemuck::cast_slice(&read_words(device, queue, &buffer)).to_vec()
}

/// The words of `buffer`, which can be copied from.
pub(crate) fn read_words(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
) -> Vec<u32> {
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("buffer readback"),
        size: buffer.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, buffer.size());
    queue.submit([encoder.finish()]);
    readback.map_async(wgpu::MapMode::Read, .., |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    bytemuck::cast_slice(&readback.get_mapped_range(..).unwrap()).to_vec()
}

/// A unit vector's octahedral coordinates (Cigolle et al. 2014, "A Survey of
/// Efficient Representations for Independent Unit Vectors", section 3.1),
/// signed, as the G-buffer stores normals.
pub(crate) fn octahedral(v: glam::Vec3) -> [f32; 2] {
    let n = v / v.abs().element_sum();
    if n.z >= 0. {
        [n.x, n.y]
    } else {
        [
            (1. - n.y.abs()) * n.x.signum(),
            (1. - n.x.abs()) * n.y.signum(),
        ]
    }
}

/// Runs `observation` in compute under the frame's ray-hit lit group 0 and
/// the scene's group 1, and reads back its `words` vec4 outputs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn observe_ray_hits(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut crate::TestRenderer,
    scene: &mut crate::Scene,
    input: &crate::FrameInput,
    settings: &crate::settings::Settings,
    observation: &str,
    outputs: usize,
) -> Vec<[f32; 4]> {
    let maps = crate::shading::bind::ray_maps::layout(device);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ray hit observation"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                "{}\n{}",
                crate::shading::lit_compute_with_maps(maps.is_some()),
                observation
            )
            .into(),
        ),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[
                    Some(renderer.test_lit_layout()),
                    Some(scene.scene_layout()),
                    maps.as_ref(),
                    Some(&layout),
                ],
                immediate_size: 0,
            }),
        ),
        module: &shader,
        entry_point: Some("observe"),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &[(
                "ray_toon_enabled",
                f64::from(scene.materials.counts.holds_toon()),
            )],
            ..Default::default()
        },
        cache: None,
    });
    let bytes = (outputs * 16) as u64;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: output.as_entire_binding(),
        }],
    });
    renderer.prepare_test_frame(device, queue, scene, input, settings);
    scene.update_rays(queue, input.visibility_mask, false);
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, renderer.test_ray_hit_lit(), &[]);
        pass.set_bind_group(1, &scene.scene_group, &[]);
        if let Some(maps) = scene.materials.ray_maps() {
            pass.set_bind_group(2, maps, &[]);
        }
        pass.set_bind_group(3, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    queue.submit([encoder.finish()]);
    scene.finish_open_frame();
    let words = read_words(device, queue, &output);
    bytemuck::cast_slice::<u32, [f32; 4]>(&words).to_vec()
}

/// Runs `observation`, WGSL after the surface library that reads its cases
/// at group 0 binding 3 and writes its `outputs` vectors at binding 4, from
/// its entry point `observe` over `workgroups` workgroups, under lit group
/// 0's `scene` lights, lookup tables and environment sampler, a zeroed frame
/// and no shadows, and reads the vectors back.
pub(crate) fn observe_surface(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &crate::Scene,
    cases: &[u8],
    observation: &str,
    workgroups: u32,
    outputs: usize,
) -> Vec<[f32; 4]> {
    use crate::shading::bind::group0;
    let source = format!(
        "{}\n{}",
        crate::shading::compose(&[
            &crate::shading::BIND_LIT,
            &crate::shading::SURFACE,
            &crate::shading::SHADOW_MASK_NONE,
            &crate::shading::CONTACT_SHADOW_NONE,
        ]),
        observation
    );
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("surface observations"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let storage = |read_only| wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let array = |sample_type| wgpu::BindingType::Texture {
        sample_type,
        view_dimension: wgpu::TextureViewDimension::D2Array,
        multisampled: false,
    };
    // Every binding an observation may read, whether or not it does.
    let entries = [
        (3, storage(true)),
        (4, storage(false)),
        (group0::LIGHTS, storage(true)),
        (group0::LOCAL_SHADOWS, storage(true)),
        (
            group0::FRAME,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        ),
        (
            group0::LOOKUP_TABLES,
            array(wgpu::TextureSampleType::Float { filterable: true }),
        ),
        (
            group0::ENVIRONMENT_SAMPLER,
            wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        ),
        (
            group0::LOCAL_SHADOW_ATLAS,
            array(wgpu::TextureSampleType::Depth),
        ),
        (
            group0::SHADOW_SAMPLER,
            wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
        ),
        (
            group0::DECAL_ATLAS,
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
        ),
        (
            group0::DECAL_SAMPLER,
            wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        ),
    ];
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("surface observations"),
        entries: &entries.map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        }),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            }),
        ),
        module: &shader,
        entry_point: Some("observe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let input = crate::scene::buffer(device, "observed cases", cases, wgpu::BufferUsages::STORAGE);
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (outputs * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let shadows = crate::scene::buffer(
        device,
        "no local shadows",
        bytemuck::bytes_of(&crate::shading::lights::LocalShadowRecord::NONE),
        wgpu::BufferUsages::STORAGE,
    );
    let frame = crate::scene::buffer(
        device,
        "zero frame",
        bytemuck::bytes_of(
            &<crate::shading::uniforms::FrameUniform as bytemuck::Zeroable>::zeroed(),
        ),
        wgpu::BufferUsages::UNIFORM,
    );
    let atlas = device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
    let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        compare: Some(wgpu::CompareFunction::GreaterEqual),
        ..Default::default()
    });
    let resources = [
        input.as_entire_binding(),
        output.as_entire_binding(),
        scene.lights.buffer().as_entire_binding(),
        shadows.as_entire_binding(),
        frame.as_entire_binding(),
        wgpu::BindingResource::TextureView(&scene.lookup_tables),
        wgpu::BindingResource::Sampler(&scene.environments.sampler),
        wgpu::BindingResource::TextureView(&atlas),
        wgpu::BindingResource::Sampler(&shadow_sampler),
        wgpu::BindingResource::TextureView(&scene.decals.atlas.view),
        wgpu::BindingResource::Sampler(&scene.decals.sampler),
    ];
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &entries
            .iter()
            .zip(resources)
            .map(|(&(binding, _), resource)| wgpu::BindGroupEntry { binding, resource })
            .collect::<Vec<_>>(),
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    queue.submit([encoder.finish()]);
    bytemuck::cast_slice::<u32, [f32; 4]>(&read_words(device, queue, &output)).to_vec()
}

/// The words of `buffer`, a storage buffer that cannot be copied from, as
/// a compute pass reads them.
pub(crate) fn storage_words(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
) -> Vec<u32> {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("storage readback"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
@group(0) @binding(0) var<storage,read> source:array<u32>;
@group(0) @binding(1) var<storage,read_write> copy:array<u32>;
@compute @workgroup_size(64) fn copy_words(@builtin(global_invocation_id) id:vec3<u32>) {
 let index=id.x+id.y*65535u*64u;
 if index<arrayLength(&source) {
  copy[index]=source[index];
 }
}
"#
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("storage readback"),
        layout: None,
        module: &module,
        entry_point: Some("copy_words"),
        compilation_options: Default::default(),
        cache: None,
    });
    let copy = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("storage readback"),
        size: buffer.size(),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: copy.as_entire_binding(),
            },
        ],
    });
    let words = (buffer.size() / 4) as u32;
    let groups = words.div_ceil(64);
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups.min(65535), groups.div_ceil(65535), 1);
    }
    queue.submit([encoder.finish()]);
    read_words(device, queue, &copy)
}

#[path = "../tests/fixtures/ktx2_writer.rs"]
mod ktx2_writer;
pub(crate) use ktx2_writer::{bc7_mode_6, ktx2};

/// Level `mip` of `texture`, read back tightly packed.
pub(crate) fn read_mip(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    mip: u32,
) -> Vec<u8> {
    let size = texture
        .size()
        .mip_level_size(mip, wgpu::TextureDimension::D2);
    let bpp = texture.format().block_copy_size(None).unwrap();
    let row = (size.width * bpp).div_ceil(256) * 256;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mip readback"),
        size: u64::from(row * size.height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: mip,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(size.height),
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);
    buffer.map_async(wgpu::MapMode::Read, .., |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = buffer.get_mapped_range(..).unwrap();
    mapped
        .chunks(row as usize)
        .flat_map(|line| &line[..(size.width * bpp) as usize])
        .copied()
        .collect()
}

/// Binary16 of a finite `value` of magnitude below 65536, truncated, with
/// its sign; values below binary16's normal range become zero, +infinity is
/// binary16's +infinity (0x7c00), which an upload stores as it is on every
/// backend, and NaN is a binary16 quiet NaN (0x7e00).
pub(crate) fn to_half(value: f32) -> u16 {
    if value == f32::INFINITY {
        return 0x7c00;
    }
    if value.is_nan() {
        return 0x7e00;
    }
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    if exponent <= 0 {
        return sign;
    }
    sign | ((exponent as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
}

/// A sampled RGBA16F texture of `size` holding `texels`, rows top to bottom.
pub(crate) fn hdr_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: [u32; 2],
    texels: &[[f32; 4]],
) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("fixture HDR input"),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: crate::shading::gbuffer::COLOR,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let halves: Vec<u16> = texels.iter().flatten().map(|&v| to_half(v)).collect();
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(&halves),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size[0] * 8),
            rows_per_image: Some(size[1]),
        },
        texture.size(),
    );
    texture.create_view(&Default::default())
}

/// A sampled depth texture of `size` holding `depths`, rows top to bottom,
/// as a depth pass leaves one: drawn, since no copy writes `Depth32Float`.
pub(crate) fn depth_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: [u32; 2],
    depths: &[f32],
) -> wgpu::TextureView {
    let extent = wgpu::Extent3d {
        width: size[0],
        height: size[1],
        depth_or_array_layers: 1,
    };
    let texture = |format, usage| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fixture depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };
    let source = texture(
        wgpu::TextureFormat::R32Float,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    queue.write_texture(
        source.as_image_copy(),
        bytemuck::cast_slice(depths),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size[0] * 4),
            rows_per_image: Some(size[1]),
        },
        extent,
    );
    let depth = texture(
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
    )
    .create_view(&Default::default());
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fixture depth"),
        source: wgpu::ShaderSource::Wgsl(
            r"
@group(0) @binding(0) var source: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
 return vec4(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0., 1.);
}
@fragment fn fs(@builtin(position) p: vec4<f32>) -> @builtin(frag_depth) f32 {
 return textureLoad(source, vec2<i32>(p.xy), 0).x;
}"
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
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[],
        }),
        multiview_mask: None,
        cache: None,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&source.create_view(&Default::default())),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fixture depth"),
            color_attachments: &[],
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
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
    queue.submit([encoder.finish()]);
    depth
}

/// GTAO's multi-bounce of `visibility` between surfaces of grey `albedo`,
/// the cubic fit Jimenez et al. publish ("Practical Real-Time Strategies
/// for Accurate Indirect Occlusion", 2016, section 5), which occluded
/// diffuse light takes (D-110): never less than the visibility, nor more
/// than 1, and the visibility itself where nothing is hidden.
pub(crate) fn multi_bounce(visibility: f32, albedo: f32) -> f32 {
    if visibility >= 1. {
        return 1.;
    }
    let (v, albedo) = (f64::from(visibility), f64::from(albedo));
    let a = 2.0404 * albedo - 0.3324;
    let b = -4.7951 * albedo + 0.6417;
    let c = 2.7552 * albedo + 0.6903;
    (((v * a + b) * v + c) * v).clamp(v, 1.) as f32
}

pub(crate) fn half(bytes: &[u8]) -> f32 {
    let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = ((bits >> 10) & 31) as i32;
    let fraction = (bits & 1023) as f32;
    sign * if exponent == 0 {
        fraction * 2f32.powi(-24)
    } else if exponent == 31 {
        if fraction == 0. {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1. + fraction / 1024.) * 2f32.powi(exponent - 15)
    }
}

/// Unit cube geometry owned by tests, independent of any consuming game's asset.
pub(crate) fn cube() -> crate::asset::Asset {
    use crate::asset::{Asset, CpuMesh, Material, Vertex};
    use glam::Vec3;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for (axis, u, v) in [
        (Vec3::X, Vec3::Y, Vec3::Z),
        (Vec3::Y, Vec3::Z, Vec3::X),
        (Vec3::Z, Vec3::X, Vec3::Y),
    ] {
        for sign in [-1., 1.] {
            let start = vertices.len() as u32;
            for (x, y) in [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)] {
                vertices.push(Vertex {
                    uv1: [0.0; 2],
                    tangent: [0.0; 4],
                    position: (axis * sign * 0.5 + u * x * 0.5 + v * y * sign * 0.5).to_array(),
                    normal: (axis * sign).to_array(),
                    uv: [(x + 1.) * 0.5, (y + 1.) * 0.5],
                    color: [1.; 4],
                });
            }
            indices.extend([0, 1, 2, 0, 2, 3].map(|index| start + index));
        }
    }
    Asset {
        meshes: vec![CpuMesh {
            vertices,
            indices,
            material: 0,
            deformation: Default::default(),
        }],
        materials: vec![Material {
            anisotropy_strength: 0.0,
            anisotropy_rotation: 0.0,
            anisotropy_texture: None,
            name: "fixture material".into(),
            visibility_group: 0,
            casts_directional_shadow: true,
            base: [0.78, 0.82, 0.85, 1.],
            emissive: [0.; 3],
            metallic: 0.55,
            roughness: 0.35,
            ior: 1.5,
            specular: 1.,
            specular_color: [1.; 3],
            specular_texture: None,
            specular_color_texture: None,
            clearcoat: 0.,
            coat_roughness: 0.,
            clearcoat_texture: None,
            coat_roughness_texture: None,
            coat_normal_texture: None,
            coat_normal_scale: 1.,
            iridescence: 0.,
            iridescence_ior: 1.3,
            iridescence_thickness: [100., 400.],
            iridescence_texture: None,
            iridescence_thickness_texture: None,
            sheen_color: [0.; 3],
            sheen_roughness: 0.,
            sheen_color_texture: None,
            sheen_roughness_texture: None,
            diffuse_transmission: 0.,
            diffuse_transmission_color: [1.; 3],
            diffuse_transmission_texture: None,
            diffuse_transmission_color_texture: None,
            base_texture: None,
            mr_texture: None,
            occlusion_texture: None,
            occlusion_strength: 1.,
            emissive_texture: None,
            normal_texture: None,
            normal_scale: 1.,
            normal_layers: None,
            detail_image: None,
            micro_detail: None,
            wetness: None,
            bump_texture: None,
            bump_scale: 0.,
            transmission: 0.,
            transmission_texture: None,
            thickness: 0.,
            thickness_texture: None,
            attenuation_distance: f32::INFINITY,
            attenuation_color: [1.; 3],
            dispersion: 0.,
            double_sided: true,
            unlit: false,
            toon: None,
            outline: None,
            emits_into_gi: true,
            alpha: crate::AlphaMode::Opaque,
        }],
        images: vec![],
        rig: Default::default(),
        ignored: Vec::new(),
        lights: Default::default(),
        instanced: Vec::new(),
    }
}

/// A mesh of one leaf of camera culling's range hierarchy at each of
/// `centres`, in order (`scene::mesh_ranges`): a leaf's worth of small
/// triangles about each centre, so culling keeps or drops each leaf whole.
pub(crate) fn leaf_clusters(centres: &[glam::Vec3]) -> crate::asset::CpuMesh {
    use crate::asset::{CpuMesh, Vertex};
    let mut mesh = CpuMesh {
        vertices: Vec::new(),
        indices: Vec::new(),
        material: 0,
        deformation: Default::default(),
    };
    for centre in centres {
        for _ in 0..crate::scene::mesh_ranges::INDICES_PER_LEAF / 3 {
            for offset in [[-0.1, -0.1], [0.1, -0.1], [0., 0.1]] {
                mesh.indices.push(mesh.vertices.len() as u32);
                mesh.vertices.push(Vertex {
                    uv1: [0.0; 2],
                    tangent: [1., 0., 0., 1.],
                    position: (*centre + glam::Vec3::new(offset[0], offset[1], 0.)).to_array(),
                    normal: [0., 0., 1.],
                    uv: [0.; 2],
                    color: [1.; 4],
                });
            }
        }
    }
    mesh
}

/// A white 16x16 base map cut out (alpha 0) over its left half, u < 0.5,
/// and opaque over its right half.
pub(crate) fn half_cut_out() -> image::RgbaImage {
    image::RgbaImage::from_fn(16, 16, |x, _| {
        image::Rgba([255, 255, 255, if x < 8 { 0 } else { 255 }])
    })
}

/// `asset` with its first material masked at `cutoff` over the base map
/// `half_cut_out`, which its meshes' UVs map.
pub(crate) fn masked(mut asset: crate::asset::Asset, cutoff: f32) -> crate::asset::Asset {
    asset.images = vec![crate::asset::Image::Rgba8(half_cut_out())];
    asset.materials[0].base_texture = Some(crate::asset::MaterialTexture::new(0));
    asset.materials[0].alpha = crate::AlphaMode::Mask { cutoff };
    asset
}

/// A uniform environment: a 4x2 panorama of `panorama` and a 336x64 PMREM
/// atlas (16-texel cube faces) whose RGBA16F texels repeat `rgba16`'s bytes.
pub(crate) fn environment(panorama: [u8; 4], rgba16: &[u8]) -> crate::environment::EnvironmentMap {
    crate::environment::EnvironmentMap {
        panorama: image::RgbaImage::from_pixel(4, 2, image::Rgba(panorama)),
        filtered: crate::environment::PmremAtlas {
            width: 336,
            height: 64,
            rgba16: rgba16.iter().copied().cycle().take(336 * 64 * 8).collect(),
        },
    }
}

/// `asset` added whole and placed at the identity pose as a static instance
/// every view shows.
pub(crate) fn add_static(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut crate::Scene,
    asset: crate::asset::Asset,
) -> (crate::AssetIds, crate::InstanceId) {
    let ids = scene.add_asset(device, queue, asset).unwrap();
    let instance = scene
        .add_instance(
            device,
            queue,
            crate::InstanceState {
                model: ids.model,
                pose: glam::Mat4::IDENTITY,
                visible: true,
                capture_visible: true,
            },
            crate::Mobility::Static,
        )
        .unwrap();
    (ids, instance)
}

/// A device with the renderer's limits and optional features, or `None`
/// after printing why. `SGL_REQUIRE_GPU` turns the skip into a failure.
pub(crate) fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    device_without(wgpu::Features::empty())
}

/// `device`, without `features` of the renderer's optional ones.
pub(crate) fn device_without(features: wgpu::Features) -> Option<(wgpu::Device, wgpu::Queue)> {
    device_choosing(|adapter| crate::graphics_device::features(adapter) - features)
}

/// `device`, with FSR's features where the adapter has them.
pub(crate) fn fsr_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    device_choosing(|adapter| {
        crate::graphics_device::features(adapter) | crate::graphics_device::fsr_features(adapter)
    })
}

/// `device`, with only the features of the FSR port's core resource set, as
/// a browser's device has: FSR runs on it without the SDK's storage formats,
/// texture atomics or subgroups.
pub(crate) fn fsr_core_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    device_choosing(|adapter| {
        (crate::graphics_device::features(adapter)
            - wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
            | (adapter.features() & sp_fidelity_wgpu::core_required_features())
    })
}

/// A device that traces rays in hardware, with the renderer's limits as
/// `limits` changes them and its optional features, or `None` after printing
/// that the adapter has no ray queries: a test then reports itself
/// unsupported, never passed.
#[allow(unsafe_code)]
pub(crate) fn ray_tracing_device(
    limits: impl FnOnce(wgpu::Limits) -> wgpu::Limits,
) -> Option<(wgpu::Device, wgpu::Queue)> {
    let adapter = adapter()?;
    let ray_tracing = crate::graphics_device::ray_tracing_features(&adapter);
    if ray_tracing.is_empty() {
        eprintln!("unsupported: the adapter has no hardware ray queries");
        return None;
    }
    Some(
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: (adapter.features() & wgpu::Features::TEXTURE_COMPRESSION_BC)
                | crate::graphics_device::features(&adapter)
                | ray_tracing,
            required_limits: limits(crate::graphics_device::limits(&adapter)),
            // SAFETY: the tests accept wgpu's experimental ray queries.
            experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
            ..Default::default()
        }))
        .unwrap(),
    )
}

/// A device with the renderer's limits and the optional features `features`
/// chooses for the adapter, or `None` after printing why.
pub(crate) fn device_choosing(
    features: impl FnOnce(&wgpu::Adapter) -> wgpu::Features,
) -> Option<(wgpu::Device, wgpu::Queue)> {
    let adapter = adapter()?;
    Some(
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: (adapter.features() & wgpu::Features::TEXTURE_COMPRESSION_BC)
                | features(&adapter),
            required_limits: crate::graphics_device::limits(&adapter),
            ..Default::default()
        }))
        .unwrap(),
    )
}

/// The default adapter, for a test that requests its own devices, or `None`
/// after printing why. `SGL_REQUIRE_GPU` turns the skip into a failure.
pub(crate) fn adapter() -> Option<wgpu::Adapter> {
    adapter_of(&wgpu::Instance::default())
}

/// `instance`'s default adapter, as `adapter` gives one.
pub(crate) fn adapter_of(instance: &wgpu::Instance) -> Option<wgpu::Adapter> {
    let required = std::env::var("SGL_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0");
    match pollster::block_on(instance.request_adapter(&Default::default())) {
        Ok(adapter) => Some(adapter),
        Err(error) => {
            assert!(
                !required,
                "GPU test cannot run but SGL_REQUIRE_GPU is set: {error}"
            );
            eprintln!("skipping GPU test: {error}");
            None
        }
    }
}

/// A device with the renderer's features and limits, with the instance
/// that made it, whose report counts what the device holds
/// (`wgpu::Instance::generate_report`).
pub(crate) fn counted_device() -> Option<(wgpu::Instance, wgpu::Device, wgpu::Queue)> {
    counted_device_choosing(|_, _| wgpu::Features::empty())
}

/// `counted_device`, with the optional features `choose` returns for the
/// adapter, which may also lower the limits.
#[allow(unsafe_code)]
pub(crate) fn counted_device_choosing(
    choose: impl FnOnce(&wgpu::Adapter, &mut wgpu::Limits) -> wgpu::Features,
) -> Option<(wgpu::Instance, wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::default();
    let adapter = adapter_of(&instance)?;
    let mut limits = crate::graphics_device::limits(&adapter);
    let optional = choose(&adapter, &mut limits);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: (adapter.features() & wgpu::Features::TEXTURE_COMPRESSION_BC)
            | crate::graphics_device::features(&adapter)
            | optional,
        required_limits: limits,
        experimental_features: if optional.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
            // SAFETY: the tests accept wgpu's experimental ray queries.
            unsafe { wgpu::ExperimentalFeatures::enabled() }
        } else {
            wgpu::ExperimentalFeatures::disabled()
        },
        ..Default::default()
    }))
    .unwrap();
    Some((instance, device, queue))
}

/// A game's shader for fixtures (`Scene::add_shader`): it moves every vertex
/// along its parameters' `direction` by their `lift`, plus `amplitude` times
/// the sine of `frequency` times the frame's time, plus the vertex's shader
/// data's x and the instance's; its surface function cuts out the fragments
/// at negative world x where `cutting` or the instance's data's z is
/// positive, and adds the scene depth behind the fragment, whether it is
/// available and the instance's data's y to its emission's red, green and
/// blue.
pub(crate) const TEST_SHADER: &str = r#"
struct ShaderParams {
 direction:vec3<f32>,
 lift:f32,
 amplitude:f32,
 frequency:f32,
 cutting:f32,
 unused:f32,
}
fn material_vertex(v:MaterialVertex,ctx:VertexContext,params:ShaderParams)->MaterialVertex {
 var out=v;
 let along=params.lift+params.amplitude*sin(params.frequency*ctx.time)+v.shader_data.x+ctx.instance.x;
 out.position+=params.direction*along;
 return out;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,params:ShaderParams)->MaterialSurface {
 var out=s;
 out.base_color.a=select(s.base_color.a,0.,(params.cutting>0. || ctx.instance.z>0.) && ctx.position.x<0.);
 out.emission=s.emission+vec3(scene_depth_behind(ctx),select(0.,1.,scene_depth_available()),ctx.instance.y);
 return out;
}
"#;

/// A game's HDR effect for fixtures (`Scene::add_hdr_effect`): Beer-Lambert
/// attenuation of each channel by its parameters' coefficient per metre
/// along the pixel's view ray to the surface, `color × exp(−σ d)`.
pub(crate) const TEST_EFFECT: &str = r#"
struct EffectParams {
 coefficient:vec3<f32>,
 unused:f32,
}
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
 return color*exp(-params.coefficient*ctx.distance);
}
"#;

/// `TEST_EFFECT` added to `scene` and applied with `coefficient`, the
/// frame value a fixture's input takes.
pub(crate) fn test_effect(scene: &mut crate::Scene, coefficient: [f32; 3]) -> crate::HdrEffect {
    let effect = scene
        .add_hdr_effect(crate::ShaderSource {
            wgsl: TEST_EFFECT.into(),
            label: "test effect".into(),
        })
        .unwrap();
    let [r, g, b] = coefficient;
    let block: [f32; 4] = [r, g, b, 0.];
    scene
        .hdr_effect(effect, bytemuck::cast_slice(&block))
        .unwrap()
}

/// A game's shader that reads its volume path, for fixtures: it moves every
/// vertex along its parameters' `direction` by their `lift`; its surface
/// function, through a helper of its own, writes its volume path's length,
/// its bound and whether the fragment is the material's front into its
/// emission's red, green and blue, and shows its front fragments where its
/// instance's data's x is positive and its back fragments where its y is,
/// the others hidden (alpha 0), so either side can be read alone.
pub(crate) const VOLUME_SHADER: &str = r#"
struct ShaderParams {
 direction:vec3<f32>,
 lift:f32,
}
fn material_vertex(v:MaterialVertex,ctx:VertexContext,params:ShaderParams)->MaterialVertex {
 var out=v;
 out.position+=params.direction*params.lift;
 return out;
}
fn volume_measured(ctx:SurfaceContext)->VolumePath {
 return scene_volume_path(ctx);
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,params:ShaderParams)->MaterialSurface {
 var out=s;
 let path=volume_measured(ctx);
 let shown=select(ctx.instance.y,ctx.instance.x,ctx.front)>0.;
 out.base_color=vec4(0.,0.,0.,select(0.,1.,shown));
 out.emission=vec3(path.length,f32(path.bound),select(0.,1.,ctx.front));
 return out;
}
"#;

/// `VOLUME_SHADER`'s `ShaderParams`, mirrored.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct VolumeShaderParams {
    pub direction: [f32; 3],
    pub lift: f32,
}

/// `TEST_SHADER`'s `ShaderParams`, mirrored.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct TestShaderParams {
    pub direction: [f32; 3],
    pub lift: f32,
    pub amplitude: f32,
    pub frequency: f32,
    pub cutting: f32,
    pub unused: f32,
}

pub(crate) fn field_buffers(
    device: &wgpu::Device,
    scene: &mut crate::Scene,
) -> [crate::ShaderResourceId; 2] {
    std::array::from_fn(|_| {
        scene
            .add_shader_resource(crate::ShaderResource::Buffer(device.create_buffer(
                &wgpu::BufferDescriptor {
                    label: Some("displacement"),
                    size: 16,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                },
            )))
            .unwrap()
    })
}

pub(crate) fn emission_field(
    device: &wgpu::Device,
    [width, height]: [u32; 2],
    scene: &mut crate::Scene,
) -> (crate::ShaderResourceId, wgpu::Texture) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test HDR emitter"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let id = scene
        .add_shader_resource(crate::ShaderResource::Texture2d(texture.clone()))
        .unwrap();
    (id, texture)
}

/// A vertex field shared by the compile and warm-frame fixtures. Alternate
/// registered allocations so both motion parities have to stay cached.
pub(crate) fn field_shader(
    device: &wgpu::Device,
    scene: &mut crate::Scene,
) -> (crate::ShaderId, [crate::ShaderResourceId; 2]) {
    let fields = field_buffers(device, scene);
    let shader = scene
        .add_shader(
            crate::ShaderSource {
                wgsl: TEST_SHADER.replace("let along=", "let along=shader_vertex_0(ctx,0u).x+"),
                label: "test field".into(),
            }
            .with_resources([fields[0]]),
        )
        .unwrap();
    (shader, fields)
}

/// `TEST_SHADER` added to `scene`.
pub(crate) fn add_test_shader(scene: &mut crate::Scene) -> crate::ShaderId {
    scene
        .add_shader(crate::ShaderSource {
            wgsl: TEST_SHADER.into(),
            label: "test shader".into(),
        })
        .unwrap_or_else(|error| panic!("{error}"))
}

/// Draws `material` through `shader`, whose vertices move at most `bound`,
/// as a game names a material's shader: `Scene::set_material`.
pub(crate) fn set_shader(
    scene: &mut crate::Scene,
    queue: &wgpu::Queue,
    material: crate::MaterialId,
    (shader, bound): (crate::ShaderId, f32),
) {
    let values = scene.material(material).unwrap();
    scene
        .set_material(
            queue,
            material,
            crate::SurfaceMaterial {
                shader: Some(crate::MaterialShader {
                    shader,
                    displacement_bound: bound,
                }),
                ..values
            },
        )
        .unwrap_or_else(|error| panic!("{error}"));
}

/// Sets `material`'s `TEST_SHADER` parameters.
pub(crate) fn set_test_params(
    scene: &mut crate::Scene,
    queue: &wgpu::Queue,
    material: crate::MaterialId,
    params: TestShaderParams,
) {
    scene
        .set_shader_parameters(queue, material, bytemuck::bytes_of(&params))
        .unwrap();
}

// The material sampler tests' oracle (renderer::sampler_tests,
// scene::rays::sampler_tests): a labelled image and the Vulkan
// specification's texel filtering over it.
use crate::asset::{Image, Sampler, TextureFilter, TextureWrap};

/// sRGB-encoded `byte` in linear light (IEC 61966-2-1).
pub(crate) fn linear(byte: u8) -> f32 {
    let c = f32::from(byte) / 255.;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Texel `i` of an axis `size` texels long, wrapped by `mode` (glTF 2.0
/// 3.8.4; the Vulkan specification's wrapping operation).
fn wrapped(i: i32, size: i32, mode: TextureWrap) -> i32 {
    match mode {
        TextureWrap::Repeat => i.rem_euclid(size),
        TextureWrap::ClampToEdge => i.clamp(0, size - 1),
        TextureWrap::MirroredRepeat => {
            let q = i.rem_euclid(2 * size);
            q.min(2 * size - 1 - q)
        }
    }
}

/// The labelled image's side: 4 by 4 texels.
const LABELLED: i32 = 4;

/// Texel `[x, y]`'s sRGB label, distinct for each texel.
fn label([x, y]: [i32; 2]) -> u8 {
    (20 + 15 * (x + LABELLED * y)) as u8
}

/// The labelled image: each texel its label in every channel.
pub(crate) fn labelled() -> Image {
    Image::Rgba8(image::RgbaImage::from_fn(4, 4, |x, y| {
        let label = label([x as i32, y as i32]);
        image::Rgba([label, label, label, 255])
    }))
}

/// The labelled image magnified at `uv` under `sampler`, in linear light:
/// its texel there, or the four nearest blended (Vulkan, Texel Nearest and
/// Linear Filtering), each wrapped.
pub(crate) fn magnified(uv: [f32; 2], sampler: Sampler) -> f32 {
    let p = uv.map(|c| c * LABELLED as f32);
    let texel = |i: [i32; 2]| {
        linear(label([
            wrapped(i[0], LABELLED, sampler.wrap[0]),
            wrapped(i[1], LABELLED, sampler.wrap[1]),
        ]))
    };
    match sampler.mag_filter {
        TextureFilter::Nearest => texel(p.map(|c| c.floor() as i32)),
        TextureFilter::Linear => {
            let q = p.map(|c| c - 0.5);
            let [i, j] = q.map(|c| c.floor() as i32);
            let [a, b] = q.map(|c| c - c.floor());
            let row = |j| texel([i, j]) * (1. - a) + texel([i + 1, j]) * a;
            row(j) * (1. - b) + row(j + 1) * b
        }
    }
}

/// The system allocator, counting the heap allocations a thread makes while
/// it measures (`allocations`): the oracle of AR-14's CPU half.
struct Counting;

thread_local! {
    static MEASURING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ALLOCATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn count_allocation() {
    // `try_with`: a thread's locals may be gone while it exits.
    let _ = MEASURING.try_with(|measuring| {
        if measuring.get() {
            ALLOCATIONS.with(|allocations| allocations.set(allocations.get() + 1));
        }
    });
}

#[allow(unsafe_code)]
// SAFETY: every call is passed to the system allocator unchanged.
unsafe impl std::alloc::GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        count_allocation();
        unsafe { std::alloc::System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        count_allocation();
        unsafe { std::alloc::System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        count_allocation();
        unsafe { std::alloc::System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The heap allocations `work` makes on this thread.
pub(crate) fn allocations(work: impl FnOnce()) -> usize {
    ALLOCATIONS.with(|allocations| allocations.set(0));
    MEASURING.with(|measuring| measuring.set(true));
    work();
    MEASURING.with(|measuring| measuring.set(false));
    ALLOCATIONS.with(std::cell::Cell::get)
}

// Plausible defect: the count missing allocations, so every test that
// expects none passes whatever the path does. A vector's first push
// allocates.
#[test]
fn the_allocation_count_sees_an_allocation() {
    let made = allocations(|| {
        std::hint::black_box(vec![std::hint::black_box(1u8)]);
    });
    assert_eq!(made, 1);
}

/// A texture whose binding must participate in the real fog passes.
pub(crate) fn fog_field(device: &wgpu::Device, scene: &mut crate::Scene) -> crate::FogField {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("local fog"),
        size: wgpu::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 2,
        },
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        sample_count: 1,
        mip_level_count: 1,
        view_formats: &[],
    });
    crate::FogField::new(
        scene
            .add_shader_resource(crate::ShaderResource::Texture3d(texture))
            .unwrap(),
    )
}

/// Give a fixture cube a movable ray silhouette without changing its raster mesh.
pub(crate) fn ray_cube(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut crate::Scene,
    id: crate::InstanceId,
) -> [std::sync::Arc<[[f32; 3]]>; 2] {
    let model = scene.instance(id).unwrap().model;
    let mut asset = cube();
    let mesh = asset.meshes.remove(0);
    let material = scene.models.get(model).unwrap().meshes[0].material;
    let poses = [1., 2.].map(|dy| {
        mesh.vertices
            .iter()
            .map(|v| {
                let [x, y, z] = v.position;
                [x, y + dy, z]
            })
            .collect()
    });
    let model_mesh = crate::ModelMesh {
        vertices: mesh.vertices,
        indices: mesh.indices,
        material,
        deformation: Default::default(),
    };
    scene
        .set_model(
            device,
            queue,
            model,
            crate::PreparedModel::new(vec![model_mesh])
                .unwrap()
                .with_ray_displacement()
                .unwrap(),
        )
        .unwrap();
    poses
}

pub(crate) fn add_detail(asset: &mut crate::asset::Asset) {
    asset.materials[0].detail_image = Some(asset.images.len());
    asset.images.push(Image::Rgba8(image::RgbaImage::from_pixel(
        4,
        4,
        image::Rgba([180, 128, 244, 255]),
    )));
    asset.materials[0].micro_detail = Some(crate::MicroDetail {
        projection: crate::DetailProjection::Triplanar,
        scale: 4.,
        strength: 0.6,
        fade_start: 8.,
        fade_end: 20.,
    });
}

pub(crate) fn ray_producers(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &mut crate::Scene,
    id: crate::InstanceId,
) {
    ray_cube(device, queue, scene, id);
    let model = scene.instance(id).unwrap().model;
    let m = scene.drawn_model(model).meshes[0].material;
    let shader = scene
        .add_shader(crate::ShaderSource {
            label: "lift".into(),
            wgsl:
                "struct ShaderParams { lift:vec4f }
fn material_vertex(v:MaterialVertex,c:VertexContext,p:ShaderParams)->MaterialVertex {
 var result=v;
 result.position.y+=0.1*sin(c.time)+p.lift.x;
 return result;
}
fn material_surface(s:MaterialSurface,c:SurfaceContext,p:ShaderParams)->MaterialSurface {return s;}"
                    .into(),
        })
        .unwrap();
    let mut material = scene.material(m).unwrap();
    material.shader = Some(crate::MaterialShader {
        shader,
        displacement_bound: 0.5,
    });
    scene.set_material(queue, m, material).unwrap();
    scene.use_material_ray_displacement(id).unwrap();
    let bake = scene
        .add_ray_emission_shader(
            "struct RayEmissionParams { gain:vec4f }
fn ray_emission(uv:vec2f,c:RayEmissionContext,p:RayEmissionParams)->vec3f {
 return vec3f(uv,c.phase)+p.gain.rgb;
}",
            [17, 9],
        )
        .unwrap();
    scene
        .set_procedural_ray_emission(queue, m, Some(bake))
        .unwrap();
}
