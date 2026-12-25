//! Exercise the real kernels on a default-limit device with no optional features.
use super::{buffers::*, pipelines::Pipelines};
use crate::{
    asset::Image,
    scene::{
        self, RayData,
        rays::{self, MaterialTextures, RayMesh, SceneRays},
    },
    shading::{
        self,
        map_uvs::{MATERIAL_BINDING_NO_DIRECTIONAL_SHADOW, MapUvs},
        material::*,
        uniforms::*,
    },
};
use crate::{asset::Vertex, scene::mesh_ranges::MeshRanges};
use crate::{
    shading::dynamic_gi::*,
    test_support,
    view::compile::{Compiled, Compiler},
};
use bytemuck::Zeroable;
use glam::{DVec3, Mat4};
use wgpu::util::DeviceExt;

#[derive(Clone, Copy)]
pub(super) struct Triangle {
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub c: [f32; 3],
    pub albedo: u32,
    pub emission: [f32; 3],
    pub double_sided: bool,
    pub casts_directional_shadow: bool,
}

pub(super) struct Instance<'a> {
    pub object: ObjectUniform,
    pub deformed: &'a [[f32; 3]],
    pub extra_middle_sections: usize,
    pub mask: Option<(&'a Image, f32)>,
}
impl Default for Instance<'_> {
    fn default() -> Self {
        Self {
            object: ObjectUniform {
                model: Mat4::IDENTITY.to_cols_array_2d(),
                flags: OBJECT_GI_STRUCTURAL,
                ..Zeroable::zeroed()
            },
            deformed: &[],
            mask: None,
            extra_middle_sections: 0,
        }
    }
}
use std::sync::OnceLock;

pub(super) struct Fixture {
    pub device: &'static wgpu::Device,
    pub queue: &'static wgpu::Queue,
    pub p: &'static Pipelines,
    pub b: Buffers,
    pub grid: Grid,
}
pub(super) fn fixture(grid: Grid) -> Option<Fixture> {
    static GPU: OnceLock<Option<(wgpu::Device, wgpu::Queue, Compiled<Pipelines>)>> =
        OnceLock::new();
    let (device, queue, slot) = GPU
        .get_or_init(|| {
            let adapter = test_support::adapter()?;
            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    required_limits: wgpu::Limits::default(),
                    required_features: wgpu::Features::empty(),
                    ..Default::default()
                }))
                .unwrap();
            let mut slot = Compiled::default();
            Pipelines::get(&mut slot, &Compiler::new(&device)).unwrap();
            Some((device, queue, slot))
        })
        .as_ref()?;
    let p = slot.ready().unwrap();
    let b = Buffers::new(device, p, grid, 512, None);
    let f = Fixture {
        device,
        queue,
        p,
        b,
        grid,
    };
    f.place(DVec3::ZERO, DVec3::ZERO);
    Some(f)
}
impl Fixture {
    pub fn place(&self, eye: DVec3, origin: DVec3) {
        let placement = self.grid.placement(eye, origin);
        self.queue
            .write_buffer(&self.b.uniform, 0, bytemuck::bytes_of(&placement.uniform));
    }
    pub fn run(&self, encode: impl FnOnce(&mut wgpu::ComputePass<'_>)) {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encode(&mut encoder.begin_compute_pass(&Default::default()));
        self.queue.submit([encoder.finish()]);
    }
    pub fn build(&self, placement: &Placement, dirty: &[DirtyBrick], triangles: &[Triangle]) {
        self.build_instance(placement, dirty, triangles, Instance::default());
    }
    pub fn build_instance(
        &self,
        placement: &Placement,
        dirty: &[DirtyBrick],
        triangles: &[Triangle],
        instance: Instance<'_>,
    ) {
        let (d, q) = (self.device, self.queue);
        let mut source = SceneRays::with_ray_data(d, RayData::Enabled);
        let mut object = instance.object;
        if !instance.deformed.is_empty() {
            let words = bytemuck::cast_slice(instance.deformed);
            object.deformed_positions = source.allocate(d, q, words.len()).unwrap().start;
            object.flags |= OBJECT_DEFORMING;
            source.write(q, object.deformed_positions, words);
        }
        let mut textures = MaterialTextures::default();
        let mut template = MaterialUniform {
            flags: MATERIAL_EMITS_INTO_GI,
            ..Zeroable::zeroed()
        };
        if let Some((image, cutoff)) = instance.mask {
            let word = source
                .add_image(d, q, image, [true, false])
                .unwrap()
                .range
                .start;
            textures.base = word;
            textures.emission = word;
            template.flags |= MATERIAL_ALPHA_MASK;
            template.alpha_cutoff = cutoff;
            let state = shading::samplers::MIP_NEAREST << shading::samplers::MIP_SHIFT;
            template.map_samplers[0] = state | (state << 16);
        }
        let mut materials = Vec::new();
        let mut geometry = Vec::new();
        for group in triangles.chunk_by(|a, b| {
            a.albedo == b.albedo
                && a.emission == b.emission
                && a.double_sided == b.double_sided
                && a.casts_directional_shadow == b.casts_directional_shadow
        }) {
            let t = group[0];
            let mut values = template;
            values.base = (t.albedo | 0xff000000)
                .to_le_bytes()
                .map(|x| f32::from(x) / 255.);
            values.emission = t.emission;
            if t.double_sided {
                values.flags |= MATERIAL_DOUBLE_SIDED;
            }
            let flags = if t.casts_directional_shadow {
                0
            } else {
                MATERIAL_BINDING_NO_DIRECTIONAL_SHADOW
            };
            materials.push(
                source
                    .add_material(d, q, (&values, flags), textures, (0, &MapUvs::default()))
                    .unwrap()
                    .start,
            );
            let vertices: Vec<_> = group
                .iter()
                .flat_map(|t| {
                    [t.a, t.b, t.c]
                        .into_iter()
                        .zip([[0., 0.], [1., 0.], [0., 1.]])
                })
                .map(|(position, uv)| Vertex {
                    position,
                    uv,
                    normal: [1., 0., 0.],
                    color: [1.; 4],
                    ..Vertex::zeroed()
                })
                .collect();
            let indices: Vec<_> = (0..vertices.len() as u32).collect();
            let ranges = MeshRanges::new(&vertices, &indices);
            geometry.push((vertices, indices, ranges));
        }
        let meshes: Vec<_> = geometry
            .iter()
            .map(|(vertices, indices, ranges)| RayMesh {
                vertices,
                indices,
                ranges,
                shader_data: &[],
            })
            .collect();
        let mut sections = Vec::new();
        if !meshes.is_empty() {
            let mut model = rays::prepare_model(&meshes, false);
            let placed = source.place_model(d, q, &mut model, &materials).unwrap();
            source.write_model(q, &placed.ranges, &model);
            for (i, mesh) in meshes.iter().enumerate() {
                sections.extend(SectionRef::of(1, placed.ray.mesh_word(i), mesh.ranges, 0));
            }
        }
        let objects = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[ObjectUniform::zeroed(), object]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let scene = scene::scene_group(
            d,
            &shading::bind::scene(d),
            &[
                objects.clone(),
                source.source().clone(),
                source.instance_buffer().clone(),
                objects,
            ],
        );
        if instance.extra_middle_sections > 0 {
            let middle = sections[1];
            sections.splice(
                1..1,
                std::iter::repeat_n(middle, instance.extra_middle_sections),
            );
        }
        self.b.upload(q, placement, dirty, &sections);
        self.run(|pass| {
            self.b.rebuild(
                pass,
                self.p,
                &scene,
                None,
                dirty.len() as u32,
                sections.len(),
            )
        });
    }
    /// Use a white sun with π lux along +X. Only the compacted faces can
    /// reflect it into the output initially populated by structural emission.
    pub fn light(&self, placement: &Placement) {
        use shading::bind::group0::*;
        use wgpu::BindingResource::{Sampler, TextureView};
        let d = self.device;
        let scene = crate::Scene::new(d, self.queue);
        let frame = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&FrameUniform {
                dynamic_gi: placement.uniform,
                directional_lights: [
                    DirectionalLightUniform {
                        direction_to_light: [1., 0., 0.],
                        color: [1.; 3],
                        illuminance: std::f32::consts::PI,
                        ..Zeroable::zeroed()
                    },
                    Zeroable::zeroed(),
                ],
                ..Zeroable::zeroed()
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let empty = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4096,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let common = [
            (FRAME, frame.as_entire_binding()),
            (CLUSTERS, empty.as_entire_binding()),
            (DECALS, scene.decals.buffer().as_entire_binding()),
            (DECAL_ATLAS, TextureView(&scene.decals.atlas.view)),
            (DECAL_SAMPLER, Sampler(&scene.decals.sampler)),
            (LINEAR_SAMPLER, Sampler(&scene.gi_sampler)),
        ];
        let mut injection = self.p.direct_inputs.sibling();
        let direct = injection.get_from(
            d,
            "direct",
            common.iter().cloned().chain([
                (LIGHTS, scene.lights.buffer().as_entire_binding()),
                (LOOKUP_TABLES, TextureView(&scene.lookup_tables)),
                (ENVIRONMENT_SAMPLER, Sampler(&scene.environments.sampler)),
                (LIGHT_GRID, TextureView(scene.light_grid.view())),
            ]),
            None,
        );
        let mut gather = self.p.gather_inputs.sibling();
        let bounce = gather.get(d, "bounce", &common);
        let b = &self.b;
        let p = self.p;
        self.queue.write_buffer(&b.occupied, 0, &[0; 8]);
        self.queue.write_buffer(&b.indirect, 0, &[0; 12]);
        self.run(|pass| {
            b.compact(pass, p);
            b.opacity(pass, p, 1);
            b.filter(pass, p, 1, true);
            pass.set_pipeline(&p.direct);
            pass.set_bind_group(0, direct, &[]);
            pass.set_bind_group(1, b.atlases[1].direct_all.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups_indirect(&b.indirect, 0);
            b.publish_direct(pass, p, 0);
            b.filter(pass, p, 0, false);
            pass.set_pipeline(&p.propagate);
            pass.set_bind_group(0, bounce, &[]);
            pass.set_bind_group(1, b.atlases[1].propagate.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups_indirect(&b.indirect, 0);
            b.filter(pass, p, 1, true);
        });
    }
    pub fn fill(&self, mut value: impl FnMut(u32, u32, [u32; 3]) -> [f32; 4]) {
        let size = self.grid.extent(0);
        let n = self.grid.n;
        let mut texels = Vec::with_capacity((size.width * size.height * n) as usize);
        for z in 0..n {
            for y in 0..size.height {
                for x in 0..size.width {
                    texels.push(value(x / n, y / n, [x % n, y % n, z]).map(test_support::to_half));
                }
            }
        }
        self.queue.write_texture(
            self.b.atlases[0].view.texture().as_image_copy(),
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.width * 8),
                rows_per_image: Some(size.height),
            },
            size,
        );
        self.run(|pass| self.b.filter(pass, self.p, 0, true));
    }
}

pub(super) type Query = [[f32; 4]; 3];
impl Fixture {
    pub fn sample(&self, queries: &[Query]) -> Vec<[f32; 4]> {
        self.sample_at(0, queries)
    }
    pub fn sample_at(&self, atlas: usize, queries: &[Query]) -> Vec<[f32; 4]> {
        use crate::view::compile::Creator;
        static RECEIVER: OnceLock<Compiled<wgpu::ComputePipeline>> = OnceLock::new();
        let pipeline = RECEIVER
            .get_or_init(|| {
                let mut slot = Compiled::default();
                slot.get(
                    &Compiler::new(self.device),
                    "voxel receiver fixture",
                    || {
                        |creator: &Creator<'_>| {
                            let mut source = shading::compose(&[
                                &shading::VOXEL_CONES,
                                &shading::SPECULAR_LOBES,
                            ]);
                            source.push_str(
                                r#"
 struct Query { p:vec4<f32>, n:vec4<f32>, v:vec4<f32> }
 @group(0) @binding(0) var<uniform> g:VoxelGiUniform;
 @group(0) @binding(1) var atlas:texture_3d<f32>;
 @group(0) @binding(2) var linear:sampler;
 @group(0) @binding(3) var<storage,read> queries:array<Query>;
 @group(0) @binding(4) var<storage,read_write> results:array<vec4<f32>>;
 @compute @workgroup_size(64)
 fn receive(@builtin(global_invocation_id) id:vec3<u32>){
  if id.x>=arrayLength(&queries){return;}
  let q=queries[id.x];
  if q.p.w>=0. {
   results[id.x]=voxel_level(atlas,linear,u32(q.n.w),q.p.xyz,q.n.xyz,u32(q.p.w),q.p.xyz);
  } else if q.p.w== -2. {
   results[id.x]=voxel_sample(atlas,linear,g,q.p.xyz,q.n.xyz,q.n.w,1e6,vec3(0.));
  } else {
   let sky=specular_dominant_sky_direction(q.n.xyz,q.n.xyz,q.n.xyz,q.v.xyz,q.v.w,0.,0.,vec4(0.));
   let light=voxel_diffuse(atlas,linear,g,q.p.xyz,q.n.xyz,q.n.xyz);
   if q.p.w== -3. {
    results[id.x]=light;
    return;
   }
   if q.p.w== -4. {
    results[id.x]=vec4(0.,0.,0.,voxel_sky(atlas,linear,g,q.p.xyz,q.n.xyz,q.v));
    return;
   }
   results[id.x]=vec4(light.rgb,voxel_sky(atlas,linear,g,q.p.xyz,q.n.xyz,sky));
  }
 }
 "#,
                            );
                            let module = creator.device().create_shader_module(
                                wgpu::ShaderModuleDescriptor {
                                    label: Some("voxel receiver"),
                                    source: wgpu::ShaderSource::Wgsl(source.into()),
                                },
                            );
                            creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                                label: Some("voxel receiver"),
                                layout: None,
                                module: &module,
                                entry_point: Some("receive"),
                                compilation_options: Default::default(),
                                cache: None,
                            })
                        }
                    },
                )
                .unwrap();
                slot
            })
            .ready()
            .unwrap();
        let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let input = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(queries),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: queries.len() as u64 * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let resources = [
            self.b.uniform.as_entire_binding(),
            wgpu::BindingResource::TextureView(&self.b.atlases[atlas].view),
            wgpu::BindingResource::Sampler(&sampler),
            input.as_entire_binding(),
            output.as_entire_binding(),
        ];
        let mut binding = 0;
        let entries = resources.map(|resource| {
            let entry = wgpu::BindGroupEntry { binding, resource };
            binding += 1;
            entry
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        self.run(|pass| {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups((queries.len() as u32).div_ceil(64), 1, 1);
        });
        bytemuck::cast_slice(&test_support::read_words(self.device, self.queue, &output)).to_vec()
    }
}
