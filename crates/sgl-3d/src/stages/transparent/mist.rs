//! Caller-positioned transparent mist (the mist positions are the scene's
//! transient geometry), fogged where it stands. A view draws the billboards
//! that may show in it, back to front, and orders and uploads them again
//! only when the scene's positions, the billboards' size or the view
//! changed (D-174). Its noise is a table (`noise_table`) of the gradient
//! noise the fragment stage evaluated a texel at a time.
use crate::content::sprite::SpriteFacing;
use crate::scene::transient::Transient;
use crate::shading::gbuffer::COLOR as HDR;
use crate::shading::sprite::facing_normal;
use crate::shading::uniforms::FrameValues;
use crate::shading::vertex::{MistInstance, VertexLayout, vertex_layout};
use crate::view::compile::{Creation, Creator};
use crate::view::targets::mask_targets;
use glam::{Mat4, Vec3, Vec4};

static MIST_NOISE: crate::shading::Module = crate::shading::Module {
    name: "mist_noise",
    source: sgl_post_fx::embed_wgsl!("mist_noise.wgsl"),
    deps: &[],
};
/// The mist, under the unlit group 0.
pub(crate) static MIST: crate::shading::Module = crate::shading::Module {
    name: "mist",
    source: sgl_post_fx::embed_wgsl!("mist.wgsl"),
    deps: &[
        &crate::shading::BIND_UNLIT,
        &crate::shading::FRAME_FOG,
        &crate::shading::TEMPORAL_MASKS,
        &crate::shading::sprite::SPRITE,
        &MIST_NOISE,
    ],
};
/// The entry points the mist's pipelines are created with.
pub(crate) const MIST_VS_ENTRY: &str = "mist_vs";
pub(crate) const MIST_FS_ENTRY: &str = "mist_fs";
pub(crate) const MIST_MASKED_FS_ENTRY: &str = "mist_masked_fs";
pub(crate) const MIST_DEPTH_FS_ENTRY: &str = "mist_depth_fs";
/// The mist's instance buffer, one billboard per quad, back to front from
/// the view's eye, read by `mist_vs`.
pub(crate) const MIST_LAYOUT: VertexLayout =
    vertex_layout!(MistInstance, Instance, 0, [center, index]);

/// mist_noise.wgsl's `MIST_NOISE_PERIOD`: the lattice cells a side after
/// which the noise table repeats. The finest octave spans 30.1 cells of a
/// billboard (7 across at 4.3 times the base), so none repeats within one.
const NOISE_PERIOD: u32 = 32;
/// The table's texels a lattice cell, a side: bilinear filtering between
/// them departs from the noise by at most 0.01 of its range of -1 to 1 (at
/// 8 a cell, 0.036), measured over 200,000 points.
const NOISE_CELL_TEXELS: u32 = 16;
/// mist_noise.wgsl's `MIST_NOISE_TEXELS`.
const NOISE_TEXELS: u32 = NOISE_PERIOD * NOISE_CELL_TEXELS;

pub(super) struct Pipelines {
    mist: wgpu::RenderPipeline,
    /// `mist` also writing the temporal masks (`mask_targets`).
    mist_masked: wgpu::RenderPipeline,
    /// Depth-only pass for displaced planar reflectors' pictures.
    depth: wgpu::RenderPipeline,
}
pub(crate) struct Mist {
    pipelines: Pipelines,
    /// The noise table and its sampler, the pipelines' group 1.
    noise: wgpu::BindGroup,
    /// What the view's last `order` ordered, which the next keeps where it
    /// would order the same.
    ordered: Option<Ordered>,
    /// The scene's mist positions as that `order` read them.
    seen: Vec<[f32; 3]>,
    /// The billboards that may show in the view, as that `order` sorted
    /// them, and the buffer it uploaded them to, which only this view
    /// writes.
    positions: Vec<MistInstance>,
    buffer: wgpu::Buffer,
}

/// What decides which billboards a view shows and their order: its
/// world-to-view matrix, its unjittered projection widened for the jitter
/// (`cull_projection`) and the billboards' size.
#[derive(Clone, Copy)]
struct Ordered {
    view: [f32; 16],
    projection: [f32; 16],
    size: [f32; 2],
}

impl Ordered {
    /// Whether what was ordered for `self` serves `now`: each value where
    /// it was but for rounding (`super::steady`).
    fn serves(&self, now: &Self) -> bool {
        super::steady(&self.view, &now.view)
            && super::steady(&self.projection, &now.projection)
            && super::steady(&self.size, &now.size)
    }
}

impl Mist {
    /// The mist's programs under the unlit group 0 `frame`, and its noise
    /// table, uploaded through `queue`.
    pub fn new(
        creator: &Creator<'_>,
        queue: &wgpu::Queue,
        frame: &wgpu::BindGroupLayout,
    ) -> Creation<Self> {
        let device = creator.device();
        let (programs, noise_layout) = Self::pipelines(creator, frame, false);
        let table = crate::counters::texture_init(
            device,
            queue,
            &wgpu::TextureDescriptor {
                label: Some("mist noise"),
                size: wgpu::Extent3d {
                    width: NOISE_TEXELS,
                    height: NOISE_TEXELS,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &noise_table(),
        );
        // The table repeats, and is read at its one level, as the noise
        // was evaluated: unfiltered beyond the lattice's own interpolation.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mist noise"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let noise = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mist noise"),
            layout: &noise_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &table.create_view(&Default::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        let buffer = buffer(device, 1);
        programs.map(move |pipelines| Self {
            pipelines,
            noise,
            ordered: None,
            seen: Vec::new(),
            positions: Vec::new(),
            buffer,
        })
    }

    pub(super) fn pipelines(
        creator: &Creator<'_>,
        frame: &wgpu::BindGroupLayout,
        water: bool,
    ) -> (Creation<Pipelines>, wgpu::BindGroupLayout) {
        let device = creator.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mist"),
            source: wgpu::ShaderSource::Wgsl(
                crate::shading::compose_transparent(&[&MIST], water).into(),
            ),
        });
        let noise_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mist noise"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let [reactive, composition] = mask_targets();
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mist"),
            bind_group_layouts: &[Some(frame), Some(&noise_layout)],
            immediate_size: 0,
        });
        let pipeline = |masked: bool| {
            creator.render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("ground mist"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(MIST_VS_ENTRY),
                    compilation_options: Default::default(),
                    buffers: &[Some(MIST_LAYOUT.buffer)],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(if masked {
                        MIST_MASKED_FS_ENTRY
                    } else {
                        MIST_FS_ENTRY
                    }),
                    compilation_options: Default::default(),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: HDR,
                            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        reactive.clone(),
                        composition.clone(),
                    ][..if masked { 3 } else { 1 }],
                }),
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: crate::shading::gbuffer::DEPTH,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let mist = pipeline(false);
        let mist_masked = pipeline(true);
        let depth = creator.render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ground mist depth"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some(MIST_VS_ENTRY),
                compilation_options: Default::default(),
                buffers: &[Some(MIST_LAYOUT.buffer)],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(MIST_DEPTH_FS_ENTRY),
                compilation_options: Default::default(),
                targets: &[],
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: crate::shading::gbuffer::DEPTH,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        (
            mist.zip(mist_masked)
                .zip(depth)
                .map(|((mist, mist_masked), depth)| Pipelines {
                    mist,
                    mist_masked,
                    depth,
                }),
            noise_layout,
        )
    }

    /// Orders the scene's mist that may show in the frame's view back to
    /// front along the view's backward axis, as sprites facing its image
    /// plane are ordered (`sprites::Sprites::order`), and uploads it for
    /// the frame's draws, growing the buffer as needed: nothing where the
    /// scene's positions and the billboards' size are those it last
    /// ordered and the view is where it was (`Ordered::serves`). A
    /// billboard shows where the sphere about its quad meets the view's
    /// clip volume, of `render` pixels (`cull_projection`).
    pub fn order(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        transient: &Transient,
        values: &FrameValues,
        render: [u32; 2],
    ) {
        let view = Mat4::from_cols_array_2d(&values.view.view);
        let projection = cull_projection(Mat4::from_cols_array_2d(&values.view.projection), render);
        let size = values.frame.mist_size;
        let now = Ordered {
            view: view.to_cols_array(),
            projection: projection.to_cols_array(),
            size,
        };
        if self.ordered.is_some_and(|ordered| ordered.serves(&now))
            && self.seen == transient.mist_positions
        {
            return;
        }
        self.ordered = Some(now);
        self.seen.clear();
        self.seen.extend_from_slice(&transient.mist_positions);
        // The quad's corners lie half its diagonal from its centre at most.
        let radius = 0.5 * glam::Vec2::from_array(size).length();
        let planes = planes(projection * view);
        let normal = facing_normal(&view, SpriteFacing::Camera);
        self.positions.clear();
        self.positions.extend(
            transient
                .mist_positions
                .iter()
                .zip(0..)
                .filter(|&(&center, _)| shows(&planes, Vec3::from_array(center), radius))
                .map(|(&center, index)| MistInstance { center, index }),
        );
        // Equal depths in the scene's order: each index once, so the sort
        // needs no merge buffer (AR-14).
        self.positions.sort_unstable_by(|a, b| {
            Vec3::from_array(a.center)
                .dot(normal)
                .total_cmp(&Vec3::from_array(b.center).dot(normal))
                .then(a.index.cmp(&b.index))
        });
        let bytes: &[u8] = bytemuck::cast_slice(&self.positions);
        if bytes.len() as u64 > self.buffer.size() {
            // Grown geometrically, within the device's largest buffer,
            // which holds every position (`Transient::update_mist`).
            let stride = std::mem::size_of::<MistInstance>() as u64;
            let most = device.limits().max_buffer_size / stride;
            let held = self.positions.len() as u64;
            self.buffer = buffer(device, held.next_power_of_two().min(most).max(held));
        }
        if !bytes.is_empty() {
            crate::counters::write_buffer(queue, &self.buffer, 0, bytes);
        }
    }

    /// Whether `order` left any billboard to draw.
    pub fn shown(&self) -> bool {
        !self.positions.is_empty()
    }

    /// The mist as `order` left it, in the transparent stage's pass `pass`
    /// onto its beauty under the unlit group 0 `frame`: blended and tested
    /// against the pass's depth without writing it, and onto the temporal
    /// masks where the pass writes them (`masked`).
    pub(super) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        frame: &wgpu::BindGroup,
        masked: bool,
        wet: Option<&Pipelines>,
    ) {
        // Nothing to draw; WebGPU warns of an empty draw.
        if self.positions.is_empty() {
            return;
        }
        let pipelines = wet.unwrap_or(&self.pipelines);
        pass.set_pipeline(if masked {
            &pipelines.mist_masked
        } else {
            &pipelines.mist
        });
        pass.set_bind_group(0, frame, &[]);
        pass.set_bind_group(1, &self.noise, &[]);
        pass.set_vertex_buffer(0, self.buffer.slice(..));
        pass.draw(0..6, 0..self.positions.len() as u32);
    }

    pub fn draw_depth(&self, pass: &mut wgpu::RenderPass<'_>, frame: &wgpu::BindGroup) {
        if self.positions.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipelines.depth);
        pass.set_bind_group(0, frame, &[]);
        pass.set_bind_group(1, &self.noise, &[]);
        pass.set_vertex_buffer(0, self.buffer.slice(..));
        pass.draw(0..6, 0..self.positions.len() as u32);
    }

    /// How many billboards the last `order` left to draw: tests count them.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn drawn(&self) -> usize {
        self.positions.len()
    }
}

/// `projection`, unjittered, with its image of `render` pixels widened by
/// a pixel on each side (`culling::widening`), more than antialiasing's
/// jitter moves it: what the mist is culled by, so that the set a view
/// shows does not change with the frame's jitter.
fn cull_projection(projection: Mat4, render: [u32; 2]) -> Mat4 {
    let widening = crate::view::culling::widening(render);
    Mat4::from_scale(widening.extend(1.)) * projection
}

/// The six planes of `clip_from_world`'s clip volume in the world, a point
/// inside where each plane's dot with it (w 1) is not negative: the rows
/// `culling::Frustum` takes.
fn planes(clip_from_world: Mat4) -> [Vec4; 6] {
    let rows = clip_from_world.transpose();
    let (x, y, z, w) = (rows.x_axis, rows.y_axis, rows.z_axis, rows.w_axis);
    [w + x, w - x, w + y, w - y, z, w - z]
}

/// Whether a sphere of `radius` about `center` may meet the clip volume of
/// `planes`: false only where it lies wholly outside one.
fn shows(planes: &[Vec4; 6], center: Vec3, radius: f32) -> bool {
    planes
        .iter()
        .all(|plane| plane.dot(center.extend(1.)) >= -radius * plane.truncate().length())
}

fn buffer(device: &wgpu::Device, positions: u64) -> wgpu::Buffer {
    crate::counters::buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some("view's mist positions"),
            size: positions * std::mem::size_of::<MistInstance>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    )
}

/// The mist's noise table (mist_noise.wgsl's `mist_noise`): `NOISE_TEXELS`
/// a side of R8Unorm, texel (i, j) the gradient noise at lattice point
/// (i, j) / `NOISE_CELL_TEXELS`, from -1 to 1 as 0 to 1, its lattice
/// wrapped every `NOISE_PERIOD` cells so the table repeats.
///
/// MaterialX's 2D gradient noise, translated from three.js's mx_noise.js
/// (MIT; the notice is in mist_noise.wgsl), which the fragment stage
/// evaluated for every pixel before the table: `hash_final` is that
/// shader's, kept there for the billboards' seeds, and the corner hash,
/// gradient and quintic fade are its `gradient2` and `noise2`.
fn noise_table() -> Vec<u8> {
    fn hash_final(mut a: u32, mut b: u32, mut c: u32) -> u32 {
        c = (c ^ b).wrapping_sub(b.rotate_left(14));
        a = (a ^ c).wrapping_sub(c.rotate_left(11));
        b = (b ^ a).wrapping_sub(a.rotate_left(25));
        c = (c ^ b).wrapping_sub(b.rotate_left(16));
        a = (a ^ c).wrapping_sub(c.rotate_left(4));
        b = (b ^ a).wrapping_sub(a.rotate_left(14));
        (c ^ b).wrapping_sub(b.rotate_left(24))
    }
    // Lattice point `p`'s gradient, one of eight.
    let seed = 0xdead_beef_u32.wrapping_add(21);
    let corners: Vec<u32> = (0..NOISE_PERIOD * NOISE_PERIOD)
        .map(|at| {
            let p = [at % NOISE_PERIOD, at / NOISE_PERIOD];
            hash_final(seed.wrapping_add(p[0]), seed.wrapping_add(p[1]), seed) & 7
        })
        .collect();
    let corner =
        |x: u32, y: u32| corners[((y % NOISE_PERIOD) * NOISE_PERIOD + x % NOISE_PERIOD) as usize];
    let gradient = |h: u32, f: [f32; 2]| {
        let (u, v) = if h < 4 {
            (f[0], 2. * f[1])
        } else {
            (f[1], 2. * f[0])
        };
        (if h & 1 != 0 { -u } else { u }) + (if h & 2 != 0 { -v } else { v })
    };
    let fade = |f: f32| f * f * f * (f * (f * 6. - 15.) + 10.);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    (0..NOISE_TEXELS * NOISE_TEXELS)
        .map(|at| {
            let texel = [at % NOISE_TEXELS, at / NOISE_TEXELS];
            let [x, y] = texel.map(|side| side / NOISE_CELL_TEXELS);
            let f = texel.map(|side| (side % NOISE_CELL_TEXELS) as f32 / NOISE_CELL_TEXELS as f32);
            let u = f.map(fade);
            let noise = 0.6616
                * mix(
                    mix(
                        gradient(corner(x, y), f),
                        gradient(corner(x + 1, y), [f[0] - 1., f[1]]),
                        u[0],
                    ),
                    mix(
                        gradient(corner(x, y + 1), [f[0], f[1] - 1.]),
                        gradient(corner(x + 1, y + 1), [f[0] - 1., f[1] - 1.]),
                        u[0],
                    ),
                    u[1],
                );
            ((noise * 0.5 + 0.5).clamp(0., 1.) * 255.).round() as u8
        })
        .collect()
}
