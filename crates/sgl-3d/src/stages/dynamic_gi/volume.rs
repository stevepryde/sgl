//! The resources of one dynamic GI volume's probes, a cascade of the
//! frame's, the probe texture the cascades share and the layouts of the
//! groups that bind them.
use super::buffers::{
    BoundsUniform, CONVERGENCE_BYTES, LEDGER_BYTES, MOST_MOVING_BOUNDS, VolumeUniform,
    allocation_bytes, budget,
};
use crate::scene::dynamic_gi::InstalledVolume;
use crate::shading::dynamic_gi as layout;

/// The bind group layouts of the stage's own groups.
#[derive(Clone)]
pub(super) struct Layouts {
    pub allocate: wgpu::BindGroupLayout,
    pub list_rays: wgpu::BindGroupLayout,
    /// The trace's group 3, which `TracePaths` lays out for each path.
    pub trace: [wgpu::BindGroupLayoutEntry; 4],
    pub update: wgpu::BindGroupLayout,
}

impl Layouts {
    pub fn new(device: &wgpu::Device) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let uniform = |binding| {
            entry(
                binding,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            )
        };
        let storage = |binding, read_only| {
            entry(
                binding,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            )
        };
        let rays = |binding| {
            entry(
                binding,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            )
        };
        let written = |binding, format| {
            entry(
                binding,
                wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
            )
        };
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        Self {
            allocate: layout(
                "dynamic GI allocation",
                &[
                    uniform(0),
                    storage(1, true),
                    storage(2, false),
                    storage(3, false),
                    storage(4, false),
                    storage(6, false),
                    storage(7, true),
                    storage(8, false),
                    storage(9, false),
                ],
            ),
            list_rays: layout(
                "dynamic GI list rays",
                &[
                    uniform(0),
                    storage(1, true),
                    storage(2, true),
                    storage(3, true),
                    storage(4, true),
                    written(5, wgpu::TextureFormat::Rg32Uint),
                ],
            ),
            trace: [
                uniform(0),
                rays(1),
                written(2, wgpu::TextureFormat::Rgba32Uint),
                uniform(3),
            ],
            update: layout(
                "dynamic GI blend",
                &[
                    uniform(0),
                    storage(1, true),
                    rays(2),
                    storage(3, false),
                    storage(4, false),
                    storage(5, false),
                    written(6, layout::FORMAT),
                    storage(7, true),
                    storage(8, false),
                    storage(9, true),
                    storage(10, false),
                ],
            ),
        }
    }
}

/// The resources of one volume's probes: its layer of the probe texture lit
/// group 0 binds, the blends' history, and this frame's rays.
pub(super) struct Volume {
    /// The placement the last frame that ran the probes gave them.
    pub installed: InstalledVolume,
    /// The frames that ran the probes since they started: the next's
    /// number.
    pub frame: u32,
    /// The most rays the quality asks a probe to trace.
    pub max_rays: u32,
    /// Its layer of the probe texture, which the blends write.
    pub probes: wgpu::TextureView,
    /// Its stack's ledger (`LEDGER_BYTES`), which its allocation binds.
    ledger: wgpu::Buffer,
    pub buffers: Buffers,
    /// The rays' textures and the groups that bind them, for `max_rays`.
    pub rays: Rays,
}

/// A volume's buffers, which hold its probes' state from frame to frame.
#[derive(Clone)]
pub(super) struct Buffers {
    /// The volume as its passes take it (`VolumeUniform`). Each cascade has
    /// its own: a frame writes them all before any pass runs.
    pub uniform: wgpu::Buffer,
    /// The moving instances' bounds its allocation takes.
    pub moving_bounds: wgpu::Buffer,
    /// Each irradiance texel's estimator.
    pub variance: wgpu::Buffer,
    /// Per-probe cached maximum binary16 irradiance inconsistency.
    pub probe_inconsistency: wgpu::Buffer,
    /// Each depth texel's mean and mean square distance, in units of the
    /// volume's longest spacing.
    pub depth_history: wgpu::Buffer,
    /// Each probe's offset, whether it has been blended, and its share of
    /// back faces, which classifies it.
    pub probe_states: wgpu::Buffer,
    /// Each probe's request and periods, then the rays it traces this
    /// frame beside its fixed rays.
    pub ray_counts: wgpu::Buffer,
    /// The probes that trace this frame and where their rays start in the
    /// ray results (`DdgiTracedProbe`), which the blends gather.
    pub traced_probes: wgpu::Buffer,
    /// The volume's variability (`DdgiConvergence` in update.wgsl).
    pub convergence: wgpu::Buffer,
    /// The trace's indirect dispatch and the frame's ray count, which the
    /// trace, the blends and the observation also bind read-only.
    pub allocation: wgpu::Buffer,
}

/// A frame's rays: the list the allocation writes and the trace reads, and
/// the results the trace writes and the blends read, each the frame's rays
/// one after another (`ray_texels`), with the groups that bind them.
pub(super) struct Rays {
    pub allocate: wgpu::BindGroup,
    pub list_rays: wgpu::BindGroup,
    /// The list the allocation writes and the trace reads, and the results
    /// the trace writes, which the trace's group 3 binds
    /// (`Layouts::trace`).
    pub list: wgpu::TextureView,
    pub results: wgpu::TextureView,
    pub update: wgpu::BindGroup,
}

fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn view_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

fn storage_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    crate::counters::buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        },
    )
}

/// How many probes a lattice of `probes` holds.
pub(super) fn probe_count(probes: [u32; 3]) -> u64 {
    probes.iter().map(|&n| u64::from(n)).product()
}

/// The texels of the ray list and ray results of a lattice of `probes` at
/// `max_rays`: the most rays its probes trace in a frame, every one at its
/// most, or the frame's budget, which the allocation never passes,
/// whichever is fewer.
pub(super) fn ray_texels(probes: [u32; 3], max_rays: u32) -> u64 {
    (probe_count(probes) * u64::from(layout::ray_stride(max_rays))).min(u64::from(budget(max_rays)))
}

/// A stack's ledger, which each of its cascades' allocations binds.
pub(super) fn ledger(device: &wgpu::Device) -> wgpu::Buffer {
    storage_buffer(device, "dynamic GI ledger", LEDGER_BYTES)
}

pub(super) fn texture(
    device: &wgpu::Device,
    label: &str,
    size: [u64; 2],
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size[0] as u32,
                height: size[1] as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

/// A probe texture of `layers` layers, each large enough for a lattice of
/// any of `lattices`' probe counts, as lit group 0 binds it: every layer.
/// A cascade's probes lie from its layer's first texel
/// (shading/dynamic_gi.wgsl).
pub(super) fn probe_texture(
    device: &wgpu::Device,
    label: &str,
    lattices: impl Iterator<Item = [u32; 3]>,
    layers: u32,
) -> wgpu::TextureView {
    let [width, height] = lattices
        .map(layout::texture_size)
        .fold([1, 1], |size, lattice| {
            [size[0].max(lattice[0]), size[1].max(lattice[1])]
        });
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: width as u32,
                height: height as u32,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: layout::FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        })
}

/// Layer `layer` of the probe texture `probes` views, as a cascade's
/// blends write it.
fn probe_layer(probes: &wgpu::TextureView, layer: u32) -> wgpu::TextureView {
    probes.texture().create_view(&wgpu::TextureViewDescriptor {
        label: Some("dynamic GI cascade probes"),
        dimension: Some(wgpu::TextureViewDimension::D2),
        base_array_layer: layer,
        array_layer_count: Some(1),
        ..Default::default()
    })
}

impl Volume {
    /// Fresh probes on `installed`'s lattice, every one unblended, in layer
    /// `layer` of `probes`, which holds nothing yet: what a restart starts
    /// from, as Wicked clears its resources on its first frame.
    pub fn new(
        device: &wgpu::Device,
        layouts: &Layouts,
        (probes, ledger, layer): (&wgpu::TextureView, &wgpu::Buffer, u32),
        installed: InstalledVolume,
        max_rays: u32,
    ) -> Self {
        let count = probe_count(installed.probes);
        let irradiance_texels = u64::from(layout::COLOR_RESOLUTION * layout::COLOR_RESOLUTION);
        let depth_texels = u64::from(layout::DEPTH_RESOLUTION * layout::DEPTH_RESOLUTION);
        let uniform = crate::counters::buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some("dynamic GI volume"),
                size: std::mem::size_of::<VolumeUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        let moving_bounds = crate::counters::buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some("dynamic GI moving bounds"),
                size: 2 * MOST_MOVING_BOUNDS as u64 * std::mem::size_of::<BoundsUniform>() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        let variance = storage_buffer(
            device,
            "dynamic GI irradiance estimators",
            count * irradiance_texels * layout::VARIANCE_WORDS as u64 * 4,
        );
        let probe_inconsistency =
            storage_buffer(device, "dynamic GI probe inconsistency", count * 4);
        let depth_history =
            storage_buffer(device, "dynamic GI depth history", count * depth_texels * 4);
        let probe_states = storage_buffer(device, "dynamic GI probe states", count * 16);
        let ray_counts = storage_buffer(device, "dynamic GI ray counts", count * 4);
        let traced_probes = storage_buffer(device, "dynamic GI traced probes", count * 8);
        let convergence = crate::counters::buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some("dynamic GI convergence"),
                size: CONVERGENCE_BYTES,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            },
        );
        let allocation = crate::counters::buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some("dynamic GI ray allocation"),
                size: allocation_bytes(count),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            },
        );
        let buffers = Buffers {
            uniform,
            moving_bounds,
            variance,
            probe_inconsistency,
            depth_history,
            probe_states,
            ray_counts,
            traced_probes,
            convergence,
            allocation,
        };
        buffers.volume(
            device,
            layouts,
            (probes, ledger, layer),
            (installed, 0),
            max_rays,
        )
    }

    /// These probes in layer `layer` of another probe texture, `probes`,
    /// which a frame copies their texels to: the same buffers, bound with
    /// that layer, that stack's `ledger` and rays of their own for at most
    /// `max_rays` a probe.
    /// This volume stays as it is, so a frame that abandons the other
    /// leaves it whole.
    pub fn continued(
        &self,
        device: &wgpu::Device,
        layouts: &Layouts,
        (probes, ledger, layer): (&wgpu::TextureView, &wgpu::Buffer, u32),
        max_rays: u32,
    ) -> Self {
        self.buffers.clone().volume(
            device,
            layouts,
            (probes, ledger, layer),
            (self.installed, self.frame),
            max_rays,
        )
    }

    /// Makes its rays' textures again for at most `max_rays` a probe: they
    /// hold nothing from frame to frame.
    pub fn set_max_rays(&mut self, device: &wgpu::Device, layouts: &Layouts, max_rays: u32) {
        self.rays = self.buffers.rays(
            device,
            layouts,
            (&self.probes, &self.ledger),
            self.installed.probes,
            max_rays,
        );
        self.max_rays = max_rays;
    }

    /// The width and height its probes take of its layer.
    pub fn extent(&self) -> wgpu::Extent3d {
        let [width, height] = layout::texture_size(self.installed.probes);
        wgpu::Extent3d {
            width: width as u32,
            height: height as u32,
            depth_or_array_layers: 1,
        }
    }
}

impl Buffers {
    /// The volume of these buffers in layer `layer` of `probes`, with its
    /// stack's `ledger`, placed as `installed` at frame `frame`.
    fn volume(
        self,
        device: &wgpu::Device,
        layouts: &Layouts,
        (probes, ledger, layer): (&wgpu::TextureView, &wgpu::Buffer, u32),
        (installed, frame): (InstalledVolume, u32),
        max_rays: u32,
    ) -> Volume {
        let probes = probe_layer(probes, layer);
        let rays = self.rays(
            device,
            layouts,
            (&probes, ledger),
            installed.probes,
            max_rays,
        );
        Volume {
            installed,
            frame,
            max_rays,
            probes,
            ledger: ledger.clone(),
            buffers: self,
            rays,
        }
    }

    /// The rays' textures for a lattice of `lattice` at `max_rays` a probe
    /// (`ray_texels`), and the groups that bind them with the volume's
    /// buffers, its layer `probes` and its stack's `ledger`.
    fn rays(
        &self,
        device: &wgpu::Device,
        layouts: &Layouts,
        (probes, ledger): (&wgpu::TextureView, &wgpu::Buffer),
        lattice: [u32; 3],
        max_rays: u32,
    ) -> Rays {
        let size = layout::ray_texture_size(ray_texels(lattice, max_rays));
        let list = texture(
            device,
            "dynamic GI ray list",
            size,
            wgpu::TextureFormat::Rg32Uint,
        );
        let results = texture(
            device,
            "dynamic GI ray results",
            size,
            wgpu::TextureFormat::Rgba32Uint,
        );
        let buffer = buffer_entry;
        let view = view_entry;
        let group = |label, layout, entries: &[wgpu::BindGroupEntry]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries,
            })
        };
        Rays {
            allocate: group(
                "dynamic GI allocation",
                &layouts.allocate,
                &[
                    buffer(0, &self.uniform),
                    buffer(1, &self.probe_inconsistency),
                    buffer(2, &self.probe_states),
                    buffer(3, &self.ray_counts),
                    buffer(4, &self.allocation),
                    buffer(6, &self.traced_probes),
                    buffer(7, &self.moving_bounds),
                    buffer(8, &self.convergence),
                    buffer(9, ledger),
                ],
            ),
            list_rays: group(
                "dynamic GI list rays",
                &layouts.list_rays,
                &[
                    buffer(0, &self.uniform),
                    buffer(1, &self.probe_states),
                    buffer(2, &self.ray_counts),
                    buffer(3, &self.traced_probes),
                    buffer(4, &self.allocation),
                    view(5, &list),
                ],
            ),
            update: group(
                "dynamic GI blend",
                &layouts.update,
                &[
                    buffer(0, &self.uniform),
                    buffer(1, &self.ray_counts),
                    view(2, &results),
                    buffer(3, &self.variance),
                    buffer(4, &self.depth_history),
                    buffer(5, &self.probe_states),
                    view(6, probes),
                    buffer(7, &self.traced_probes),
                    buffer(8, &self.convergence),
                    buffer(9, &self.allocation),
                    buffer(10, &self.probe_inconsistency),
                ],
            ),
            list,
            results,
        }
    }
}
