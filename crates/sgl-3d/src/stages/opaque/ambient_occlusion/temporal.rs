//! DiligentFX SSAO temporal accumulation; private to the opaque stage.
use crate::view::compile::{Creation, Creator};
use crate::{
    settings::AmbientOcclusionQuality,
    view::{
        cached_group::CachedGroup,
        history::{HistoryFrame, Kept, StageRun},
        targets::{AMBIENT_VISIBILITY_FORMAT, AmbientVisibility},
    },
};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    size: [u32; 2],
    jitter_delta: [f32; 2],
    depth_unpack: [f32; 2],
    reset: u32,
    padding: u32,
}
/// What a frame keeps of each pixel, in the formats its three targets take
/// (`Kept` in temporal.wgsl): the accumulated visibility, which is also the
/// stage's output, the receiver's view depth, and the packed ReBLUR
/// fast-history anti-lag state (`fast`, `deviation`, `count` in `R32Uint`).
/// Twelve bytes a pixel (24 B/px for the pair).
const VISIBILITY_FORMAT: wgpu::TextureFormat = AMBIENT_VISIBILITY_FORMAT;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const CHART_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
/// One half of the history pair.
struct History {
    visibility: wgpu::TextureView,
    depth: wgpu::TextureView,
    chart: wgpu::TextureView,
}
struct Targets {
    size: [u32; 2],
    history: [History; 2],
    /// The half the last encoded frame wrote.
    current: usize,
}
pub(super) struct Temporal {
    pipeline: wgpu::ComputePipeline,
    groups: [CachedGroup; 2],
    params: wgpu::Buffer,
    targets: Option<Targets>,
    /// The run, quality and radius of the last finished frame's
    /// accumulation; another quality or radius restarts it.
    history: Kept<(StageRun, AmbientOcclusionQuality, f32)>,
}
impl Temporal {
    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced (#1007); the next frame that runs it makes them
    /// again.
    pub fn forget_inputs(&mut self) {
        self.groups.iter_mut().for_each(CachedGroup::forget);
    }

    pub fn new(creator: &Creator<'_>) -> Creation<Self> {
        let device = creator.device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("AO temporal accumulation"),
            source: wgpu::ShaderSource::Wgsl(sgl_post_fx::embed_wgsl!("temporal.wgsl").into()),
        });
        let pipeline = creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("AO temporal accumulation"),
            layout: None,
            module: &module,
            entry_point: Some("resolve"),
            compilation_options: Default::default(),
            cache: None,
        });
        let params = crate::counters::buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some("AO temporal parameters"),
                size: std::mem::size_of::<Params>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        // Its groups' layout is the pipeline's, so they are made once it is.
        pipeline.map(|pipeline| Self {
            groups: std::array::from_fn(|_| CachedGroup::new(pipeline.get_bind_group_layout(0))),
            pipeline,
            params,
            targets: None,
            history: Kept::default(),
        })
    }
    /// Settles the last render's history: see `Kept::settle`.
    pub fn settle(&mut self, finished: bool) {
        self.history.settle(finished);
    }
    /// The visibility the last encoded frame accumulated.
    pub fn output(&self) -> Option<AmbientVisibility<'_>> {
        let targets = self.targets.as_ref()?;
        Some(AmbientVisibility {
            view: &targets.history[targets.current].visibility,
            half: targets.current,
        })
    }
    /// The bytes a pixel takes in the targets it holds, both halves.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn bytes_per_pixel(&self) -> Option<u32> {
        let targets = self.targets.as_ref()?;
        let texel = |view: &wgpu::TextureView| view.texture().format().block_copy_size(None);
        targets
            .history
            .iter()
            .flat_map(|half| [&half.visibility, &half.depth, &half.chart])
            .map(texel)
            .sum()
    }
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        ao: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        motion: &wgpu::TextureView,
        history: HistoryFrame,
        quality: AmbientOcclusionQuality,
        radius: f32,
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let size = [depth.texture().width(), depth.texture().height()];
        let resized = self.targets.as_ref().is_none_or(|t| t.size != size);
        if resized {
            let make = |name, format| {
                crate::view::targets::target_with_usage(
                    device,
                    name,
                    size,
                    format,
                    wgpu::TextureUsages::STORAGE_BINDING,
                )
            };
            self.targets = Some(Targets {
                size,
                history: std::array::from_fn(|_| History {
                    visibility: make("AO accumulated visibility", VISIBILITY_FORMAT),
                    depth: make("AO history depth", DEPTH_FORMAT),
                    chart: make("AO history chart", CHART_FORMAT),
                }),
                current: 0,
            });
            self.history.forget();
        }
        // History continues from the last finished frame where the pass ran
        // at this quality and radius (F-4, AO-10).
        let last = self.history.last();
        let continues = history.valid && last.is_some_and(|&(_, q, r)| q == quality && r == radius);
        let run = StageRun::after(last.map(|(run, ..)| run), continues);
        self.history.leave((run, quality, radius));
        let reset = run.count == 0;
        let current = run.current;
        let previous = history.previous_camera.unwrap_or(history.camera);
        let params = Params {
            size,
            jitter_delta: [
                (previous.jitter[0] - history.camera.jitter[0]) * 0.5,
                (history.camera.jitter[1] - previous.jitter[1]) * 0.5,
            ],
            depth_unpack: [
                history.camera.projection.w_axis.z,
                history.camera.projection.z_axis.z,
            ],
            reset: u32::from(reset),
            padding: 0,
        };
        crate::counters::write_buffer(queue, &self.params, 0, bytemuck::bytes_of(&params));
        let t = self.targets.as_mut().unwrap();
        t.current = current;
        let (previous, kept) = (&t.history[1 - current], &t.history[current]);
        let group = self.groups[current].get(
            device,
            "AO temporal accumulation",
            &[
                (0, self.params.as_entire_binding()),
                super::texture_entry(1, ao),
                super::texture_entry(2, depth),
                super::texture_entry(3, motion),
                super::texture_entry(4, &previous.visibility),
                super::texture_entry(5, &previous.depth),
                super::texture_entry(6, &previous.chart),
                super::texture_entry(7, &kept.visibility),
                super::texture_entry(8, &kept.depth),
                super::texture_entry(9, &kept.chart),
            ],
        );
        super::dispatch(
            encoder,
            &self.pipeline,
            group,
            size.map(|s| s.div_ceil(8)),
            timing,
        );
    }
}
