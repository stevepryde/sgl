//! Capture-only adaptation of three.js r187 (7e89746, MIT),
//! examples/jsm/postprocessing/SSAARenderPass.js. See post/smaa/LICENSE-three.txt.
//! The final draw updates and resolves the mean. RGBA32F render attachments and
//! unfiltered loads work without float blending, filterability or storage
//! buffer size extensions on WebGPU. No per-sample uniform upload.
use crate::shading::{self, gbuffer::COLOR};
use crate::view::cached_group::CachedGroup;
use crate::view::capture::Phase;
use crate::view::compile::{Compiled, Creation, Creator};
use crate::view::frame::FrameContext;
use crate::view::targets::{attachment, target};

const MEAN: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
static SHADER: shading::Module = shading::Module {
    name: "capture accumulation",
    source: sgl_post_fx::embed_wgsl!("accumulate.wgsl"),
    deps: &[&shading::FULLSCREEN, &shading::SCENE_COLOR],
};

struct Programs {
    add: wgpu::RenderPipeline,
    resolve: wgpu::RenderPipeline,
    inputs: CachedGroup,
}

impl Programs {
    fn new(creator: &Creator<'_>) -> Creation<Self> {
        let device = creator.device();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(SHADER.name),
            source: wgpu::ShaderSource::Wgsl(shading::compose(&[&SHADER]).into()),
        });
        let inputs = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(SHADER.name),
            entries: &[0, 1].map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(SHADER.name),
            bind_group_layouts: &[Some(&inputs)],
            immediate_size: 0,
        });
        let pipeline = |entry, format: wgpu::TextureFormat| {
            creator.render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("sample_vertex"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        pipeline("accumulate", MEAN)
            .zip(pipeline("resolve", COLOR))
            .map(move |(add, resolve)| Self {
                add,
                resolve,
                inputs: CachedGroup::new(inputs),
            })
    }
}

pub(crate) struct Accumulation {
    programs: Compiled<Programs>,
    means: [wgpu::TextureView; 2],
    pub resolved: wgpu::TextureView,
}

impl Accumulation {
    pub fn new(device: &wgpu::Device, size: [u32; 2]) -> Self {
        Self {
            programs: Compiled::default(),
            means: std::array::from_fn(|_| target(device, "capture mean", size, MEAN)),
            resolved: target(device, "capture HDR", size, COLOR),
        }
    }

    pub fn resize(&mut self, device: &wgpu::Device, size: [u32; 2]) {
        if let Some(programs) = self.programs.ready_mut() {
            programs.inputs.forget();
        }
        *self = Self {
            programs: std::mem::take(&mut self.programs),
            ..Self::new(device, size)
        };
    }

    pub fn encode(&mut self, ctx: &mut FrameContext<'_>, phase: Phase) {
        let Some(programs) = self
            .programs
            .get(ctx.compiler, SHADER.name, || Programs::new)
        else {
            return;
        };
        let write = phase.index as usize % 2;
        let (label, pipeline, output) = if phase.last {
            ("capture resolve", &programs.resolve, &self.resolved)
        } else {
            ("capture accumulate", &programs.add, &self.means[write])
        };
        let view = wgpu::BindingResource::TextureView;
        let group = programs.inputs.get(
            ctx.device,
            SHADER.name,
            &[
                (0, view(&ctx.targets.composite)),
                (1, view(&self.means[1 - write])),
            ],
        );
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[attachment(output)],
            timestamp_writes: ctx.timing.and_then(|t| t.render_pass(label)),
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, phase.index..phase.index + 1);
    }
}

// Run the actual update for the entire u16 budget in one dispatch. A
// sequential f32 sum of 65504 overflows the half-float resolve by 32768
// samples. The isolated final pulse also catches ignoring late samples.
#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn maximum_budget_preserves_constant_hdr_and_the_last_sample() {
    use crate::test_support;
    use wgpu::util::DeviceExt;
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let observation = r#"
@group(0) @binding(2) var<storage, read_write> result: vec4<f32>;
const MAX_SAMPLES = 65535u;
@compute @workgroup_size(1) fn observe() {
    let level = result.xyz;
    var value = level;
    // The entire public budget, including the first sample above.
    for (var count = 2u; count <= MAX_SAMPLES; count++) {
        let pulse = select(0., level.x, count == MAX_SAMPLES);
        value = update_mean(value, vec3(level.xy, pulse), count);
        if count == 32768u { result.w = value.x; }
    }
    result = vec4(value, result.w);
}
"#;
    let source = format!("{}{observation}", shading::compose(&[&SHADER]));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("observe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let result = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&[65504f32, 123.375, 0., 0.]),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 2,
            resource: result.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    queue.submit([encoder.finish()]);
    let values = test_support::read_words(&device, &queue, &result);
    let [bright, mid, pulse, halfway] = std::array::from_fn(|i| f32::from_bits(values[i]));
    assert_eq!([bright, mid, halfway], [65504., 123.375, 65504.]);
    assert!((pulse - 65504. / 65535.).abs() < 1e-6, "{pulse}");
}
