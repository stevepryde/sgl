//! What Crystal SSR traces from beside the surface's own depth and motion:
//! the traced lobe's normal and roughness (`traced_inputs.wgsl`), which one
//! dispatch packs from the G-buffer and the receiver layer in a frame it
//! runs in.
use crate::shading;
use crate::view::cached_group::CachedGroup;
use crate::view::compile::{Compiled, Compiler, Creator};
use crate::view::targets::{SharedTargets, Surface};

pub(crate) static TRACED_INPUTS: shading::Module = shading::Module {
    name: "post_fx_traced_inputs",
    source: sgl_post_fx::embed_wgsl!("traced_inputs.wgsl"),
    deps: &[&shading::GBUFFER, &shading::PLANAR_COVERAGE],
};
/// The entry point the pipeline is created with.
pub(crate) const PACK_ENTRY: &str = "pack_traced_inputs";
/// The pass's label and timing group.
pub(super) const PASS: &str = "SSR inputs";

struct Program {
    pipeline: wgpu::ComputePipeline,
    group: CachedGroup,
}

/// The packing program, and its target while Crystal SSR runs.
#[derive(Default)]
pub(super) struct TracedInputs {
    program: Compiled<Program>,
    normal_roughness: Option<wgpu::TextureView>,
}

impl TracedInputs {
    /// Lets go of the group that binds the view's targets.
    pub fn forget_inputs(&mut self) {
        if let Some(program) = self.program.ready_mut() {
            program.group.forget();
        }
    }

    /// Lets go of the target and of the group that binds it, in a frame
    /// Crystal SSR does not run in.
    pub fn release(&mut self) {
        self.normal_roughness = None;
        self.forget_inputs();
    }

    /// The traced lobe's world normal in RGB and its perceptual roughness
    /// in A, negative where no lobe is traced: SSR's normal and material
    /// inputs both. None where no frame since `release` encoded it.
    pub fn normal_roughness(&self) -> Option<&wgpu::TextureView> {
        self.normal_roughness.as_ref()
    }

    /// Packs `surface` over the G-buffer of `t`, untraced where `covered`,
    /// the frame's planar coverage mask, holds a reflector's surface.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        (device, compiler): (&wgpu::Device, &Compiler),
        encoder: &mut wgpu::CommandEncoder,
        t: &SharedTargets,
        (surface, covered): (Surface<'_>, &wgpu::TextureView),
        size: [u32; 2],
        timing: Option<&crate::timing::GpuTiming>,
    ) {
        let held = self.normal_roughness.as_ref().is_some_and(|view| {
            let texture = view.texture();
            [texture.width(), texture.height()] == size
        });
        if !held {
            self.normal_roughness = Some(target(device, size));
        }
        let output = self.normal_roughness.as_ref().expect("made above");
        // Not in a planning pass whose pipeline is still compiling.
        let Some(program) = self.program.get(compiler, PASS, || program) else {
            return;
        };
        let texture = wgpu::BindingResource::TextureView;
        let group = program.group.get(
            device,
            PASS,
            &[
                (0, texture(&t.normal)),
                (1, texture(&t.material)),
                (2, texture(&t.f0)),
                (3, texture(surface.depth)),
                (4, texture(&t.depth)),
                (5, texture(surface.receivers)),
                (6, texture(covered)),
                (7, texture(output)),
            ],
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(PASS),
            timestamp_writes: timing.and_then(|timing| timing.compute_pass(PASS)),
        });
        pass.set_pipeline(&program.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
    }
}

fn program(creator: &Creator<'_>) -> crate::view::compile::Creation<Program> {
    let module = creator
        .device()
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(PASS),
            source: wgpu::ShaderSource::Wgsl(shading::compose(&[&TRACED_INPUTS]).into()),
        });
    let pipeline = creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(PASS),
        layout: None,
        module: &module,
        entry_point: Some(PACK_ENTRY),
        compilation_options: Default::default(),
        cache: None,
    });
    // Its group's layout is the pipeline's, so it is made once that is.
    pipeline.map(|pipeline| Program {
        group: CachedGroup::new(pipeline.get_bind_group_layout(0)),
        pipeline,
    })
}

fn target(device: &wgpu::Device, size: [u32; 2]) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("traced normal and roughness"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}
