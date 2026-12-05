//! PROVENANCE.md DFX-67, AR-14: once warmed, the effects' frames make no
//! bind groups, buffers or textures, and the groups they keep let go of a
//! caller's views when the caller replaces them. Oracles: wgpu's own count
//! of the device's resources (`wgpu::Instance::generate_report`), and the
//! count of groups made by `PostFXRenderTechnique::bind_group`, through
//! which every group the effects make passes.
use crate::post_fx_context::{self, FrameDesc, PostFXContext};
use crate::render_technique::BIND_GROUPS_MADE;
use crate::screen_space_reflection::{self, ScreenSpaceReflection};
use crate::structures::{CameraAttribs, ScreenSpaceReflectionAttribs, TemporalAntiAliasingAttribs};
use crate::temporal_anti_aliasing::{self, NeighborhoodMotion, TemporalAntiAliasing};
use std::cell::Cell;

fn bind_groups_made() -> usize {
    BIND_GROUPS_MADE.with(Cell::get)
}

fn device() -> Option<(wgpu::Instance, wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::default();
    let required = std::env::var("SGL_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0");
    match pollster::block_on(instance.request_adapter(&Default::default())) {
        Ok(adapter) => {
            let (device, queue) =
                pollster::block_on(adapter.request_device(&Default::default())).unwrap();
            Some((instance, device, queue))
        }
        Err(error) => {
            assert!(
                !required,
                "SGL_REQUIRE_GPU is set but no adapter exists: {error}"
            );
            None
        }
    }
}

/// The device's live resources of each kind the effects make.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Live {
    bind_groups: usize,
    buffers: usize,
    textures: usize,
    texture_views: usize,
    samplers: usize,
}

fn live(instance: &wgpu::Instance) -> Live {
    let report = instance.generate_report().unwrap();
    let hub = report.hub_report();
    Live {
        bind_groups: hub.bind_groups.num_allocated,
        buffers: hub.buffers.num_allocated,
        textures: hub.textures.num_allocated,
        texture_views: hub.texture_views.num_allocated,
        samplers: hub.samplers.num_allocated,
    }
}

/// The motion reach's tile, in input pixels.
const TILE: u32 = 8;

/// A caller's views of one size: what the effects read.
struct Inputs {
    size: [u32; 2],
    color: wgpu::TextureView,
    normal: wgpu::TextureView,
    material: wgpu::TextureView,
    motion: wgpu::TextureView,
    /// Alternating frame to frame, as SGL3D's are.
    depth: [wgpu::TextureView; 2],
    masks: [wgpu::TextureView; 2],
    reach: wgpu::TextureView,
}

impl Inputs {
    /// The textures `new` makes.
    const TEXTURES: usize = 9;

    fn new(device: &wgpu::Device, queue: &wgpu::Queue, size: [u32; 2]) -> Self {
        let view = |size: [u32; 2], format: wgpu::TextureFormat| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let inputs = Self {
            size,
            color: view(size, wgpu::TextureFormat::Rgba16Float),
            normal: view(size, wgpu::TextureFormat::Rgba16Float),
            material: view(size, wgpu::TextureFormat::R8Unorm),
            motion: view(size, wgpu::TextureFormat::Rgba16Float),
            depth: std::array::from_fn(|_| view(size, wgpu::TextureFormat::Depth32Float)),
            masks: std::array::from_fn(|_| view(size, wgpu::TextureFormat::R8Unorm)),
            reach: view(
                size.map(|side| side.div_ceil(TILE)),
                wgpu::TextureFormat::Rg16Float,
            ),
        };
        // Defined contents: colours cleared to 0, depths to the far plane.
        let mut encoder = device.create_command_encoder(&Default::default());
        for color in [
            &inputs.color,
            &inputs.normal,
            &inputs.material,
            &inputs.motion,
            &inputs.masks[0],
            &inputs.masks[1],
            &inputs.reach,
        ] {
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
        }
        for depth in &inputs.depth {
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }
        queue.submit([encoder.finish()]);
        inputs
    }
}

/// The effects SGL3D runs together, with the paths that bind the most:
/// half-resolution SSR and motion-adaptive TAA with both responsive masks
/// and the neighbourhood motion.
struct Effects {
    context: PostFXContext,
    ssr: ScreenSpaceReflection,
    taa: TemporalAntiAliasing,
}

const TAA_FLAGS: temporal_anti_aliasing::FeatureFlags =
    temporal_anti_aliasing::FeatureFlags::MOTION_ADAPTIVE_HISTORY;
const SSR_FLAGS: screen_space_reflection::FeatureFlags =
    screen_space_reflection::FeatureFlags::HALF_RESOLUTION;

impl Effects {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self {
            context: PostFXContext::new(
                device,
                queue,
                post_fx_context::CreateInfo {
                    transition_duration: 0.,
                },
            ),
            ssr: ScreenSpaceReflection::new(device),
            taa: TemporalAntiAliasing::new(device),
        }
    }

    /// Prepares frame `index` of `inputs`.
    fn prepare(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &Inputs,
        index: u32,
    ) {
        let desc = FrameDesc {
            index,
            width: inputs.size[0],
            height: inputs.size[1],
            output_width: inputs.size[0],
            output_height: inputs.size[1],
        };
        self.context.prepare_resources(
            device,
            &desc,
            post_fx_context::FeatureFlags::REVERSED_DEPTH,
        );
        self.taa
            .prepare_resources(device, encoder, &self.context, TAA_FLAGS, 0);
        self.ssr
            .prepare_resources(device, encoder, &mut self.context, SSR_FLAGS);
    }

    /// Frame `index` of `inputs`: the context, SSR, then TAA. Whether both
    /// effects drew theirs, not a placeholder: TAA does from its second
    /// frame.
    fn frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        inputs: &Inputs,
        index: u32,
    ) -> bool {
        let mut encoder = device.create_command_encoder(&Default::default());
        self.prepare(device, &mut encoder, inputs, index);
        let [width, height] = inputs.size.map(|side| side as f32);
        let mut camera = CameraAttribs {
            f4_viewport_size: [width, height, 1. / width, 1. / height],
            ui_frame_index: index,
            ..Default::default()
        };
        camera.set_clip_planes(f32::INFINITY, 0.1);
        let current = &inputs.depth[(index & 1) as usize];
        self.context
            .execute(&mut post_fx_context::RenderAttributes {
                device,
                queue,
                device_context: &mut encoder,
                curr_depth_buffer_srv: current,
                prev_depth_buffer_srv: &inputs.depth[(index.wrapping_add(1) & 1) as usize],
                curr_camera: Some(&camera),
                prev_camera: Some(&camera),
                camera_attribs_cb: None,
                pass_timestamps: None,
            });
        let ssr = self
            .ssr
            .execute(&mut screen_space_reflection::RenderAttributes {
                device,
                queue,
                device_context: &mut encoder,
                post_fx_context: &mut self.context,
                color_buffer_srv: &inputs.color,
                depth_buffer_srv: current,
                normal_buffer_srv: &inputs.normal,
                material_buffer_srv: &inputs.material,
                motion_vectors_srv: &inputs.motion,
                ssr_attribs: &ScreenSpaceReflectionAttribs::default(),
                pass_timestamps: None,
                reset_accumulation: false,
                frame_time: 1. / 60.,
            });
        let masks = [&inputs.masks[0], &inputs.masks[1]];
        let taa = self
            .taa
            .execute(&mut temporal_anti_aliasing::RenderAttributes {
                device,
                queue,
                device_context: &mut encoder,
                post_fx_context: &mut self.context,
                color_buffer_srv: &inputs.color,
                depth_buffer_srv: current,
                motion_vectors_srv: &inputs.motion,
                responsive_masks: &masks,
                neighborhood_motion: Some(NeighborhoodMotion {
                    srv: &inputs.reach,
                    tile_size: TILE,
                }),
                taa_attribs: &TemporalAntiAliasingAttribs::default(),
                accumulation_buffer_idx: 0,
                pass_timestamps: None,
            });
        queue.submit([encoder.finish()]);
        let ready = screen_space_reflection::PostFxExecutionStatus::Ready;
        ssr == ready && taa == ready
    }

    fn forget_inputs(&mut self) {
        self.context.forget_inputs();
        self.ssr.forget_inputs();
        self.taa.forget_inputs();
    }
}

// Defect: a pass making its bind group, or anything else, every frame
// (before DFX-67: the context's reprojected depth, blue noise and depth
// copy, and TAA's resolve). After two frames of both effects, one of each
// parity (TAA draws a placeholder in its first), every later frame binds
// what one of them bound: it must make no bind group and leave the
// device's count of every kind of resource as it was.
#[test]
fn warmed_frames_make_no_bind_groups_or_resources() {
    let Some((instance, device, queue)) = device() else {
        return;
    };
    let inputs = Inputs::new(&device, &queue, [64, 48]);
    let mut effects = Effects::new(&device, &queue);
    for index in 0..3 {
        effects.frame(&device, &queue, &inputs, index);
    }
    let (warmed, made) = (live(&instance), bind_groups_made());
    for index in 3..8 {
        assert!(effects.frame(&device, &queue, &inputs, index));
        assert_eq!(
            (live(&instance), bind_groups_made() - made),
            (warmed, 0),
            "frame {index}"
        );
    }
}

// Defect: a kept bind group holding a caller's view it no longer binds, so
// a replaced view's texture lives on (#1007). Once a resize has run two
// frames, one of each parity, the device must hold as many textures and
// views as before it: the caller's of the new size replace its old ones,
// as the effects' do theirs (the sizes give SSR's depth hierarchy as many
// mips). And `forget_inputs` must let go of every view
// of the caller's: once the caller drops its views, the device holds
// `Inputs::TEXTURES` fewer textures.
#[test]
fn replaced_views_are_let_go() {
    let Some((instance, device, queue)) = device() else {
        return;
    };
    let mut effects = Effects::new(&device, &queue);
    let inputs = Inputs::new(&device, &queue, [64, 48]);
    for index in 0..3 {
        effects.frame(&device, &queue, &inputs, index);
    }
    let before = live(&instance);
    drop(inputs);
    let inputs = Inputs::new(&device, &queue, [96, 40]);
    for index in 3..5 {
        assert!(effects.frame(&device, &queue, &inputs, index));
    }
    let resized = live(&instance);
    assert_eq!(
        (resized.textures, resized.texture_views),
        (before.textures, before.texture_views),
        "after a resize"
    );

    effects.forget_inputs();
    drop(inputs);
    let forgotten = live(&instance);
    assert_eq!(
        (forgotten.textures, forgotten.texture_views),
        (
            resized.textures - Inputs::TEXTURES,
            resized.texture_views - Inputs::TEXTURES
        ),
        "after forget_inputs"
    );
    // The next frame makes what it needs again.
    let inputs = Inputs::new(&device, &queue, [96, 40]);
    for index in 5..7 {
        assert!(effects.frame(&device, &queue, &inputs, index));
    }
    assert_eq!(live(&instance), resized, "two frames after forget_inputs");
}
