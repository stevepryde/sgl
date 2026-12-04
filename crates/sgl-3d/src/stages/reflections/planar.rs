//! Planar reflections' composite (the architecture's Reflections): the
//! frame's method result with each planar reflector's picture written over
//! the reflector's surfaces, which composition then takes as it takes a
//! screen-space method's. The pictures are the view's reflected views'
//! composites, rendered earlier in the frame (`renderer::reflected`).
use crate::content::identity::PlanarReflectorId;
use crate::shading;
use crate::shading::gbuffer;
use crate::shading::planar_coverage;
use crate::view::cached_group::CachedGroup;
use crate::view::compile::{Compiled, Creation, Creator, SharedModule};
use crate::view::frame::FrameContext;
use crate::view::pipelines::GeometryPass;
use crate::view::reflected_camera::{self, Rect};
use crate::view::targets::target;
use glam::{Mat4, Vec2, Vec4};

pub(crate) static PLANAR: shading::Module = shading::Module {
    name: "planar_reflections",
    source: sgl_post_fx::embed_wgsl!("planar.wgsl"),
    deps: &[
        &shading::GBUFFER,
        &shading::PLANAR_COVERAGE,
        &shading::FULLSCREEN_VS,
    ],
};
/// The entry point the picture pass's pipeline is created with, beside
/// `shading::FULLSCREEN_VS_ENTRY`.
pub(crate) const PICTURE_ENTRY: &str = "planar_fs";

/// A planar reflector's picture for the view that shows it: the reflected
/// view's composite, scene-referred radiance before exposure, and its
/// depth, with where a world point lies in them.
pub(crate) struct Picture {
    pub reflector: PlanarReflectorId,
    pub color: wgpu::TextureView,
    pub depth: wgpu::TextureView,
    /// The reflected view's unclipped projection times its view.
    pub picture_from_world: Mat4,
    /// From the picture's clip space, with its device depth, to world: the
    /// inverse of the reflected view's raster projection times its view.
    pub world_from_picture: Mat4,
    /// The reflector's plane (unit normal, d).
    pub plane: Vec4,
    /// The bounds of the reflector's surfaces in the viewer's image.
    pub bounds: Rect,
    /// The width, as a share of each of the picture's sides, of the border
    /// a lookup fades across (`reflected_camera::Crop::fade`).
    pub fade: Vec2,
}

/// `PlanarParameters` in planar.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct PlanarParameters {
    world_from_clip: [[f32; 4]; 4],
    picture_from_world: [[f32; 4]; 4],
    world_from_picture: [[f32; 4]; 4],
    plane: [f32; 4],
    eye: [f32; 3],
    padding: f32,
    fade: [f32; 2],
    place: u32,
    tail: u32,
}

/// The picture pass's pipeline: over its target unblended, so a
/// reflector's surface holds its picture and nothing of what the target
/// held there.
fn pipeline(creator: &Creator<'_>, shader: &SharedModule) -> Creation<wgpu::RenderPipeline> {
    let shader = shader.get(creator.device());
    creator.render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("planar reflection"),
        layout: None,
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(shading::FULLSCREEN_VS_ENTRY),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(PICTURE_ENTRY),
            compilation_options: Default::default(),
            targets: &[Some(gbuffer::COLOR.into())],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// One picture a frame shows, in the order it shows them: its parameters
/// and its group, kept from frame to frame.
struct Slot {
    parameters: wgpu::Buffer,
    group: CachedGroup,
}

/// The planar method, held by a view's reflections while a frame of it
/// shows a planar reflector, in two operations with the screen-space method
/// run between them: `mark` draws the planar coverage mask, which the
/// method's inputs read to leave a reflector's surface untraced, and
/// `encode` writes each picture over its reflector's surfaces in the
/// method's result, in place.
///
/// Reads: the surface depth, the opaque depth, the G-buffer's normal and
/// material, the camera's opaque sets of each reflector's materials, each
/// picture and its depth.
/// Writes: its coverage mask; each picture into the screen-space method's
/// result, or, in a frame without one, into a result of its own.
/// Timing group: `planar reflection`.
/// History: none.
pub(crate) struct Planar {
    picture: Compiled<wgpu::RenderPipeline>,
    shader: SharedModule,
    sampler: wgpu::Sampler,
    /// Its targets, in frames that show a picture: released while the
    /// view only keeps its reflected views, which take a fraction of a
    /// millisecond to make again where the pipeline takes milliseconds.
    targets: Option<Targets>,
    slots: Vec<Slot>,
}

/// The planar method's targets, at the view's render size.
struct Targets {
    size: [u32; 2],
    /// The planar coverage mask (`shading::planar_coverage`).
    coverage: wgpu::TextureView,
    /// The frame's method result in a frame without a screen-space method,
    /// whose result is the frame's otherwise: nothing, with each picture
    /// over its reflector's surfaces.
    result: Option<wgpu::TextureView>,
}

impl Planar {
    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced (#1007); the next frame that runs it makes them
    /// again.
    pub fn forget_inputs(&mut self) {
        for slot in &mut self.slots {
            slot.group.forget();
        }
    }

    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            picture: Compiled::default(),
            shader: SharedModule::composed("planar reflections", &PLANAR),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("planar reflection picture"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            targets: None,
            slots: Vec::new(),
        }
    }

    /// Releases its targets, and the groups that bind them, keeping its
    /// pipeline: the view shows no picture in this frame.
    pub fn release_targets(&mut self) {
        self.targets = None;
        for slot in &mut self.slots {
            slot.group.forget();
        }
    }

    /// Its own result, which it holds only in a frame without a
    /// screen-space method.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn own_result(&self) -> Option<&wgpu::TextureView> {
        self.targets.as_ref()?.result.as_ref()
    }

    /// The planar coverage mask of a frame that shows `pictures`, at most
    /// `planar_coverage::PLACES` of them, drawn before the screen-space
    /// method's inputs: in one pass over the surface depth, tested equal,
    /// the camera's opaque sets of the materials that name each picture's
    /// reflector, each marked with its picture's place
    /// (`GeometryPass::PlanarCoverage`). Under a blended receiver the
    /// surface is the receiver's, and nothing is marked. A planning pass
    /// (`Renderer::compile`) draws it too, which asks for its geometry
    /// pipelines.
    pub fn mark(&mut self, ctx: &mut FrameContext<'_>, pictures: &[Picture]) -> &wgpu::TextureView {
        let size = ctx.sizes.render;
        if self
            .targets
            .as_ref()
            .is_none_or(|targets| targets.size != size)
        {
            self.targets = Some(Targets {
                size,
                coverage: target(
                    ctx.device,
                    "planar reflection coverage",
                    size,
                    planar_coverage::FORMAT,
                ),
                result: None,
            });
            for slot in &mut self.slots {
                slot.group.forget();
            }
        }
        let targets = self.targets.as_ref().expect("the targets were made");
        let scene = ctx.scene;
        let mut coverage = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("planar reflector coverage"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &targets.coverage,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: ctx.surface.depth,
                depth_ops: None,
                stencil_ops: None,
            }),
            timestamp_writes: ctx.timing.and_then(|t| t.render_pass("planar reflection")),
            ..Default::default()
        });
        coverage.set_bind_group(0, ctx.bindings.camera_lit(), &[]);
        for (index, picture) in pictures.iter().enumerate() {
            coverage.set_blend_constant(planar_coverage::place(index));
            ctx.views.camera.list.draw_materials(
                scene,
                ctx.pipelines,
                &mut coverage,
                GeometryPass::PlanarCoverage,
                &|material| {
                    scene.drawn_material(material).values.planar_reflector
                        == Some(picture.reflector)
                },
            );
        }
        &targets.coverage
    }

    /// The frame's method result, after `mark` and the screen-space
    /// method: `method`, that method's result at the render size, with
    /// each of `pictures` written over the surfaces the coverage mask
    /// holds its place at, in place, in one pass, each within its
    /// reflector's bounds on screen; without a method, a result of the
    /// planar method's own that holds nothing elsewhere. A planning pass
    /// whose pipeline is compiling writes no picture.
    pub fn encode(
        &mut self,
        ctx: &mut FrameContext<'_>,
        pictures: &[Picture],
        method: Option<&wgpu::TextureView>,
    ) -> wgpu::TextureView {
        let device = ctx.device;
        let shader = &self.shader;
        let picture_pipeline = self
            .picture
            .get(ctx.compiler, "planar reflection", || {
                let shader = shader.clone();
                move |creator: &Creator<'_>| pipeline(creator, &shader)
            })
            .cloned();
        while let Some(picture) = picture_pipeline
            .as_ref()
            .filter(|_| self.slots.len() < pictures.len())
        {
            self.slots.push(Slot {
                parameters: crate::counters::buffer(
                    device,
                    &wgpu::BufferDescriptor {
                        label: Some("planar reflection parameters"),
                        size: size_of::<PlanarParameters>() as u64,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    },
                ),
                group: CachedGroup::new(picture.get_bind_group_layout(0)),
            });
        }
        // A picture the frame no longer shows lets go of its views.
        for slot in self.slots.iter_mut().skip(pictures.len()) {
            slot.group.forget();
        }
        let camera = ctx.views.reflection_camera;
        let targets = self.targets.as_mut().expect("`mark` made the targets");
        let size = targets.size;
        // A result of its own only in a frame without a method.
        let result = match method {
            Some(method) => {
                targets.result = None;
                method.clone()
            }
            None => targets
                .result
                .get_or_insert_with(|| {
                    target(device, "planar reflection result", size, gbuffer::COLOR)
                })
                .clone(),
        };
        if picture_pipeline.is_some() {
            for (index, picture) in pictures.iter().enumerate() {
                crate::counters::write_buffer(
                    ctx.queue,
                    &self.slots[index].parameters,
                    0,
                    bytemuck::bytes_of(&PlanarParameters {
                        world_from_clip: camera.inverse_view_proj,
                        picture_from_world: picture.picture_from_world.to_cols_array_2d(),
                        world_from_picture: picture.world_from_picture.to_cols_array_2d(),
                        plane: picture.plane.to_array(),
                        eye: [
                            camera.camera_position[0],
                            camera.camera_position[1],
                            camera.camera_position[2],
                        ],
                        padding: 0.,
                        fade: picture.fade.to_array(),
                        place: index as u32 + 1,
                        tail: 0,
                    }),
                );
            }
        }
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("planar reflection"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &result,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    // The method's result stays wherever no picture is
                    // written.
                    load: match method {
                        Some(_) => wgpu::LoadOp::Load,
                        None => wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    },
                    store: wgpu::StoreOp::Store,
                },
            })],
            timestamp_writes: ctx.timing.and_then(|t| t.render_pass("planar reflection")),
            ..Default::default()
        });
        let Some(picture_pipeline) = &picture_pipeline else {
            return result.clone();
        };
        let texture = wgpu::BindingResource::TextureView;
        pass.set_pipeline(picture_pipeline);
        for (picture, Slot { parameters, group }) in pictures.iter().zip(&mut self.slots) {
            let resources = [
                (0, parameters.as_entire_binding()),
                (1, texture(&targets.coverage)),
                (2, texture(&ctx.targets.depth)),
                (3, texture(&ctx.targets.normal)),
                (4, texture(&ctx.targets.material)),
                (5, texture(&picture.color)),
                (6, texture(&picture.depth)),
                (7, wgpu::BindingResource::Sampler(&self.sampler)),
            ];
            let group = group.get(device, "planar reflection", &resources);
            // The reflector's bounds on screen, a texel wider.
            let [(x, columns), (y, rows)] = reflected_camera::texels(picture.bounds, size);
            pass.set_scissor_rect(x, y, columns, rows);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        }
        drop(pass);
        result
    }
}

#[cfg(test)]
pub(crate) fn mirrors() -> [crate::shading::layout_tests::Mirror; 1] {
    use crate::shading::layout_tests::mirror;
    [mirror!(
        "planar_reflections",
        "PlanarParameters",
        PlanarParameters,
        [
            world_from_clip,
            picture_from_world,
            world_from_picture,
            plane,
            eye,
            fade,
            place,
        ]
    )]
}
