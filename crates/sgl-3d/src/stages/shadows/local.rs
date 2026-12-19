//! The local-light shadow atlas: every shadowed point and spot light's faces
//! in one 2D depth atlas, with each face's static casters cached.
//!
//! Lights that cast a shadow and reach the camera's view are placed in the
//! atlas by screen coverage (`atlas`, Godot's shadow atlas); lights it has
//! no room for keep only their unshadowed share on map receivers.
//! A point light has six cube faces, laid out as Wicked Engine lays them.
//! A spot light has one face, or the cube
//! faces its cone reaches when it is wider than a face (`shape`).
//!
//! Each face keeps a static layer in a second atlas of the same layout: its
//! static instances, drawn once (`cache`). A frame draws only the faces
//! whose content changed (`plan`). When only a face's moving casters did,
//! it copies the face's static layer and draws the moving casters over it;
//! when the layer is stale, the layer is drawn first; when the face's light
//! moved, the face draws every caster at once. A frame in which nothing a
//! face shows changed draws nothing, and so does one in which nothing reads
//! the atlas (`Effective::shadow_maps`), whose faces the next frame that
//! reads it draws.
//!
//! The atlases are created when a frame or probe capture first places a
//! shadow, before anything draws into them or a record places a shadow in
//! them, as Godot b130438 creates its shadow atlas's texture at its first
//! shadow pass (`LightStorage::_update_shadow_atlas`). Until then group 0
//! binds one depth texel for both, which no record places a shadow in. They
//! are kept while the atlas size holds, through frames without a shadowed
//! light, so no static layer is lost to a light that leaves and returns; a
//! change of size releases them, as Godot's `shadow_atlas_set_size` does.
//!
//! Each light's shadow record (`LocalShadowRecord`) is written only when it
//! changed: a light placed, re-placed, moved or left without a shadow. As
//! Bevy extracts a light to its render world only when what it shows changed
//! (`extract_lights`'s `Changed` filters, crates/bevy_pbr/src/render/light.rs
//! lines 333-436 at revision 9d120361303727a66b62f31f0d053793af62417a), the
//! stage compares each record with the one its buffer holds. A queued write
//! lands at the next submission whether or not the frame that queued it was
//! submitted or finished, so what the buffer holds follows the writes
//! queued, not the finished frames as the atlas's cache does.
//!
//! Reads: the scene's lights, instances, materials and static edits, the
//! camera. Writes: its faces' draw instances into the frame's
//! (`FrameViews::instances`), the frame atlas and the static atlas, and the
//! lights' shadow records, which group 0 binds.
//! Honours: the effective local lights.
//! Timing groups: `local shadow layers`, `local shadows`, `probe refresh shadows`.
pub(crate) mod atlas;
mod cache;
mod plan;
mod shape;
mod textures;

use crate::Scene;
use crate::shading::lights::LocalShadowRecord;
use crate::timing::GpuTiming;
use crate::view::bindings::{FrameBindings, RefreshGroups};
use crate::view::compile::{Compiled, Compiler, Creation, Creator, SharedModule};
use crate::view::draw_list::DrawInstances;
use crate::view::frame::FrameContext;
use crate::view::pipelines::{GeometryPass, GeometryPipelines};
use glam::{Mat4, Vec3};
pub(crate) use plan::ShadowFrame;
use plan::{Face, Work};
use std::sync::{Arc, Weak};
use textures::Atlases;

/// The last rendered frame's local-light shadows
/// (`View::local_shadow_stats`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LocalShadowStats {
    /// Lights admitted to the atlas, or all eligible local lights when
    /// traced shadows cover every reader and placement is skipped.
    pub shadowed: usize,
    /// Lights that cast a shadow and reach the camera's view, but for which
    /// the atlas had no room. Map receivers keep only the part of each
    /// light exempt from shadows (`1 - shadow_opacity`). A traced slot
    /// can still shadow the light on opaque camera surfaces.
    pub unshadowed: usize,
    /// Faces whose static layer was drawn.
    pub layers_drawn: usize,
    /// Faces drawn into the frame's atlas.
    pub faces_drawn: usize,
    /// Draws encoded into either atlas, clears and copies included.
    pub draws: usize,
}

/// The planned faces' view uniforms, in one buffer a face a `stride`, and
/// the shadow group 0 of each, which binds its uniform with the frame's. A
/// frame uploads every face's in one write (`FaceViews::upload`),
/// where a buffer a face took a write each; the buffer and groups grow to
/// the most faces a frame has planned.
struct FaceViews {
    buffer: Option<wgpu::Buffer>,
    stride: u64,
    groups: Vec<wgpu::BindGroup>,
    /// The upload's bytes, kept between frames (AR-14).
    staging: Vec<u8>,
}

impl FaceViews {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            buffer: None,
            stride: (std::mem::size_of::<crate::shading::uniforms::ViewUniform>() as u64)
                .next_multiple_of(u64::from(
                    device.limits().min_uniform_buffer_offset_alignment,
                )),
            groups: Vec::new(),
            staging: Vec::new(),
        }
    }

    /// Uploads the planned faces' views, in one write.
    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bindings: &FrameBindings,
        frame: &wgpu::Buffer,
        faces: &[Face],
    ) {
        if faces.is_empty() {
            return;
        }
        if self.groups.len() < faces.len() {
            let capacity = faces.len().next_power_of_two();
            let buffer = crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("local light shadow faces"),
                    size: capacity as u64 * self.stride,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            );
            self.groups = (0..capacity)
                .map(|index| {
                    bindings.shadow_group_at(
                        device,
                        FaceViews::binding(&buffer, self.stride, index),
                        frame,
                    )
                })
                .collect();
            self.buffer = Some(buffer);
        }
        let stride = self.stride as usize;
        self.staging.clear();
        self.staging.resize(faces.len() * stride, 0);
        for (face, bytes) in faces.iter().zip(self.staging.chunks_mut(stride)) {
            let uniform = bytemuck::bytes_of(&face.view.uniform);
            bytes[..uniform.len()].copy_from_slice(uniform);
        }
        crate::counters::write_buffer(queue, self.buffer.as_ref().unwrap(), 0, &self.staging);
    }

    /// Face `index`'s uniform in `buffer`.
    fn binding(buffer: &wgpu::Buffer, stride: u64, index: usize) -> wgpu::BufferBinding<'_> {
        wgpu::BufferBinding {
            buffer,
            offset: index as u64 * stride,
            size: wgpu::BufferSize::new(
                std::mem::size_of::<crate::shading::uniforms::ViewUniform>() as u64,
            ),
        }
    }
}

/// A planned probe capture's local-light shadows: the shadow records its
/// lit groups bind, and its faces' shadow groups 0, which bind the
/// capture's own frame uniform, so shader-driven casters are drawn at the
/// capture's time.
pub(crate) struct CaptureShadows {
    pub records: wgpu::Buffer,
    groups: Vec<wgpu::BindGroup>,
}

/// One atlas shared by all the renderer's live probes. A changed face
/// draws all its casters at once, so no second static atlas is needed.
pub(crate) struct RefreshShadows {
    borrowers: Vec<Weak<RefreshGroups>>,
    size: u32,
    atlas: Option<textures::Atlas>,
    plan: plan::Plan,
    views: FaceViews,
    records: wgpu::Buffer,
    written: Vec<LocalShadowRecord>,
}

impl Drop for RefreshShadows {
    fn drop(&mut self) {
        self.invalidate_bindings();
    }
}

impl RefreshShadows {
    fn invalidate_bindings(&mut self) {
        for groups in self.borrowers.drain(..).filter_map(|weak| weak.upgrade()) {
            for group in groups.lock().unwrap().iter_mut().flatten() {
                group.forget();
            }
        }
    }

    pub fn new(device: &wgpu::Device, size: u32) -> Self {
        Self {
            borrowers: Vec::new(),
            size,
            atlas: None,
            plan: plan::Plan::refresh(size),
            views: FaceViews::new(device),
            records: records_buffer(device, 1),
            written: vec![LocalShadowRecord::NONE],
        }
    }

    pub fn size(&self) -> u32 {
        self.size
    }

    pub fn resize(&mut self, size: u32) {
        if self.size != size {
            self.invalidate_bindings();
            self.plan = plan::Plan::refresh(size);
            self.atlas = None;
            self.size = size;
        }
    }

    /// Place lights for the probe even before the camera's first frame.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        bindings: &FrameBindings,
        (scene, drawn): (&Scene, &mut DrawInstances),
        (center, uniform): (Vec3, &wgpu::Buffer),
        frame: ShadowFrame,
        enabled: bool,
        size: u32,
    ) {
        self.resize(size);
        self.borrowers.retain(|weak| weak.strong_count() != 0);
        let groups = Arc::downgrade(&bindings.refresh);
        if !self.borrowers.iter().any(|weak| weak.ptr_eq(&groups)) {
            self.borrowers.push(groups);
        }
        self.plan.rank_capture(scene, center, enabled);
        self.plan.prepare(drawn, scene, frame, true);
        if self.atlas.is_none() && !self.plan.faces().is_empty() {
            self.atlas = Some(textures::Atlas::new(
                device,
                "probe refresh local shadows",
                size,
            ));
        }
        self.views
            .upload(device, queue, bindings, uniform, self.plan.faces());
        let records = self.plan.records();
        if self.written.len() < records.len() {
            self.records = records_buffer(device, records.len());
            self.written = vec![LocalShadowRecord::NONE; records.len()];
        }
        write_changed(queue, &self.records, &mut self.written, records);
    }

    /// The refresh borrows only the view's clear pipeline, never its maps.
    pub fn encode(
        &self,
        local: &mut Local,
        compiler: &Compiler,
        encoder: &mut wgpu::CommandEncoder,
        (scene, pipelines, drawn): (&Scene, &mut GeometryPipelines, &DrawInstances),
        timing: Option<&GpuTiming>,
    ) {
        if self.plan.faces().is_empty() {
            return;
        }
        let atlas = self.atlas.as_ref().expect("a placed refresh shadow");
        let clear = local.clear_pipeline(compiler);
        let mut pass = begin(
            encoder,
            timing,
            &atlas.target,
            super::directional::CAPTURE_TIMING,
        );
        for (index, face) in self.plan.faces().iter().enumerate() {
            limit(&mut pass, face);
            if let Some(clear) = &clear {
                pass.set_pipeline(clear);
                pass.draw(0..3, 0..1);
            }
            pass.set_bind_group(0, &self.views.groups[index], &[]);
            face.casters.draw(
                scene,
                pipelines,
                drawn,
                &mut pass,
                GeometryPass::LocalShadow,
            );
        }
    }

    pub fn bindings<'a>(&'a self, local: &'a Local) -> crate::view::bindings::LocalShadows<'a> {
        crate::view::bindings::LocalShadows {
            atlas: self
                .atlas
                .as_ref()
                .map_or(&local.stand_in, |atlas| &atlas.sampled),
            records: &self.records,
        }
    }

    pub fn finish(&mut self) {
        self.plan.finish();
    }
}

pub(crate) struct Local {
    /// The atlases' width and height in texels.
    size: u32,
    /// The atlases, from the first frame or capture that places a shadow
    /// until the size changes.
    atlases: Option<Atlases>,
    /// What group 0 binds for both atlases while there are none.
    stand_in: wgpu::TextureView,
    /// `LocalShadowRecord`s at each light's index, which group 0 binds.
    pub records: wgpu::Buffer,
    /// What `records` holds once the writes queued so far land.
    written: Vec<LocalShadowRecord>,
    face_shader: SharedModule,
    clear: Compiled<wgpu::RenderPipeline>,
    copy: Compiled<wgpu::RenderPipeline>,
    copy_layout: wgpu::BindGroupLayout,
    plan: plan::Plan,
    /// The view of each face drawn, by its place in the plan's faces.
    views: FaceViews,
}

/// The local shadow stage's own shaders: clearing a face and copying its
/// static layer.
pub(crate) static COPY: crate::shading::Module = crate::shading::Module {
    name: "local_shadow_copy",
    source: sgl_post_fx::embed_wgsl!("local/copy.wgsl"),
    deps: &[&crate::shading::FULLSCREEN_VS],
};
/// The entry point the copy's pipeline is created with, beside
/// `shading::FULLSCREEN_VS_ENTRY`, which the clear's alone has.
pub(crate) const COPY_FS_ENTRY: &str = "copy_fs";

fn records_buffer(device: &wgpu::Device, count: usize) -> wgpu::Buffer {
    crate::counters::buffer(
        device,
        &wgpu::BufferDescriptor {
            label: Some("local light shadow records"),
            size: (count.max(1) * std::mem::size_of::<LocalShadowRecord>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    )
}

/// The clear and the copy the planned faces draw with
/// (`Local::face_pipelines`).
struct FacePipelines {
    clear: Option<wgpu::RenderPipeline>,
    copy: Option<wgpu::RenderPipeline>,
}

/// A depth-only pipeline over `layout` that writes every texel of the
/// viewport, with `fragment` or the full-screen triangle's depth.
fn face_pipeline(
    creator: &Creator<'_>,
    label: &str,
    module: &wgpu::ShaderModule,
    groups: &[Option<&wgpu::BindGroupLayout>],
    fragment: Option<&str>,
) -> Creation<wgpu::RenderPipeline> {
    let layout = creator
        .device()
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: groups,
            immediate_size: 0,
        });
    creator.render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(crate::shading::FULLSCREEN_VS_ENTRY),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: fragment.map(|entry_point| wgpu::FragmentState {
            module,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            targets: &[],
        }),
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::shading::gbuffer::DEPTH,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

impl Local {
    /// Atlases of `size` texels a side, created when a shadow is first
    /// placed.
    pub fn new(device: &wgpu::Device, size: u32) -> Self {
        let copy_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("local light shadow static layers"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        Self {
            size,
            atlases: None,
            stand_in: textures::stand_in(device),
            records: records_buffer(device, 1),
            written: vec![LocalShadowRecord::NONE],
            face_shader: SharedModule::composed("local light shadow copy", &COPY),
            clear: Compiled::default(),
            copy: Compiled::default(),
            copy_layout,
            plan: plan::Plan::new(size),
            views: FaceViews::new(device),
        }
    }

    fn clear_pipeline(&mut self, compiler: &Compiler) -> Option<wgpu::RenderPipeline> {
        let shader = &self.face_shader;
        self.clear
            .get(compiler, "local shadow clear", || {
                let shader = shader.clone();
                move |creator: &Creator<'_>| {
                    face_pipeline(
                        creator,
                        "local light shadow face clear",
                        shader.get(creator.device()),
                        &[],
                        None,
                    )
                }
            })
            .cloned()
    }

    /// The pipelines the planned faces draw with before their casters:
    /// the clear, for a face drawn whole and a static layer, and the copy,
    /// for a face that starts from its static layer. Each is none where
    /// no planned face needs it, and in a planning pass while it is
    /// missing, where the faces' own draws are left out.
    fn face_pipelines(&mut self, compiler: &Compiler) -> FacePipelines {
        let faces = self.plan.faces();
        let clears = faces.iter().any(|face| face.work != Work::Moving);
        let copies = faces.iter().any(|face| face.work != Work::Full);
        let clear = clears.then(|| self.clear_pipeline(compiler)).flatten();
        let shader = &self.face_shader;
        let copy_layout = &self.copy_layout;
        let copy = copies
            .then(|| {
                self.copy.get(compiler, "local shadow layer copy", || {
                    let (shader, layout) = (shader.clone(), copy_layout.clone());
                    move |creator: &Creator<'_>| {
                        face_pipeline(
                            creator,
                            "local light shadow layer copy",
                            shader.get(creator.device()),
                            &[Some(&layout)],
                            Some(COPY_FS_ENTRY),
                        )
                    }
                })
            })
            .flatten();
        FacePipelines {
            clear,
            copy: copy.map(|pipeline| pipeline.clone()),
        }
    }

    /// Makes the atlases `size` texels a side unless they are that size:
    /// releases both and forgets every placement and static layer, so the
    /// next frame that places a shadow creates them and draws every shadow
    /// anew.
    pub fn resize(&mut self, size: u32) {
        if self.size == size {
            return;
        }
        self.size = size;
        self.atlases = None;
        self.plan = plan::Plan::new(size);
    }

    /// Releases the atlases and forgets every placement and static layer,
    /// keeping their size: the next frame that places a shadow creates
    /// them and draws every shadow anew.
    pub fn release(&mut self) {
        self.atlases = None;
        self.plan = plan::Plan::new(self.size);
    }

    /// Creates the atlases once the plan places a shadow: before a face is
    /// drawn or a record that places one is written.
    fn create_when_placed(&mut self, device: &wgpu::Device) {
        if self.atlases.is_none() && self.plan.records().iter().any(LocalShadowRecord::placed) {
            self.atlases = Some(Atlases::new(device, &self.copy_layout, self.size));
        }
    }

    /// The created atlases, which a planned face draws into.
    fn atlases(&self) -> &Atlases {
        self.atlases
            .as_ref()
            .expect("a placed shadow creates the atlases")
    }

    /// The frame's atlas, as group 0 samples it.
    pub fn atlas(&self) -> &wgpu::TextureView {
        self.atlases
            .as_ref()
            .map_or(&self.stand_in, |atlases| &atlases.frame.sampled)
    }

    /// The static layers, as group 0 samples them.
    pub fn layers(&self) -> &wgpu::TextureView {
        self.atlases
            .as_ref()
            .map_or(&self.stand_in, |atlases| &atlases.layers.sampled)
    }

    /// The last prepared frame's statistics.
    pub fn stats(&self) -> LocalShadowStats {
        self.plan.stats
    }

    /// Eligible camera lights, best coverage first, including map overflow.
    pub fn ranking(&self) -> impl Iterator<Item = crate::LightId> + '_ {
        self.plan.ranking()
    }

    /// Begin placement by ranking candidates. Defer allocation until the
    /// renderer knows which shadow maps the frame reads.
    pub fn place(&mut self, scene: &Scene, camera: (Mat4, Mat4), enabled: bool) {
        self.plan.rank_lights(scene, camera, enabled);
    }

    /// Place and draw only where `ShadowMapDraws::local` requests maps.
    /// Upload the planned faces' views and the lights' shadow records.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bindings: &FrameBindings,
        (scene, drawn): (&Scene, &mut DrawInstances),
        frame: ShadowFrame,
        draw: bool,
    ) {
        self.plan.prepare(drawn, scene, frame, draw);
        if draw {
            self.create_when_placed(device);
            self.views
                .upload(device, queue, bindings, &bindings.frame, self.plan.faces());
        }
        let records = self.plan.records();
        if self.written.len() < records.len() {
            // A new buffer holds zeros: every light without a shadow.
            self.records = records_buffer(device, records.len());
            self.written = vec![LocalShadowRecord::NONE; records.len()];
        }
        write_changed(queue, &self.records, &mut self.written, records);
    }

    /// Places the static layers a probe capture at `center` of `scene`
    /// samples for `frame`, when `enabled`, with their draws'
    /// instances in `drawn`, and returns the shadow records that place them,
    /// which the capture's lit groups bind, and its faces' groups, which
    /// bind the capture's frame uniform `uniform`. `encode_capture` draws
    /// them, and `finish_capture` commits them once the capture is
    /// submitted.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_capture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bindings: &FrameBindings,
        (scene, drawn): (&Scene, &mut DrawInstances),
        (center, uniform): (Vec3, &wgpu::Buffer),
        frame: ShadowFrame,
        enabled: bool,
    ) -> CaptureShadows {
        self.plan
            .prepare_capture(drawn, scene, center, frame, enabled);
        self.create_when_placed(device);
        self.views
            .upload(device, queue, bindings, &bindings.frame, self.plan.faces());
        let faces = self.plan.faces().len();
        CaptureShadows {
            records: crate::scene::buffer(
                device,
                "probe capture local light shadow records",
                bytemuck::cast_slice(self.plan.records()),
                wgpu::BufferUsages::STORAGE,
            ),
            groups: (0..faces)
                .map(|index| {
                    let buffer = self.views.buffer.as_ref().expect("the faces' views");
                    bindings.shadow_group_at(
                        device,
                        FaceViews::binding(buffer, self.views.stride, index),
                        uniform,
                    )
                })
                .collect(),
        }
    }

    /// Draws the planned capture's static layers into `encoder` with its
    /// groups, from the uploaded draw instances it was planned with.
    pub fn encode_capture(
        &mut self,
        compiler: &Compiler,
        encoder: &mut wgpu::CommandEncoder,
        capture: &CaptureShadows,
        (scene, pipelines): (&Scene, &mut GeometryPipelines),
        drawn: &DrawInstances,
    ) {
        let face_pipelines = self.face_pipelines(compiler);
        self.encode_layers(
            &face_pipelines,
            encoder,
            None,
            |index| &capture.groups[index],
            (scene, pipelines, drawn),
        );
    }

    /// Commits the last capture, once submitted.
    pub fn finish_capture(&mut self) {
        self.plan.finish();
    }

    /// Draws the faces whose content changed: static layers first, then the
    /// frame's faces.
    pub fn encode(&mut self, ctx: &mut FrameContext<'_>) {
        let (scene, pipelines, drawn) = (ctx.scene, &mut *ctx.pipelines, &ctx.views.instances);
        let face_pipelines = self.face_pipelines(ctx.compiler);
        let mut draws = self.encode_layers(
            &face_pipelines,
            ctx.encoder,
            ctx.timing,
            |index| &self.views.groups[index],
            (scene, pipelines, drawn),
        );
        let faces = self.plan.faces();
        if !faces.is_empty() {
            let atlases = self.atlases();
            let mut pass = begin(
                ctx.encoder,
                ctx.timing,
                &atlases.frame.target,
                "local shadows",
            );
            for (index, face) in faces.iter().enumerate() {
                limit(&mut pass, face);
                let (casters, pipeline) = if face.work == Work::Full {
                    (&face.casters, &face_pipelines.clear)
                } else {
                    pass.set_bind_group(0, &atlases.copy_group, &[]);
                    (&face.moving, &face_pipelines.copy)
                };
                // Not in a planning pass whose pipeline is still compiling.
                if let Some(pipeline) = pipeline {
                    pass.set_pipeline(pipeline);
                    pass.draw(0..3, 0..1);
                }
                pass.set_bind_group(0, &self.views.groups[index], &[]);
                draws += 1 + casters.draw(
                    scene,
                    pipelines,
                    drawn,
                    &mut pass,
                    GeometryPass::LocalShadow,
                );
                if let Some(light) = face.scatter {
                    draws += ctx.views.camera.list.draw_local_scatter(
                        scene,
                        pipelines,
                        &mut pass,
                        face.view.view_projection(),
                        light,
                    );
                }
            }
        }
        self.plan.stats.draws = draws;
    }

    /// Draws the planned faces' static layers, each with the shadow group 0
    /// `group` gives for its place in the plan's faces, and returns how
    /// many draws it encoded.
    fn encode_layers<'a>(
        &self,
        face_pipelines: &FacePipelines,
        encoder: &mut wgpu::CommandEncoder,
        timing: Option<&GpuTiming>,
        group: impl Fn(usize) -> &'a wgpu::BindGroup,
        (scene, pipelines, drawn): (&Scene, &mut GeometryPipelines, &DrawInstances),
    ) -> usize {
        let mut layers = self
            .plan
            .faces()
            .iter()
            .enumerate()
            .filter(|(_, face)| face.work == Work::Layer)
            .peekable();
        if layers.peek().is_none() {
            return 0;
        }
        let mut draws = 0;
        let mut pass = begin(
            encoder,
            timing,
            &self.atlases().layers.target,
            "local shadow layers",
        );
        for (index, face) in layers {
            limit(&mut pass, face);
            if let Some(clear) = &face_pipelines.clear {
                pass.set_pipeline(clear);
                pass.draw(0..3, 0..1);
            }
            pass.set_bind_group(0, group(index), &[]);
            draws += 1 + face.casters.draw(
                scene,
                pipelines,
                drawn,
                &mut pass,
                GeometryPass::LocalShadow,
            );
        }
        draws
    }

    /// Commits the last prepared frame, once submitted.
    pub fn finish_frame(&mut self) {
        self.plan.finish();
    }
}

/// Writes the `records` that differ from what `buffer` holds, as `written`
/// records it, a run of adjacent ones at a time, and records them.
fn write_changed(
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    written: &mut [LocalShadowRecord],
    records: &[LocalShadowRecord],
) {
    let changed = |written: &[LocalShadowRecord], index: usize| {
        bytemuck::bytes_of(&records[index]) != bytemuck::bytes_of(&written[index])
    };
    let mut index = 0;
    while index < records.len() {
        if !changed(written, index) {
            index += 1;
            continue;
        }
        let start = index;
        while index < records.len() && changed(written, index) {
            index += 1;
        }
        written[start..index].copy_from_slice(&records[start..index]);
        crate::counters::write_buffer(
            queue,
            buffer,
            (start * std::mem::size_of::<LocalShadowRecord>()) as u64,
            bytemuck::cast_slice(&records[start..index]),
        );
    }
}

/// A render pass over `target` that keeps what it holds.
fn begin<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    timing: Option<&GpuTiming>,
    target: &wgpu::TextureView,
    label: &'static str,
) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: target,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: timing.and_then(|timing| timing.render_pass(label)),
        ..Default::default()
    })
}

/// Limits `pass` to `face`'s slot.
fn limit(pass: &mut wgpu::RenderPass<'_>, face: &Face) {
    let [x, y] = face.origin;
    let size = face.size as f32;
    pass.set_viewport(x as f32, y as f32, size, size, 0., 1.);
    pass.set_scissor_rect(x, y, face.size, face.size);
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
