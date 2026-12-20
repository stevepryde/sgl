// SPDX-License-Identifier: MIT OR Apache-2.0
//! Encode the Velox pass order. Submission, timestamps and readback belong
//! to the calling game.

use crate::{
    Error, FrameInput, Instance, MAX_EMITTERS, MAX_POINT_LIGHTS, Scene, Settings,
    gpu::{MAIN, MIRROR, Programs, Resources, Streams, Targets, View, ViewBindings},
    view::{self, Frustum, Rig},
};
use glam::Vec3;
use wgpu::{
    Color, CommandEncoder, Device, IndexFormat, LoadOp, Operations, Queue, RenderPass,
    RenderPassColorAttachment, RenderPassDepthStencilAttachment, RenderPassDescriptor,
    RenderPassTimestampWrites as Stamp, StoreOp, TextureFormat, TextureView,
};

/// Retains one scene and one view's scratch resources. No surface, window,
/// readback buffer or query set is required.
pub struct Renderer {
    device: Device,
    format: TextureFormat,
    programs: Programs,
    resources: Resources,
    targets: Targets,
    streams: Streams,
    rig: Rig,
    cached: [Option<[f32; 4]>; MIRROR],
}

impl Renderer {
    /// Upload a scene once, specializing lighting and style for this device.
    /// An empty scene draws the environment. The caller can release the
    /// supplied CPU mesh data and texture handles after this call.
    pub fn new(device: &Device, settings: Settings, scene: &Scene<'_>) -> Result<Self, Error> {
        validate_settings(device, settings)?;
        validate_scene(scene)?;
        let programs = Programs::new(device, settings, scene)?;
        let resources = Resources::new(device, &programs, scene)?;
        let targets = Targets::new(device, &programs, &resources, settings);
        let streams = Streams::new(device, &programs, &resources);
        Ok(Self {
            device: device.clone(),
            format: settings.format,
            programs,
            resources,
            targets,
            streams,
            rig: Rig::new(scene),
            cached: [None; MIRROR],
        })
    }

    /// Replace size-dependent resources. A zero extent is invalid. Skip
    /// rendering while a window or canvas is minimized.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), Error> {
        if (width, height) != (self.targets.width, self.targets.height) {
            let settings = Settings {
                width,
                height,
                format: self.format,
            };
            validate_settings(&self.device, settings)?;
            self.targets = Targets::new(&self.device, &self.programs, &self.resources, settings);
        }
        Ok(())
    }

    /// Replace the placements of a batch by its original scene index.
    /// Passing an empty slice hides the batch. Caster changes retire all
    /// affected light-space data before the next frame.
    pub fn set_instances(&mut self, batch: usize, instances: &[Instance]) -> Result<(), Error> {
        let b = self
            .resources
            .batches
            .get_mut(batch)
            .ok_or(Error::InvalidInput("unknown batch index"))?;
        b.instances.clear();
        b.instances.extend_from_slice(instances);
        if b.cast_shadows {
            self.invalidate_shadows();
        }
        Ok(())
    }

    /// Call after changing an existing caster texture or discarding an
    /// encoded command buffer without submitting it.
    pub fn invalidate_shadows(&mut self) {
        self.cached.fill(None);
    }

    /// Record into the caller's single-sample output view, replacing its
    /// contents. Use the queue from the same device. Submit this encoder
    /// before encoding another frame with this renderer (stream uploads use
    /// queue writes). The caller can append HUD or copy commands first.
    pub fn encode(
        &mut self,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        target: &TextureView,
        frame: &FrameInput<'_>,
    ) -> Result<(), Error> {
        validate_frame(frame, self.resources.ocean.is_some())?;
        let res = &self.resources;
        let t = &self.targets;
        let p = &self.programs;
        self.streams
            .prepare(&self.device, p, res, queue, frame.sprites)?;
        let mut start = frame.timestamps.clone().and_then(|mut writes| {
            writes.end_of_pass_write_index = None;
            writes.beginning_of_pass_write_index.map(|_| writes)
        });
        let end = frame.timestamps.clone().and_then(|mut writes| {
            writes.beginning_of_pass_write_index = None;
            writes.end_of_pass_write_index.map(|_| writes)
        });
        let shadows = self.rig.cascades(frame.camera.eye.into());
        let prepare = |i: usize| {
            let data = view::uniform(frame, t.width, t.height, i, &shadows);
            queue.write_buffer(&res.params[i], 0, bytemuck::bytes_of(&data));
            self.rig.culling(i, &data)
        };
        for (i, shadow) in res.shadows.iter().enumerate() {
            let key = shadows.get(i).copied().unwrap_or_default();
            if self.cached[i] == Some(key) {
                continue;
            }
            self.cached[i] = Some(key);
            let frustum = prepare(i);
            let mut pass = begin(
                encoder,
                "Velox shadow",
                &shadow.flux,
                Some(&shadow.depth),
                None,
                false,
                start.take(),
            );
            pass.set_pipeline(&p.shadow);
            pass.set_bind_group(0, &shadow.bindings, &[]);
            self.streams.draw(&mut pass, res, &frustum, Layer::Shadow);
        }
        let main = prepare(MAIN);
        {
            let mut pass = begin(
                encoder,
                "Velox irradiance",
                &res.grid,
                None,
                None,
                false,
                start.take(),
            );
            pass.set_pipeline(&p.irradiance);
            pass.set_bind_group(0, &res.irradiance, &[]);
            pass.draw(0..3, 0..1);
        }
        if let (Some(r), Some(water)) = (&t.reflections, &p.water) {
            let count = 1 + usize::from(frame.reflection.separate_view);
            for (i, reflected) in r.views[..count].iter().enumerate() {
                let frustum = prepare(MIRROR + i);
                let mut pass = begin(
                    encoder,
                    "Velox reflection",
                    &reflected.color,
                    Some(&r.depth),
                    None,
                    false,
                    None,
                );
                self.streams.view(
                    &mut pass,
                    res,
                    &frustum,
                    &water.mirror,
                    &reflected.bindings,
                    true,
                );
            }
        }
        self.streams
            .primary(encoder, res, p, t, &main, frame.sprites.len());
        // Queue writes precede submission. Each draw references its own range
        // in this single upload, including the reflected and shadow views.
        if !self.streams.visible.is_empty() {
            queue.write_buffer(
                &self.streams.instances,
                0,
                bytemuck::cast_slice(&self.streams.visible),
            );
        }
        for q in &t.post {
            let mut pass = begin(encoder, "Velox post", &q.output, None, None, q.add, None);
            pass.set_pipeline(&q.program);
            pass.set_bind_group(0, &q.group, &[]);
            pass.draw(0..3, 0..1);
        }
        let mut pass = begin(encoder, "Velox display", target, None, None, false, end);
        pass.set_pipeline(&p.display);
        pass.set_bind_group(0, &t.display, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum Layer {
    Shadow,
    Color { mirror: bool, blend: bool },
}

impl Streams {
    fn draw(
        &mut self,
        pass: &mut RenderPass<'_>,
        res: &Resources,
        frustum: &Frustum,
        layer: Layer,
    ) {
        for batch in &res.batches {
            match layer {
                Layer::Shadow if !batch.cast_shadows => continue,
                Layer::Color { mirror, blend }
                    if blend != batch.blend || (mirror && !batch.reflect) =>
                {
                    continue;
                }
                _ => (),
            }
            let start = u32::try_from(self.visible.len()).expect("bounded instance stream");
            self.visible
                .extend(batch.instances.iter().filter(|instance| {
                    frustum.visible(
                        instance,
                        batch.radius,
                        batch.max_displacement,
                        batch.max_distance,
                    )
                }));
            let end = u32::try_from(self.visible.len()).expect("bounded instance stream");
            if start == end {
                continue;
            }
            pass.set_vertex_buffer(1, self.instances.slice(..));
            for draw in &batch.draws {
                pass.set_bind_group(1, &draw.material, &[]);
                pass.set_vertex_buffer(0, draw.vertices.slice(..));
                pass.set_index_buffer(draw.indices.slice(..), IndexFormat::Uint32);
                pass.draw_indexed(0..draw.count, 0, start..end);
            }
        }
    }

    fn view(
        &mut self,
        pass: &mut RenderPass<'_>,
        res: &Resources,
        frustum: &Frustum,
        view: &View,
        bindings: &ViewBindings,
        mirror: bool,
    ) {
        pass.set_pipeline(&view.sky);
        pass.set_bind_group(0, &bindings.sky, &[]);
        pass.draw(0..3, 0..1);
        for (blend, program) in [(false, &view.opaque), (true, &view.blended)] {
            pass.set_pipeline(program);
            pass.set_bind_group(0, &bindings.geometry, &[]);
            self.draw(pass, res, frustum, Layer::Color { mirror, blend });
        }
    }

    fn primary(
        &mut self,
        encoder: &mut CommandEncoder,
        res: &Resources,
        p: &Programs,
        t: &Targets,
        frustum: &Frustum,
        sprites: usize,
    ) {
        // Water samples resolved opaque color, then resumes the multisample
        // attachments. Final resolves need neither attachment after this pass.
        let resolved = t
            .reflections
            .as_ref()
            .map_or((&t.hdr, StoreOp::Discard), |r| (&r.opaque, StoreOp::Store));
        let mut pass = begin(
            encoder,
            "Velox forward",
            &t.ms,
            Some(&t.depth),
            Some(resolved),
            false,
            None,
        );
        self.view(&mut pass, res, frustum, &p.main, &t.main, false);
        if let (Some(r), Some(water), Some(ocean)) = (&t.reflections, &p.water, &res.ocean) {
            // Resolve opaque color before sampling it. Keep multisample color
            // and depth for the waterline and depth-tested sprites.
            drop(pass);
            pass = begin(
                encoder,
                "Velox water",
                &t.ms,
                Some(&t.depth),
                Some((&t.hdr, StoreOp::Discard)),
                true,
                None,
            );
            pass.set_pipeline(&water.ocean);
            pass.set_bind_group(0, &r.ocean, &[]);
            pass.set_index_buffer(ocean.indices.slice(..), IndexFormat::Uint32);
            pass.draw_indexed(0..ocean.count, 0, 0..1);
        }
        if sprites != 0 {
            pass.set_pipeline(&p.sprites);
            pass.set_bind_group(0, &self.sprite_group, &[]);
            pass.draw(
                0..6,
                0..u32::try_from(sprites).expect("bounded sprite stream"),
            );
        }
    }
}

fn begin<'a>(
    encoder: &'a mut CommandEncoder,
    label: &'static str,
    color: &TextureView,
    depth: Option<&TextureView>,
    resolve: Option<(&TextureView, StoreOp)>,
    load: bool,
    timestamp_writes: Option<Stamp<'_>>,
) -> RenderPass<'a> {
    let store = resolve.map_or(StoreOp::Store, |(_, op)| op);
    encoder.begin_render_pass(&RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: color,
            depth_slice: None,
            resolve_target: resolve.map(|(view, _)| view),
            ops: Operations {
                load: if load {
                    LoadOp::Load
                } else {
                    LoadOp::Clear(Color::TRANSPARENT)
                },
                store,
            },
        })],
        depth_stencil_attachment: depth.map(|view| RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(Operations {
                load: if load {
                    LoadOp::Load
                } else {
                    LoadOp::Clear(1.)
                },
                store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes,
        ..RenderPassDescriptor::default()
    })
}

fn validate_settings(device: &Device, settings: Settings) -> Result<(), Error> {
    let limit = device.limits().max_texture_dimension_2d;
    if !(1..=limit).contains(&settings.width) || !(1..=limit).contains(&settings.height) {
        return Err(Error::InvalidInput(
            "output dimensions must be positive and fit the device",
        ));
    }
    if !matches!(
        settings.format,
        TextureFormat::Rgba8Unorm
            | TextureFormat::Rgba8UnormSrgb
            | TextureFormat::Bgra8Unorm
            | TextureFormat::Bgra8UnormSrgb
    ) {
        return Err(Error::InvalidInput(
            "expected an RGBA8 or BGRA8 UNORM or sRGB target",
        ));
    }
    Ok(())
}

fn valid_direction(v: [f32; 3]) -> bool {
    let length = Vec3::from(v).length_squared();
    length > 0. && length.is_finite()
}

fn validate_scene(scene: &Scene<'_>) -> Result<(), Error> {
    if scene
        .batches
        .iter()
        .any(|batch| !batch.max_displacement.is_finite() || batch.max_displacement < 0.)
    {
        return Err(Error::InvalidInput(
            "displacement bounds must be finite and nonnegative",
        ));
    }
    if scene.lights.len() > MAX_POINT_LIGHTS || scene.emitters.len() > MAX_EMITTERS {
        return Err(Error::InvalidInput(
            "scene exceeds Velox point light or emitter limit",
        ));
    }
    // All values specialized into WGSL must be finite and directions
    // normalizable. Avoid emitting malformed shader source from game data.
    let sun = scene.sun;
    if !valid_direction(sun.direction)
        || !sun.color.into_iter().all(f32::is_finite)
        || !sun.intensity.is_finite()
    {
        return Err(Error::InvalidInput("invalid sun"));
    }
    if let Some(spot) = scene.spot
        && (!valid_direction(spot.direction)
            || !spot.position.into_iter().all(f32::is_finite)
            || !spot.color.into_iter().all(f32::is_finite)
            || !spot.intensity.is_finite()
            || !spot.range.is_finite()
            || spot.range <= 0.)
    {
        return Err(Error::InvalidInput("invalid spotlight"));
    }
    if scene
        .lights
        .iter()
        .any(|l| !l.range.is_finite() || l.range <= 0. || !l.radius.is_finite() || l.radius <= 0.)
    {
        return Err(Error::InvalidInput(
            "point lights require positive finite range and radius",
        ));
    }
    if scene
        .water
        .as_ref()
        .is_some_and(|w| !w.origin.into_iter().all(f32::is_finite))
    {
        return Err(Error::InvalidInput("invalid water grid origin"));
    }
    Ok(())
}

fn validate_frame(frame: &FrameInput<'_>, water: bool) -> Result<(), Error> {
    let camera = frame.camera;
    if !(camera.vertical_fov > 0.
        && camera.vertical_fov < std::f32::consts::PI
        && camera.near > 0.
        && camera.near < 3000.
        && camera.eye.into_iter().all(f32::is_finite)
        && frame.time.is_finite())
    {
        return Err(Error::InvalidInput("invalid camera or clock"));
    }
    if !frame.reflection.height.is_finite()
        || (!water && (frame.reflection.separate_view || frame.reflection.height != 0.))
    {
        return Err(Error::InvalidInput(
            "secondary reflection requires water and a finite height",
        ));
    }
    Ok(())
}
