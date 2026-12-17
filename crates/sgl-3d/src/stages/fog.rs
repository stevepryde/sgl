//! Volumetric fog: Godot's froxel volume (`fog.wgsl`), after Hillaire 2015.
//! A volume of froxels fills the camera's frustum out to the fog's length,
//! its depth slices spread toward the camera. Each frame bounds the froxels
//! each of the scene's fog volumes reaches, as Godot does (`volume_froxels`),
//! sums the frame's medium and the volumes reaching each froxel, lights it
//! with the directional lights through their cascades, the camera's clustered
//! point, spot and rectangle lights through their local-light shadows, and
//! the ambient light, blends it with where the froxel was in the last frame's
//! volume, filters each slice across x and then y with Godot's Gaussian,
//! then integrates each column front to back into the light scattered
//! toward the camera and the transmittance to every slice. Every draw that
//! fogs samples that volume where its point lies (`shading/fog.wgsl`), so
//! opaque surfaces, blended surfaces, effects and the sky (by
//! `Fog::sky_affect`) take one fog.
//!
//! Placement: after opaque and before anything that fogs (masked sprites,
//! receivers, reflections' source completion, the transparent stage). No
//! opaque pass samples the fog volume, and the opaque depth bounds the work:
//! each froxel column is lit, filtered and integrated only as deep as a
//! pixel can read it, to the farthest opaque depth under it and the columns
//! about it, and whole where one shows the sky (`fog.wgsl` `bound_columns`,
//! `spread_bounds`; D-179). Godot updates its volumetric fog before its
//! opaque pass, over every froxel (`render_forward_clustered.cpp`
//! `_pre_opaque_render`); Unreal bounds its froxels by a conservative depth
//! (`r.VolumetricFog.ConservativeDepth`; practice only).
//!
//! Reads: the camera's opaque depth, its lit group 0 (its clusters, the
//! scene's lights, the frame's local-light atlas and cascades, its
//! directional lights, hemisphere fill and environment), the frame's
//! `FrameInput::fog`, the scene's fog volumes, the camera history, and its
//! own last volume and bounds.
//! Writes: the froxels each fog volume reaches, the columns' bounds, its
//! froxel volumes and the integrated volume, which group 0 lends draws and
//! source completion samples.
//! Honours: the effective fog (`Settings::atmosphere`, `Settings::fog_quality`
//! and `FrameInput::atmosphere`); without it, it does not run and nothing
//! fogs. The filter runs with `Settings::fog_filter`.
//! Timing groups: `fog injection` (the bounds, then the injection),
//! `fog filter`, `fog integration`: a pass each in a timed frame, one pass
//! for the three otherwise.
use crate::settings::FogQuality;
use crate::view::bindings::FogVolume;
use crate::view::compile::{Compiled, Creation, Creator, SharedModule};
use crate::view::compute_groups::ComputeGroups;
use crate::view::frame::FrameContext;
use layouts::Layouts;
use volumes::Volumes;

/// The injection under the lit group 0, and the filter and integration,
/// which bind no group 0.
pub(crate) static VOLUMETRIC_FOG: crate::shading::Module = crate::shading::Module {
    name: "volumetric_fog",
    source: sgl_post_fx::embed_wgsl!("fog.wgsl"),
    deps: &[
        &crate::shading::BIND_LIT,
        &crate::shading::LIGHTS,
        &crate::shading::DIRECTIONAL_SHADOW,
        &crate::shading::SHADOW_MASK_NONE,
        &crate::shading::CONTACT_SHADOW_NONE,
        &crate::shading::ENVIRONMENT,
        &crate::shading::PBR,
        &crate::shading::RECT_LIGHT,
        &crate::shading::FOG,
        &crate::shading::FINITE,
        &crate::shading::sky::SKY,
    ],
};
/// The entry points the fog's pipelines are created with.
pub(crate) const BOUND_COLUMNS_ENTRY: &str = "bound_columns";
pub(crate) const SPREAD_BOUNDS_ENTRY: &str = "spread_bounds";
pub(crate) const INJECT_ENTRY: &str = "inject";
pub(crate) const FILTER_FROXELS_ENTRY: &str = "filter_froxels";
pub(crate) const INTEGRATE_ENTRY: &str = "integrate";

/// What a froxel and its integration store: RGBA16F, which filters and
/// stores in compute everywhere.
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The injection's workgroup side, in froxels along each axis.
const INJECT_GROUP: u32 = 4;
/// The filter's workgroup side, in invocations along x and y of one slice.
const FILTER_GROUP: u32 = 8;
/// The froxels each filter invocation filters along its pass's axis.
const FILTER_RUN: u32 = 8;
/// The integration's workgroup side, in columns along x and y, and the
/// bounds' passes'.
const INTEGRATE_GROUP: u32 = 8;
/// The most columns a column's bound spreads to on each side
/// (`FOG_BOUND_REACH` in fog.wgsl).
const MOST_BOUND_REACH: u32 = 5;

/// How many columns a column's own reach spreads to on each side, as the
/// stage lights and filters its froxels (`fog.wgsl` `spread_bounds`). A
/// pixel samples the integrated volume across the columns beside its own
/// (1). Without the filter the injection lights one column farther, which a
/// moving camera's history taps reach from those (2). With it, a read froxel
/// takes the filter's three taps on each side along x and along y, so the
/// injection lights 1 + 3 and that one column farther (5), and a filter
/// invocation, which filters a run of `FILTER_RUN` froxels by the bound of
/// the column four along it, covers the 1 about each of them from there
/// (1 + 4).
fn bound_reach(filter: bool) -> u32 {
    if filter { MOST_BOUND_REACH } else { 2 }
}
/// Godot's `VolumetricFog::MAX_TEMPORAL_FRAMES`: the frames its froxel jitter
/// cycles through.
const TEMPORAL_FRAMES: u32 = 16;
/// The share of the last frame's volume a froxel keeps where it reprojects:
/// Godot's default `volumetric_fog_temporal_reproject_amount` (b130438
/// `scene/resources/environment.h`).
const TEMPORAL_REPROJECT_AMOUNT: f32 = 0.9;
/// Godot's anisotropy range.
const MAX_ANISOTROPY: f32 = 0.9;
/// The fog energy at or below which the injection leaves a light out of the
/// medium, shadow lookup and all (`FOG_ENERGY_CUTOFF` in fog.wgsl; Godot's).
pub(crate) const ENERGY_CUTOFF: f32 = 0.001;

/// `FroxelVolume` in fog.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct FroxelVolumeUniform {
    world_from_view: [[f32; 4]; 4],
    previous_clip_from_world: [[f32; 4]; 4],
    projection: [f32; 4],
    /// Where the medium begins: a planar reflector's plane in its reflected
    /// view, zero in any other (shading/fog.wgsl `fog_in_medium`).
    medium_plane: [f32; 4],
    size: [u32; 3],
    frame: u32,
    albedo: [f32; 3],
    density: f32,
    render_size: [f32; 2],
    length: f32,
    bound_reach: u32,
    height: f32,
    height_falloff: f32,
    anisotropy: f32,
    temporal_blend: f32,
    ambient: f32,
    volume_count: u32,
    previous_length: f32,
    start: f32,
    /// The third and fourth rows of the inverse of the projection raster
    /// took: a pixel's view-space z and w from its NDC and device depth.
    view_z_from_ndc: [f32; 4],
    view_w_from_ndc: [f32; 4],
    volume_layout: crate::shading::fog::FogLayout,
}

/// The layouts this stage mirrors.
#[cfg(test)]
pub(crate) fn mirrors() -> Vec<crate::shading::layout_tests::Mirror> {
    use crate::shading::layout_tests::mirror;
    vec![mirror!(
        "volumetric_fog",
        "FroxelVolume",
        FroxelVolumeUniform,
        [
            world_from_view,
            previous_clip_from_world,
            projection,
            medium_plane,
            size,
            frame,
            albedo,
            density,
            render_size,
            length,
            bound_reach,
            height,
            height_falloff,
            anisotropy,
            temporal_blend,
            ambient,
            volume_count,
            previous_length,
            start,
            view_z_from_ndc,
            view_w_from_ndc,
            volume_layout,
        ]
    )]
}

/// The constants this stage shares with its shader.
#[cfg(test)]
pub(crate) fn constants() -> [crate::shading::layout_tests::Constant; 4] {
    use crate::shading::layout_tests::Constant;
    [
        Constant::new(
            "volumetric_fog",
            "FOG_MOST_VOLUMES",
            naga::Literal::U32(volume_froxels::MOST_VOLUMES as u32),
        ),
        Constant::new(
            "volumetric_fog",
            "FOG_BOUND_REACH",
            naga::Literal::I32(MOST_BOUND_REACH as i32),
        ),
        Constant::new(
            "volumetric_fog",
            "FOG_ENERGY_CUTOFF",
            naga::Literal::F32(ENERGY_CUTOFF),
        ),
        Constant::new(
            "volumetric_fog",
            "FOG_TEMPORAL_FRAMES",
            naga::Literal::U32(TEMPORAL_FRAMES),
        ),
    ]
}

/// The froxels of `quality` for a frame of `render` pixels, each side no
/// more than `largest`, the device's 3D texture limit: Godot's volume size
/// as the geometric mean of the two sides, so its froxels are square and
/// it holds as many as Godot's, and its depth slices. Godot's own split
/// (`side × r`, `side / r` with `r = w / ((w + h) / 2)`) leaves its froxels
/// wider than tall and its height unbounded as the frame narrows.
pub(crate) fn froxels(quality: FogQuality, render: [u32; 2], largest: u32) -> [u32; 3] {
    let (side, depth) = quality.volume();
    let [width, height] = render.map(|v| v.max(1) as f32);
    let across = |aspect: f32| ((side as f32 * aspect.sqrt()) as u32).clamp(1, largest);
    [across(width / height), across(height / width), depth]
}

pub(crate) struct VolumetricFog {
    shader: SharedModule,
    /// The columns' reaches, then their bounds.
    bounds: Compiled<[wgpu::ComputePipeline; 2]>,
    inject: Compiled<wgpu::ComputePipeline>,
    /// Along x, then y.
    filter: Compiled<[wgpu::ComputePipeline; 2]>,
    integrate: Compiled<wgpu::ComputePipeline>,
    /// The aerial volume the integration binds while aerial perspective is
    /// not in effect, which it then does not sample.
    no_aerial: wgpu::TextureView,
    layouts: Layouts,
    uniform: wgpu::Buffer,
    reached: volume_froxels::ReachedFroxels,
    /// Linear and clamped: reprojection's and every draw's.
    sampler: wgpu::Sampler,
    volumes: Volumes,
}

fn fog_pipeline(
    creator: &Creator<'_>,
    shader: &wgpu::ShaderModule,
    label: &str,
    layouts: &[Option<&wgpu::BindGroupLayout>],
    entry: &str,
    constants: &[(&str, f64)],
) -> Creation<wgpu::ComputePipeline> {
    let layout = creator
        .device()
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: layouts,
            immediate_size: 0,
        });
    creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: shader,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants,
            ..Default::default()
        },
        cache: None,
    })
}

impl VolumetricFog {
    /// One froxel for group 0 until a frame uses fog.
    pub fn new(device: &wgpu::Device) -> Self {
        let layouts = Layouts::new(device);
        let uniform = crate::counters::buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some("volumetric fog froxels"),
                size: size_of::<FroxelVolumeUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("volumetric fog"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let volumes = Volumes::new(device, &layouts, &uniform, ([1; 3], [1; 3]));
        let no_aerial = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("no aerial perspective"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        Self {
            shader: SharedModule::new("volumetric fog", || {
                crate::shading::compose(&[&VOLUMETRIC_FOG])
            }),
            bounds: Compiled::default(),
            inject: Compiled::default(),
            filter: Compiled::default(),
            integrate: Compiled::default(),
            no_aerial,
            layouts,
            uniform,
            reached: volume_froxels::ReachedFroxels::new(device),
            sampler,
            volumes,
        }
    }

    /// Sizes the volumes for `quality`, the effective fog's, at the render
    /// size `render`, and the integrated volume for the frame's fog volume,
    /// with the aerial slices while aerial perspective is in effect
    /// (`aerial`): without the fog, no froxel volume, and an integrated one
    /// as wide as the aerial volume. A new froxel size starts the volumes'
    /// history over; a new integrated size alone (aerial perspective coming
    /// into or out of effect) keeps it. With neither, the froxels stay as
    /// they are, and the stage lets go of the aerial volume and of an
    /// integrated volume made for aerial perspective alone.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        (quality, aerial): (Option<FogQuality>, bool),
        render: [u32; 2],
    ) {
        let layout = crate::shading::fog::FogLayout::new(
            quality.map(|quality| (quality.volume().1, 1.)),
            aerial,
        );
        let (size, integrated_size) = match quality {
            Some(quality) => {
                let size = froxels(quality, render, device.limits().max_texture_dimension_3d);
                (size, [size[0], size[1], layout.slices()])
            }
            None if aerial => {
                let side = crate::shading::sky::AERIAL_SIDE;
                ([1; 3], [side, side, layout.slices()])
            }
            None => {
                let volumes = &mut self.volumes;
                volumes.integrate = None;
                if volumes.size == [1; 3] && volumes.integrated_size != [1; 3] {
                    *volumes = Volumes::new(device, &self.layouts, &self.uniform, ([1; 3], [1; 3]));
                }
                return;
            }
        };
        if self.volumes.size != size {
            self.volumes = Volumes::new(
                device,
                &self.layouts,
                &self.uniform,
                (size, integrated_size),
            );
        } else if self.volumes.integrated_size != integrated_size {
            self.volumes.resize_integrated(
                device,
                &self.layouts.filter,
                &self.uniform,
                integrated_size,
            );
        }
    }

    /// Whether the stage holds an aerial volume (bound to its integration)
    /// or an integrated volume made for aerial perspective alone.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn holds_aerial(&self) -> bool {
        let volumes = &self.volumes;
        volumes
            .integrate
            .as_ref()
            .is_some_and(|(bound, _)| *bound != self.no_aerial)
            || (volumes.size == [1; 3] && volumes.integrated_size != [1; 3])
    }

    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced; the next frame the fog runs in makes them again.
    pub fn forget_inputs(&mut self) {
        self.volumes.forget_inputs();
    }

    /// The integrated volume and its sampler, which group 0 binds.
    pub fn volume(&self) -> FogVolume<'_> {
        FogVolume {
            view: &self.volumes.integrated,
            sampler: &self.sampler,
        }
    }

    /// The froxels the last frame wrote, which its successor reprojects,
    /// the froxels its integration read and the integrated volume.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn test_volumes(&self) -> [&wgpu::TextureView; 3] {
        let volumes = &self.volumes;
        let last = volumes.holds.last();
        [
            &volumes.scattering[last],
            &volumes.scattering[volumes.integrated_from],
            &volumes.integrated,
        ]
    }

    /// Lights and integrates the frame's volume while the frame has fog,
    /// each column as deep as the frame's opaque depth lets a pixel read
    /// it, and composes it over the sky stage's `aerial` volume into the
    /// frame's one fog volume while aerial perspective is in effect, the
    /// integration alone without the fog.
    pub fn encode(&mut self, ctx: &mut FrameContext<'_>, aerial: Option<&wgpu::TextureView>) {
        let history = ctx.history;
        let volumes = &mut self.volumes;
        let held = volumes
            .holds
            .frame(&history, ctx.effective.fog.map(|_| ctx.input.fog.length));
        let Some(layout) = ctx.effective.fog_layout(ctx.input) else {
            return;
        };
        let aerial = aerial.filter(|_| layout.aerial_slices > 0);
        // Request every pipeline needed by this frame without short-circuiting,
        // so a planning pass queues all of them in one pass and lets them
        // compile concurrently across threads.
        let integrate_ready = self
            .integrate
            .get(ctx.compiler, "volumetric fog integration", || {
                let shader = self.shader.clone();
                let integrate_layout = self.layouts.integrate.clone();
                move |creator: &Creator<'_>| {
                    fog_pipeline(
                        creator,
                        shader.get(creator.device()),
                        "volumetric fog integration",
                        &[None, Some(&integrate_layout)],
                        INTEGRATE_ENTRY,
                        &[],
                    )
                }
            })
            .is_some();
        let (bounds_ready, inject_ready, filter_ready) = if held.is_some() {
            let bounds_ready = self
                .bounds
                .get(ctx.compiler, "volumetric fog bounds", || {
                    let shader = self.shader.clone();
                    let reach_layout = self.layouts.reach.clone();
                    let spread_layout = self.layouts.spread.clone();
                    move |creator: &Creator<'_>| {
                        let shader = shader.get(creator.device());
                        Creation::array([
                            fog_pipeline(
                                creator,
                                shader,
                                "volumetric fog column reach",
                                &[None, Some(&reach_layout)],
                                BOUND_COLUMNS_ENTRY,
                                &[],
                            ),
                            fog_pipeline(
                                creator,
                                shader,
                                "volumetric fog column bounds",
                                &[None, Some(&spread_layout)],
                                SPREAD_BOUNDS_ENTRY,
                                &[],
                            ),
                        ])
                    }
                })
                .is_some();
            let inject_ready = self
                .inject
                .get(ctx.compiler, "volumetric fog", || {
                    let shader = self.shader.clone();
                    let lit = ctx.bindings.lit.layout.clone();
                    let inject_layout = self.layouts.inject.clone();
                    move |creator: &Creator<'_>| {
                        fog_pipeline(
                            creator,
                            shader.get(creator.device()),
                            "volumetric fog injection",
                            &[Some(&lit), Some(&inject_layout)],
                            INJECT_ENTRY,
                            &[],
                        )
                    }
                })
                .is_some();
            let filter_ready = if ctx.effective.fog_filter {
                self.filter
                    .get(ctx.compiler, "volumetric fog filter", || {
                        let shader = self.shader.clone();
                        let filter_layout = self.layouts.filter.clone();
                        move |creator: &Creator<'_>| {
                            let shader = shader.get(creator.device());
                            Creation::array([0., 1.].map(|axis| {
                                fog_pipeline(
                                    creator,
                                    shader,
                                    "volumetric fog filter",
                                    &[None, Some(&filter_layout)],
                                    FILTER_FROXELS_ENTRY,
                                    &[("filter_axis", axis)],
                                )
                            }))
                        }
                    })
                    .is_some()
            } else {
                true
            };
            (bounds_ready, inject_ready, filter_ready)
        } else {
            (true, true, true)
        };
        if !(integrate_ready && bounds_ready && inject_ready && filter_ready) {
            return;
        }
        let integrate_pipeline = self.integrate.ready().expect("checked ready");
        let fog = ctx.input.fog;
        let camera = ctx.input.camera;
        let [width, height, _] = volumes.integrated_size;
        // The projection raster took: the camera's, clipped at its
        // reflector's plane in a reflected view.
        let view_from_ndc = glam::Mat4::from_cols_array_2d(&ctx.values.view.projection).inverse();
        let mut uniform = FroxelVolumeUniform {
            world_from_view: camera.view.inverse().to_cols_array_2d(),
            previous_clip_from_world: history.previous.to_cols_array_2d(),
            projection: crate::shading::fog::froxel_projection(camera.projection),
            medium_plane: ctx
                .views
                .reflected
                .map_or([0.; 4], |reflected| reflected.plane.to_array()),
            size: match held {
                Some(_) => volumes.size,
                None => [width, height, 0],
            },
            // The upper cycle selects unconditional jitter without growing
            // the interactive uniform or enabling temporal feedback.
            frame: history.noise(history.frames) % TEMPORAL_FRAMES
                + u32::from(history.capture.is_some()) * TEMPORAL_FRAMES,
            albedo: fog.albedo,
            density: fog.density.max(0.),
            render_size: ctx.sizes.render.map(|v| v as f32),
            length: fog.length,
            bound_reach: bound_reach(ctx.effective.fog_filter),
            height: fog.height,
            height_falloff: fog.height_falloff.max(0.),
            anisotropy: fog.anisotropy.clamp(-MAX_ANISOTROPY, MAX_ANISOTROPY),
            temporal_blend: if held.is_some_and(|(_, previous)| previous.is_some()) {
                TEMPORAL_REPROJECT_AMOUNT
            } else {
                0.
            },
            ambient: fog.ambient.max(0.),
            volume_count: 0,
            previous_length: held
                .and_then(|(_, previous)| previous)
                .unwrap_or(fog.length),
            start: fog.effective_start(),
            view_z_from_ndc: view_from_ndc.row(2).to_array(),
            view_w_from_ndc: view_from_ndc.row(3).to_array(),
            volume_layout: layout,
        };
        volumes.bind_aerial(
            ctx.device,
            &self.layouts.integrate,
            &self.uniform,
            (aerial.unwrap_or(&self.no_aerial), &self.sampler),
        );
        let Some((index, _)) = held else {
            // Aerial perspective alone: no froxels to light or filter.
            crate::counters::write_buffer(
                ctx.queue,
                &self.uniform,
                0,
                bytemuck::bytes_of(&uniform),
            );
            let mut passes = ComputeGroups::new(ctx.encoder, ctx.timing, "volumetric fog");
            let pass = passes.group("fog integration");
            pass.set_pipeline(integrate_pipeline);
            pass.set_bind_group(1, volumes.integrate_group(0, 0), &[]);
            pass.dispatch_workgroups(
                width.div_ceil(INTEGRATE_GROUP),
                height.div_ceil(INTEGRATE_GROUP),
                1,
            );
            return;
        };
        uniform.volume_count = self.reached.write(
            ctx.device,
            ctx.queue,
            &ctx.scene.transient.fog_volume_corners,
            camera.view,
            &uniform,
        );
        let fog_volumes = &ctx.scene.transient.fog_volumes;
        let reached = &self.reached.buffer;
        if volumes
            .inject
            .as_ref()
            .is_none_or(|(scene, bound, _)| scene != fog_volumes || bound != reached)
        {
            let groups = [0, 1].map(|index| {
                let view = wgpu::BindingResource::TextureView;
                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("volumetric fog injection"),
                    layout: &self.layouts.inject,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.uniform.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: view(&volumes.scattering[1 - index]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: view(&volumes.scattering[index]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: fog_volumes.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: reached.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 12,
                            resource: view(&volumes.bounds[index]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 13,
                            resource: view(&volumes.bounds[1 - index]),
                        },
                    ],
                })
            });
            volumes.inject = Some((fog_volumes.clone(), reached.clone(), groups));
        }
        crate::counters::write_buffer(ctx.queue, &self.uniform, 0, bytemuck::bytes_of(&uniform));
        let [x, y, z] = volumes.size;
        // The injection, the filter and the integration, with no encoder
        // command between them. Only the injection's layout has a group 0,
        // the lit one, which samples the volume the integration writes: a
        // dispatch's usage scope is the groups its pipeline's layout names,
        // so the group may stay set where they share a pass.
        let mut passes = ComputeGroups::new(ctx.encoder, ctx.timing, "volumetric fog");
        let pass = passes.group("fog injection");
        // The columns' bounds from the opaque depth, which every dispatch
        // after reads.
        let (reach, spread) =
            volumes.bound_groups(ctx.device, &self.layouts, &self.uniform, &ctx.targets.depth);
        let columns = [x.div_ceil(INTEGRATE_GROUP), y.div_ceil(INTEGRATE_GROUP)];
        let bounds_pipelines = self.bounds.ready().expect("checked ready");
        let inject_pipeline = self.inject.ready().expect("checked ready");
        for (pipeline, group) in bounds_pipelines.iter().zip([reach, &spread[index]]) {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(1, group, &[]);
            pass.dispatch_workgroups(columns[0], columns[1], 1);
        }
        let inject = &volumes.inject.as_ref().unwrap().2[index];
        pass.set_pipeline(inject_pipeline);
        pass.set_bind_group(0, ctx.bindings.camera_lit(), &[]);
        pass.set_bind_group(1, inject, &[]);
        pass.dispatch_workgroups(
            x.div_ceil(INJECT_GROUP),
            y.div_ceil(INJECT_GROUP),
            z.div_ceil(INJECT_GROUP),
        );
        // Godot's filter, after the history is kept and before integration
        // (fog.cpp volumetric_fog_update).
        volumes.integrated_from = index;
        if ctx.effective.fog_filter {
            let filter_pipelines = self.filter.ready().expect("checked ready");
            let pass = passes.group("fog filter");
            // A pass's invocations each filter a run along its axis.
            let groups = |side: u32, along: bool| {
                side.div_ceil(FILTER_GROUP * if along { FILTER_RUN } else { 1 })
            };
            for (axis, (pipeline, group)) in filter_pipelines
                .iter()
                .zip(&volumes.filter[index])
                .enumerate()
            {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(1, group, &[]);
                pass.dispatch_workgroups(groups(x, axis == 0), groups(y, axis == 1), z);
            }
            // A submitted frame may be retried without finish_frame. The
            // other volume then holds this frame, not its predecessor.
            volumes.holds.filtered(index);
            volumes.integrated_from = 1 - index;
        }
        let pass = passes.group("fog integration");
        pass.set_pipeline(integrate_pipeline);
        pass.set_bind_group(
            1,
            volumes.integrate_group(index, volumes.integrated_from),
            &[],
        );
        pass.dispatch_workgroups(x.div_ceil(INTEGRATE_GROUP), y.div_ceil(INTEGRATE_GROUP), 1);
    }
}

mod layouts;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
pub(crate) mod volume_froxels;
mod volumes;
