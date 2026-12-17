//! The geometry pipelines: every pipeline that draws scene geometry from a
//! draw list, in one cache keyed by pass, by what the material and instance
//! require (face culling, alpha mode and deformed vertices: `variant`), by
//! the diagnostics layer constants and by whether the scene holds rectangle
//! lights and decals (`LitConstants`), and by the material's shader, whose
//! programs (`programs`) a pipeline is created from; the volume layers'
//! passes exist for the shaders that read their volume path, on the
//! Extended binding tier alone. The lighting pass while ray-traced
//! shadows run composes the shadow mask's provider (`shading::SHADOW_MASK`)
//! and binds the mask at its group 3; every other pass composes the
//! provider that holds no slot (`shading::SHADOW_MASK_NONE`). The lighting
//! pass while contact shadows run composes the contact provider
//! (`shading::CONTACT_SHADOW`) and binds the contact mask there instead;
//! every other pass composes the one that leaves the maps alone
//! (`shading::CONTACT_SHADOW_NONE`). Every program
//! composes the device tier's material-map provider. Lit group 0 is
//! shared by both tiers. No pipeline key holds the tier.
use crate::Scene;
use crate::content::identity::ShaderId;
use crate::shading::bind::{BindingTier, LitLayout};
use crate::shading::programs::*;
use crate::shading::{self, gbuffer};
use crate::view::compile::{Compiled, Compiler, Creation, Creator};
use crate::view::targets::{composition_targets, mask_targets};
use std::collections::HashMap;

mod key;
mod pass;
mod programs;
mod retention;
mod variant;
pub(crate) use crate::shading::programs::CameraShadows;
pub(crate) use key::{LayerConstants, LitConstants};
use key::{PipelineKey, Specialisation};
use pass::attachments_fit;
pub(crate) use pass::{GeometryPass, depth, targets};
use programs::{Program, ProgramSet};
pub(crate) use retention::PipelineSpecialisations;
pub(crate) use variant::{Alpha, Cull, Variant};

/// All passes share their frame, material and optional fourth group with
/// the layout specialised for a game's fields. Only group 1 changes.
struct PassLayout {
    ordinary: wgpu::PipelineLayout,
    frame: wgpu::BindGroupLayout,
    material: wgpu::BindGroupLayout,
    extra: Option<wgpu::BindGroupLayout>,
}

impl PassLayout {
    fn for_shader(&self, scene: &Scene, shader: Option<ShaderId>) -> wgpu::PipelineLayout {
        let Some(inputs) = shader.and_then(|id| scene.shaders.get(id).unwrap().inputs.as_deref())
        else {
            return self.ordinary.clone();
        };
        let groups = [
            Some(&self.frame),
            Some(&inputs.layout),
            Some(&self.material),
            self.extra.as_ref(),
        ];
        scene
            .materials
            .device()
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("geometry with game inputs"),
                bind_group_layouts: &groups[..3 + usize::from(self.extra.is_some())],
                immediate_size: 0,
            })
    }
}

pub(crate) struct GeometryPipelines {
    /// Group 0 lit, then scene and material.
    lit: PassLayout,
    scene: wgpu::BindGroupLayout,
    /// `lit`'s, then the blended group 3.
    blended: PassLayout,
    wet: Option<PassLayout>,
    scene_layout: wgpu::BindGroupLayout,
    /// `lit`'s, then the shadow mask's group 3.
    shadow_masked: PassLayout,
    /// `lit`'s, then the contact mask's group 3.
    contact_shadowed: PassLayout,
    water: HashMap<CameraShadows, PassLayout>,
    /// Group 0 shadow, then scene and material.
    shadow: PassLayout,
    /// `shadow`'s, then the caster positions group 3, for the GPU-built
    /// cascades' casters.
    pulled_shadow: PassLayout,
    /// The programs of materials without a shader.
    programs: ProgramSet,
    /// The programs of each shader a material names, dropped with their
    /// pipelines when none does.
    shader_programs: HashMap<ShaderId, ProgramSet>,
    /// Each a slot: a frame creates a missing pipeline where it binds it,
    /// and a planning pass queues it as a compile job.
    cache: HashMap<PipelineKey, Compiled<wgpu::RenderPipeline>>,
    compiler: Compiler,
    current: Specialisation,
    /// A light or material toggled back can reuse its previous pipelines.
    previous: Option<Specialisation>,
    /// Whether `GBuffer` writes anisotropy itself; otherwise
    /// `GBufferAnisotropy` does when the scene holds anisotropy.
    pub anisotropy_inline: bool,
    /// Precomputed `Fused` attachment-budget fit for each of the 8
    /// `GBufferTargets` combinations (AR-14: zero per-frame allocations).
    fused_fits: [bool; 8],
    ambient_format: wgpu::TextureFormat,
    /// Whether the device draws `DirectionalShadow` with unclipped depth
    /// (`DEPTH_CLIP_CONTROL`); otherwise its casters emulate it.
    unclipped_depth: bool,
    /// The device's binding tier, which every program's material maps and
    /// group 2's layout follow.
    pub tier: BindingTier,
}

impl GeometryPipelines {
    /// The camera lighting's layout, with what `shadows` binds at group 3.
    fn camera_layout(&self, shadows: CameraShadows) -> &PassLayout {
        match shadows {
            CameraShadows::Maps => &self.lit,
            CameraShadows::ShadowMask => &self.shadow_masked,
            CameraShadows::ContactMask => &self.contact_shadowed,
            wet => &self.water[&wet],
        }
    }

    /// Create only the receiver layout the camera uses, on its first use.
    pub fn water_layout(
        &mut self,
        device: &wgpu::Device,
        shadows: CameraShadows,
    ) -> &wgpu::BindGroupLayout {
        let base = &self.lit;
        self.water
            .entry(shadows)
            .or_insert_with(|| {
                let extra = shading::bind::caustics::lighting(device, shadows);
                let scene = &self.scene;
                let ordinary = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("water receiver"),
                    bind_group_layouts: &[
                        Some(&base.frame),
                        Some(scene),
                        Some(&base.material),
                        Some(&extra),
                    ],
                    immediate_size: 0,
                });
                PassLayout {
                    ordinary,
                    frame: base.frame.clone(),
                    material: base.material.clone(),
                    extra: Some(extra),
                }
            })
            .extra
            .as_ref()
            .unwrap()
    }

    /// Create the shared layouts for this device and leave the cache empty
    /// until a frame or probe capture binds a geometry pipeline.
    pub fn new(
        device: &wgpu::Device,
        compiler: &Compiler,
        lit: &LitLayout,
        [
            shadow,
            scene,
            blended,
            shadow_mask,
            contact_shadow,
            positions,
        ]: [&wgpu::BindGroupLayout; 6],
    ) -> Self {
        let tier = lit.tier;
        let lit = &lit.layout;
        let layout = |label, groups: &[&wgpu::BindGroupLayout]| PassLayout {
            frame: groups[0].clone(),
            material: groups[2].clone(),
            extra: groups.get(3).copied().cloned(),
            ordinary: device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &groups.iter().map(|&group| Some(group)).collect::<Vec<_>>(),
                immediate_size: 0,
            }),
        };
        let limits = device.limits();
        let ambient_format = gbuffer::ambient_format(device);
        let material = &shading::bind::material(device, tier);
        let anisotropy_inline = attachments_fit(
            &limits,
            &targets(
                GeometryPass::GBuffer {
                    coated: true,
                    anisotropy: true,
                },
                ambient_format,
            ),
        );
        let fused_fits = std::array::from_fn(|slot| {
            attachments_fit(
                &limits,
                &targets(
                    GeometryPass::Fused {
                        shadows: CameraShadows::Maps,
                        deferred_gi: false,
                        targets: gbuffer::GBufferTargets::from_slot(slot),
                    },
                    ambient_format,
                ),
            )
        });
        Self {
            lit: layout("lit scene geometry", &[lit, scene, material]),
            scene: scene.clone(),
            water: HashMap::new(),
            wet: None,
            scene_layout: scene.clone(),
            blended: layout("blended scene geometry", &[lit, scene, material, blended]),
            shadow_masked: layout(
                "shadow-masked scene lighting",
                &[lit, scene, material, shadow_mask],
            ),
            contact_shadowed: layout(
                "contact-shadowed scene lighting",
                &[lit, scene, material, contact_shadow],
            ),
            shadow: layout("shadow casters", &[shadow, scene, material]),
            pulled_shadow: layout(
                "GPU-built cascade casters",
                &[shadow, scene, material, positions],
            ),
            programs: ProgramSet::default_set(),
            shader_programs: HashMap::new(),
            cache: HashMap::new(),
            compiler: compiler.clone(),
            current: (LayerConstants::ALL, LitConstants::default(), false, true),
            previous: None,
            anisotropy_inline,
            fused_fits,
            ambient_format,
            unclipped_depth: device
                .features()
                .contains(wgpu::Features::DEPTH_CLIP_CONTROL),
            tier,
        }
    }

    /// Whether the device's attachment budget fits `Fused` with `gbuffer`.
    pub fn fused_fits(&self, gbuffer: gbuffer::GBufferTargets) -> bool {
        self.fused_fits[gbuffer.slot()]
    }

    /// Whether the device's attachment budget fits all 8 `Fused` MRTs at once.
    #[cfg(test)]
    pub fn fused_supported(&self) -> bool {
        self.fused_fits(gbuffer::GBufferTargets::ALL)
    }

    /// Select the constants for this frame or capture. Keep the current and
    /// previous specialisations, and only shaders still named by a material
    /// of this scene. Shader generations are unique across scenes.
    #[cfg(test)]
    pub fn specialise(&mut self, layers: LayerConstants, scene: &Scene) {
        self.specialise_for(layers, scene, true);
    }

    pub fn specialise_for(&mut self, layers: LayerConstants, scene: &Scene, soft_shadows: bool) {
        // The geometry pipelines' keys leave out what only the ray traces
        // read (`LitConstants::occlusion_specular`), so it is no change of
        // their specialisation.
        let next = (
            layers,
            LitConstants {
                occlusion_specular: false,
                ray_hdr: false,
                ..LitConstants::of(scene)
            },
            scene.materials.counts.holds_transmissive(),
            soft_shadows,
        );
        let changed = next != self.current;
        if changed {
            self.previous = Some(std::mem::replace(&mut self.current, next));
        }
        let shaders = self.shader_programs.len();
        self.shader_programs
            .retain(|&id, _| scene.shaders.get(id).is_ok_and(|shader| shader.users > 0));
        if changed || self.shader_programs.len() != shaders {
            self.cache.retain(|key, _| {
                (key.specialised(next) || self.previous.is_some_and(|s| key.specialised(s)))
                    && key
                        .shader
                        .is_none_or(|id| self.shader_programs.contains_key(&id))
            });
        }
    }

    /// Called when an executor binds a draw. GPU-built lists need the pipeline
    /// for the issued indirect command even when culling leaves zero instances.
    /// None in a planning pass (`Renderer::compile`) while the pipeline is
    /// missing: the pass queues its compile job and the caller leaves the
    /// draw out.
    pub fn with_pipeline<T>(
        &mut self,
        scene: &Scene,
        pass: GeometryPass,
        variant: Variant,
        shader: Option<ShaderId>,
        use_pipeline: impl FnOnce(&wgpu::RenderPipeline) -> T,
    ) -> Option<T> {
        let (layers, lit, transmission, soft_shadows) = self.current;
        let key = PipelineKey::new(
            pass,
            variant,
            shader,
            (layers, lit),
            transmission,
            soft_shadows,
        );
        // When a picture leaves, the same surface can still be visible.
        // Queue its ordinary forward variant while planning the picture.
        if self.compiler.planning()
            && let GeometryPass::Blended {
                temporal_masks,
                planar: true,
                water,
            } = pass
        {
            let mut fallback = key;
            fallback.pass = GeometryPass::Blended {
                temporal_masks,
                planar: false,
                water,
            };
            self.pipeline(scene, fallback);
        }
        if let Some(pipeline) = self.cache.get(&key).and_then(Compiled::ready) {
            return Some(use_pipeline(pipeline));
        }
        self.pipeline(scene, key)
            .map(|pipeline| use_pipeline(pipeline))
    }

    /// `key`'s pipeline: created in place by a frame, queued by a planning
    /// pass.
    fn pipeline(&mut self, scene: &Scene, key: PipelineKey) -> Option<&mut wgpu::RenderPipeline> {
        if self
            .cache
            .get(&key)
            .is_some_and(|slot| slot.ready().is_some())
        {
            return self.cache.get_mut(&key).and_then(Compiled::ready_mut);
        }
        let (label, job) = self.job(scene, key);
        let shader_group = {
            use std::hash::{Hash, Hasher};
            let mut canonical = key;
            canonical.variant.cull = Cull::None;
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            canonical.hash(&mut hasher);
            hasher.finish().max(1)
        };
        let compiler = self.compiler.clone();
        self.cache
            .entry(key)
            .or_default()
            .get_grouped(&compiler, label, shader_group, || job)
    }

    /// The shader modules and pipelines it holds for game shaders.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn shader_programs(&self) -> (usize, usize) {
        (
            self.shader_programs.values().map(ProgramSet::modules).sum(),
            self.cache
                .iter()
                .filter(|(key, pipeline)| key.shader.is_some() && pipeline.ready().is_some())
                .count(),
        )
    }

    /// `key`'s label and what creates its pipeline, on whichever thread
    /// runs it: it owns the device, the layout, the program's module (made
    /// there if no pipeline has needed it) and the descriptor's values.
    fn job(
        &mut self,
        scene: &Scene,
        key: PipelineKey,
    ) -> (
        &'static str,
        impl Fn(&Creator<'_>) -> Creation<wgpu::RenderPipeline> + wgpu::WasmNotSend + 'static,
    ) {
        use GeometryPass::*;

        let masked = key.variant.alpha == Alpha::Mask;
        let shaded = key.shader.is_some();
        let vertex_buffers = &shading::vertex::GEOMETRY_BUFFERS;
        let (program, layout, label) = match key.pass {
            DirectionalShadow | PairedShadow => {
                (Program::Caster, &self.pulled_shadow, "shadow caster")
            }
            CaptureShadow | LocalShadow => (Program::Caster, &self.shadow, "shadow caster"),
            Blended { water: true, .. } => {
                let device = scene.materials.device();
                let layout = self.wet.get_or_insert_with(|| {
                    let frame = shading::bind::water_frame(device, true);
                    let ordinary = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("wet blended geometry"),
                        bind_group_layouts: &[
                            Some(&frame),
                            Some(&self.scene_layout),
                            Some(&self.blended.material),
                            self.blended.extra.as_ref(),
                        ],
                        immediate_size: 0,
                    });
                    PassLayout {
                        frame,
                        ordinary,
                        material: self.blended.material.clone(),
                        extra: self.blended.extra.clone(),
                    }
                });
                (
                    Program::Geometry(GeometryForm::WaterBlended),
                    &*layout,
                    "wet blended geometry",
                )
            }
            Blended { .. } => (
                Program::Geometry(GeometryForm::Blended),
                &self.blended,
                "blended scene geometry",
            ),
            Receivers | WaterReceiver => (
                Program::Geometry(GeometryForm::Plain),
                &self.lit,
                "blended receivers",
            ),
            TemporalComposition { .. } => (
                Program::Geometry(GeometryForm::Plain),
                &self.lit,
                "temporal composition of moving surfaces",
            ),
            PlanarCoverage => (
                Program::Geometry(GeometryForm::Plain),
                &self.lit,
                "planar reflector coverage",
            ),
            VolumeEntry | VolumeExit => (
                Program::Geometry(GeometryForm::Plain),
                &self.lit,
                "volume layer",
            ),
            // The second exit reads the exit layer at its blended binding,
            // which the plain program declares on the Extended tier.
            VolumeSecondExit => (
                Program::Geometry(GeometryForm::Plain),
                &self.blended,
                "second exit volume layer",
            ),
            Lighting { shadows, .. } => (
                Program::Geometry(GeometryForm::Camera { shadows }),
                self.camera_layout(shadows),
                if shadows.has_water() {
                    "water receiver"
                } else {
                    "scene lighting"
                },
            ),
            Fused { shadows, .. } => (
                Program::Geometry(GeometryForm::Camera { shadows }),
                self.camera_layout(shadows),
                if shadows.has_water() {
                    "water receiver"
                } else {
                    "fused scene geometry and lighting"
                },
            ),
            Depth => (
                Program::Geometry(GeometryForm::Plain),
                &self.lit,
                "opaque depth prepass",
            ),
            _ => (
                Program::Geometry(GeometryForm::Plain),
                &self.lit,
                "lit scene geometry",
            ),
        };
        let layout = layout.for_shader(scene, key.shader);
        let tier = self.tier;
        let programs = match key.shader {
            Some(id) => self
                .shader_programs
                .entry(id)
                .or_insert_with(|| ProgramSet::of(scene, id)),
            None => &mut self.programs,
        };
        let module = programs.module(tier, program, key.variant.occlusion_specular);
        // Casters are depth-only: their cull selects the side that casts. A
        // directional cascade's depth is unclipped, so casters between the
        // light and the cascade are drawn at its near plane, as Bevy's
        // `UNCLIPPED_DEPTH_ORTHO` shadow views and Wicked's directional
        // shadow cameras draw them; a device without `DEPTH_CLIP_CONTROL`
        // emulates it in the shader, as Bevy does. A masked material's
        // casters discard what it cuts out, as Bevy's do (MAY_DISCARD).
        let (vertex, fragment) = match key.pass {
            // A shader's masked casters take their coverage from its surface
            // function, whose context their vertices carry.
            DirectionalShadow if masked && shaded && !self.unclipped_depth => (
                SHADOW_PULLED_SHADED_MASKED_UNCLIPPED_VS_ENTRY,
                Some(SHADOW_SHADED_MASKED_UNCLIPPED_FS_ENTRY),
            ),
            DirectionalShadow if masked && shaded => (
                SHADOW_PULLED_SHADED_MASKED_VS_ENTRY,
                Some(SHADOW_SHADED_MASKED_FS_ENTRY),
            ),
            CaptureShadow if masked && shaded && !self.unclipped_depth => (
                SHADOW_SHADED_MASKED_UNCLIPPED_VS_ENTRY,
                Some(SHADOW_SHADED_MASKED_UNCLIPPED_FS_ENTRY),
            ),
            CaptureShadow | LocalShadow if masked && shaded => (
                SHADOW_SHADED_MASKED_VS_ENTRY,
                Some(SHADOW_SHADED_MASKED_FS_ENTRY),
            ),
            DirectionalShadow if masked && !self.unclipped_depth => (
                SHADOW_PULLED_MASKED_UNCLIPPED_VS_ENTRY,
                Some(SHADOW_MASKED_UNCLIPPED_FS_ENTRY),
            ),
            DirectionalShadow if masked => {
                (SHADOW_PULLED_MASKED_VS_ENTRY, Some(SHADOW_MASKED_FS_ENTRY))
            }
            DirectionalShadow if !self.unclipped_depth => (
                SHADOW_PULLED_UNCLIPPED_VS_ENTRY,
                Some(SHADOW_UNCLIPPED_FS_ENTRY),
            ),
            DirectionalShadow => (SHADOW_PULLED_VS_ENTRY, None),
            PairedShadow if !self.unclipped_depth => (
                SHADOW_PAIRED_UNCLIPPED_VS_ENTRY,
                Some(SHADOW_UNCLIPPED_FS_ENTRY),
            ),
            PairedShadow => (SHADOW_PAIRED_VS_ENTRY, None),
            CaptureShadow if masked && !self.unclipped_depth => (
                SHADOW_MASKED_UNCLIPPED_VS_ENTRY,
                Some(SHADOW_MASKED_UNCLIPPED_FS_ENTRY),
            ),
            CaptureShadow | LocalShadow if masked => {
                (SHADOW_MASKED_VS_ENTRY, Some(SHADOW_MASKED_FS_ENTRY))
            }
            Forward => (SOURCE_VS_ENTRY, Some(FS_ENTRY)),
            // A masked material's prepass evaluates its coverage, which
            // takes the whole fragment; a blended material writes depth
            // only in a displaced planar reflector's picture.
            Depth if masked => (SOURCE_VS_ENTRY, Some(DEPTH_MASKED_FS_ENTRY)),
            Depth if key.variant.alpha == Alpha::Blend => {
                (SOURCE_VS_ENTRY, Some(BLENDED_DEPTH_FS_ENTRY))
            }
            Depth => (DEPTH_VS_ENTRY, None),
            GBuffer {
                anisotropy: true, ..
            } => (SOURCE_VS_ENTRY, Some(STABLE_FS_ENTRY)),
            GBuffer {
                anisotropy: false, ..
            } => (SOURCE_VS_ENTRY, Some(STABLE_LEGACY_FS_ENTRY)),
            GBufferAnisotropy => (SOURCE_VS_ENTRY, Some(ANISOTROPY_FS_ENTRY)),
            Lighting { .. } => (SOURCE_VS_ENTRY, Some(SOURCE_FS_ENTRY)),
            Fused { .. } => (SOURCE_VS_ENTRY, Some(FUSED_OPAQUE_FS_ENTRY)),
            CaptureShadow if !self.unclipped_depth => {
                (SHADOW_UNCLIPPED_VS_ENTRY, Some(SHADOW_UNCLIPPED_FS_ENTRY))
            }
            CaptureShadow | LocalShadow => (SHADOW_VS_ENTRY, None),
            Blended {
                temporal_masks: false,
                ..
            } => (SOURCE_VS_ENTRY, Some(BLENDED_FS_ENTRY)),
            Blended {
                temporal_masks: true,
                ..
            } => (SOURCE_VS_ENTRY, Some(BLENDED_MASKED_FS_ENTRY)),
            Receivers | WaterReceiver => (SOURCE_VS_ENTRY, Some(RECEIVER_FS_ENTRY)),
            TemporalComposition { .. } => (SOURCE_VS_ENTRY, Some(TEMPORAL_COMPOSITION_FS_ENTRY)),
            PlanarCoverage => (SOURCE_VS_ENTRY, Some(PLANAR_COVERAGE_FS_ENTRY)),
            VolumeEntry => (SOURCE_VS_ENTRY, Some(VOLUME_ENTRY_FS_ENTRY)),
            VolumeExit => (SOURCE_VS_ENTRY, Some(VOLUME_EXIT_FS_ENTRY)),
            VolumeSecondExit => (SOURCE_VS_ENTRY, Some(VOLUME_SECOND_EXIT_FS_ENTRY)),
        };
        let unclipped_depth = key.pass.directional_caster() && self.unclipped_depth;
        // Blended surfaces blend over the beauty premultiplied, their colour
        // carrying its alpha (blended_color in geometry.wgsl), as Filament
        // ef1a133 blends both its transparent and fade modes (One,
        // OneMinusSrcAlpha; docs_src/src_markdeep/Filament.md.html,
        // Transparency) and Bevy 9d12036 its `Premultiplied` materials
        // (crates/bevy_pbr/src/render/mesh.rs 3534–3541).
        let blend = matches!(key.pass, Blended { .. })
            .then_some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
        // The lighting pass keeps the motion its G-buffer pass wrote at the
        // same depth (location 2), which the sky in its pass completes.
        let mut targets: Vec<_> = targets(key.pass, self.ambient_format)
            .into_iter()
            .enumerate()
            .map(|(location, format)| {
                format.map(|format| wgpu::ColorTargetState {
                    format,
                    blend,
                    write_mask: if matches!(key.pass, Lighting { .. }) && location == 2 {
                        wgpu::ColorWrites::empty()
                    } else {
                        wgpu::ColorWrites::ALL
                    },
                })
            })
            .collect();
        if matches!(
            key.pass,
            Blended {
                temporal_masks: true,
                ..
            }
        ) {
            targets.extend(mask_targets());
        }
        if matches!(key.pass, TemporalComposition { .. }) {
            targets.extend(composition_targets());
        }
        if key.pass == PlanarCoverage {
            targets.push(shading::planar_coverage::target());
        }
        let mut constants = key.constants();
        if key.pass.caster() {
            constants.push(("caster_has_shader", f64::from(u8::from(shaded))));
        }
        if key.pass == Depth && key.variant.alpha == Alpha::Opaque {
            constants.push(("depth_has_shader", f64::from(u8::from(shaded))));
        }
        let (depth_write, depth_compare) = depth(key.pass);
        let pulled = key.pass.pulled();
        let cull_mode = key.cull().face();
        let create = move |creator: &Creator<'_>| {
            let module = module.get(creator.device());
            creator.render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(vertex),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    buffers: if pulled {
                        &vertex_buffers[..1]
                    } else {
                        vertex_buffers
                    },
                },
                fragment: fragment.map(|fragment| wgpu::FragmentState {
                    module,
                    entry_point: Some(fragment),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    targets: &targets,
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode,
                    unclipped_depth,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: gbuffer::DEPTH,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(depth_compare),
                    stencil: Default::default(),
                    // Casters store their depth unbiased: receivers offset
                    // instead, by their normal and depth bias
                    // (shadow_receiver_offset / shadow_receiver_offset_directional).
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        (label, create)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod primary_depth_precision_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod specialisation_tests;
