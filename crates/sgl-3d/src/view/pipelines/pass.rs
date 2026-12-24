//! The geometry passes: what each one draws, the colour targets it writes
//! and its depth test and write.
use crate::shading::gbuffer;

/// What a geometry pass writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum GeometryPass {
    OutlineFused(gbuffer::GBufferTargets, bool),
    OutlineStable {
        coated: bool,
        anisotropy: bool,
    },
    OutlineAnisotropy,
    OutlineColor {
        deferred_gi: bool,
        source_id: bool,
    },
    /// Lit colour with depth: probe captures and standalone camera draws.
    Forward,
    /// The G-buffer and depth: `coated` widens `MATERIAL` from `Rg8Unorm` to
    /// `Rgba8Unorm`, and `anisotropy` includes `ANISOTROPY` inline when the
    /// scene holds it and the device's attachment budget fits it.
    GBuffer {
        coated: bool,
        anisotropy: bool,
    },
    /// Depth alone, with no colour target: the fused form's prepass
    /// (`stages::opaque`), whose depth the fused pass shades at `Equal`.
    /// An opaque material's vertices are placed by position alone
    /// (`depth_vs`), a masked one's cut-out texels discarded
    /// (`depth_masked_fs`).
    Depth,
    /// Anisotropy over the G-buffer's depth, on devices whose attachment
    /// budget leaves it out of `GBuffer`.
    GBufferAnisotropy,
    /// Lit colour, its ambient light, motion and source identity over the
    /// G-buffer's depth, the camera's surfaces shadowed as `shadows` says,
    /// bound at group 3 (`shading::bind::shadow_mask` or
    /// `shading::bind::contact_shadow`). With `deferred_gi`
    /// (`Effective::deferred_gi`), the surfaces the dynamic GI cascades
    /// light whole leave that light out and write their response to it in
    /// its place, which the opaque stage's resolve lights once a pixel
    /// (`deferred_gi_enabled`, surface.wgsl).
    Lighting {
        shadows: crate::shading::programs::CameraShadows,
        deferred_gi: bool,
        source_id: bool,
    },
    /// `GBuffer` and `Lighting` in one pass at the depth prepass's depth
    /// (`Depth`), tested `Equal` without writing it, so each pixel is
    /// shaded once, its surfaces shadowed as `shadows` says, bound at group
    /// 3: the maps, or the contact mask (`shading::bind::contact_shadow`).
    /// The ray-traced shadow mask is never one: its stage reads the
    /// G-buffer this pass writes.
    Fused {
        shadows: crate::shading::programs::CameraShadows,
        deferred_gi: bool,
        targets: gbuffer::GBufferTargets,
    },
    /// A GPU-built directional cascade's casters, pulled as the camera's
    /// are, their positions from the positions slab their set binds.
    DirectionalShadow,
    /// A GPU-built directional cascade's paired casters of opaque materials
    /// (`shading::culling::CULL_PAIRED`, `SET_PAIRS`): `DirectionalShadow`'s,
    /// drawn indexed over `PAIRED_INDICES`, each slot pulling its corner.
    PairedShadow,
    /// A probe capture's directional cascades' casters, from a CPU-built
    /// list, indexed from the geometry slabs.
    CaptureShadow,
    /// A local-light shadow face's casters, indexed from the geometry slabs,
    /// and an outline's mask of its selected instances
    /// (`stages::outline`), drawn the same way from the camera.
    LocalShadow,
    /// Blended surfaces' lit colour over the beauty, premultiplied by their
    /// alpha, tested against the opaque depth without writing it, with the blended group 3
    /// (`shading::bind::blended`); with `temporal_masks`, also the temporal masks' reactive
    /// and transparency-and-composition masks (`mask_targets`).
    Blended {
        temporal_masks: bool,
        planar: bool,
        water: bool,
    },
    /// Blended receivers of screen-space reflections as the surface: their
    /// traced lobe into the receiver layer and their motion into the
    /// G-buffer's, over the surface depth, tested strictly nearer and
    /// written. Draws only the receiver batches of the blended list.
    Receivers,
    WaterReceiver,
    /// The temporal transparency and composition mask, 1 over the opaque
    /// surfaces whose shading changes where their geometry stands still
    /// (`Scene::shading_changes`), with the reactive mask kept
    /// (`composition_targets`): at the G-buffer's depth, a masked
    /// material's cut-out texels discarded; with `footprint`, a masked
    /// material whose shader's inputs were edited, over its whole
    /// rasterised footprint at or in front of the opaque depth, its cut-out
    /// texels included, since the edit may have cut out texels that showed
    /// in the last submitted frame.
    TemporalComposition {
        footprint: bool,
    },
    /// The planar coverage mask (`shading::planar_coverage`): 1 over the
    /// surfaces of the opaque and masked materials that name a planar
    /// reflector the view shows, at the surface depth, tested equal, so
    /// where the reflector's is the surface; a masked material's cut-out
    /// texels discarded. Its one target scales that by the draw's blend
    /// constant, the reflector's place among those the view shows.
    PlanarCoverage,
    /// The volume layers (`stages::transparent::volumes`): the depth of the
    /// nearest faces of the blended materials whose shader reads its volume
    /// path, over the far value, tested strictly nearer and written, with
    /// no colour: their front faces (`VolumeEntry`), their back faces
    /// (`VolumeExit`), and their back faces behind the exit layer's
    /// (`VolumeSecondExit`, which reads that layer through the blended
    /// group 3), the other side of a single-sided material culled
    /// (`PipelineKey::cull`). Draws only those batches of the blended list.
    VolumeEntry,
    VolumeExit,
    VolumeSecondExit,
}

impl GeometryPass {
    pub fn outline(self) -> bool {
        matches!(
            self,
            Self::OutlineFused(..)
                | Self::OutlineStable { .. }
                | Self::OutlineAnisotropy
                | Self::OutlineColor { .. }
        )
    }
    pub(super) fn caster(self) -> bool {
        matches!(
            self,
            Self::DirectionalShadow | Self::PairedShadow | Self::CaptureShadow | Self::LocalShadow
        )
    }

    /// Whether the pass draws a directional light's shadow cascades (camera
    /// or probe capture), which keep unclipped depth and draw both sides of
    /// every caster so single-sided shells block sunlight as voxel GI and
    /// ray-traced directional shadows do.
    pub(super) fn directional_caster(self) -> bool {
        matches!(
            self,
            Self::DirectionalShadow | Self::PairedShadow | Self::CaptureShadow
        )
    }

    /// Whether the pass draws a volume layer.
    pub fn volume(self) -> bool {
        matches!(
            self,
            Self::VolumeEntry | Self::VolumeExit | Self::VolumeSecondExit
        )
    }

    /// Whether the pass pulls its vertices instead of reading vertex
    /// buffers: every camera and probe pass, nonindexed, so that the split
    /// and fused forms rasterize one primitive stream (`source_vs`), and a
    /// GPU-built cascade's, whose draw instances are sections, nonindexed
    /// or, paired, indexed over a fixed pattern of slots; the CPU-built
    /// lists' shadow casters draw indexed positions (`CasterVertex`).
    /// Opaque casters take no screen-space derivatives, so a GPU-built cascade draws
    /// them indexed where their triangles pair; a masked material's casters
    /// sample its base map with implicit derivatives
    /// (`material_base_color`), so its GPU-built ones stay pulled.
    ///
    /// No camera or probe pass may draw indexed vertex buffers. On Apple
    /// GPUs (M5, Metal) an indexed geometry pass is not deterministic during
    /// a process's first frames, while the driver still grows the tiler's
    /// parameter buffer and splits passes into partial renders (Rosenzweig,
    /// "The Apple GPU and the impossible bug"): two encodes of the same pass
    /// in one frame differ at primitive-edge quads in every output that
    /// uses screen-space derivatives (the mapped normal, the
    /// variance-filtered roughness), by up to a few per cent, which FSR's
    /// history then keeps (#354). The same pass over pulled vertices is
    /// bit-exact between encodes and between runs, so camera passes that
    /// read no primitive index stay pulled too (D-180).
    pub fn pulled(self) -> bool {
        !matches!(self, Self::CaptureShadow | Self::LocalShadow)
    }

    /// Whether the pass pulls positions from a positions slab bound as
    /// group 3 (`shading::bind::caster_positions`): a GPU-built cascade's
    /// casters, or the GPU-built opaque depth prepass (`alpha == Alpha::Opaque`).
    pub fn binds_caster_positions(self, alpha: Alpha) -> bool {
        matches!(self, Self::DirectionalShadow | Self::PairedShadow)
            || (self == Self::Depth && alpha == Alpha::Opaque)
    }
}

/// The depth write and test of each pass. A material/depth prepass and its
/// Equal passes must select the same last draw when distinct materials have
/// indistinguishable device depth. The receiver pass tests strictly nearer,
/// so a receiver coplanar with opaque geometry leaves that the surface, and
/// the blended draw nearer or equal. The volume layers test strictly nearer
/// than what they hold, the far value or a face, so the first of two
/// coplanar faces is a layer's.
pub(crate) fn depth(pass: GeometryPass) -> (bool, wgpu::CompareFunction) {
    use wgpu::CompareFunction::*;
    match pass {
        GeometryPass::Forward
        | GeometryPass::DirectionalShadow
        | GeometryPass::PairedShadow
        | GeometryPass::CaptureShadow
        | GeometryPass::LocalShadow
        | GeometryPass::Receivers
        | GeometryPass::WaterReceiver
        | GeometryPass::VolumeEntry
        | GeometryPass::VolumeExit
        | GeometryPass::VolumeSecondExit => (true, Greater),
        GeometryPass::OutlineFused(..)
        | GeometryPass::OutlineStable { .. }
        | GeometryPass::GBuffer { .. }
        | GeometryPass::Depth => (true, GreaterEqual),
        GeometryPass::OutlineColor { .. }
        | GeometryPass::OutlineAnisotropy
        | GeometryPass::GBufferAnisotropy
        | GeometryPass::Lighting { .. }
        | GeometryPass::Fused { .. }
        | GeometryPass::TemporalComposition { footprint: false }
        | GeometryPass::PlanarCoverage => (false, Equal),
        GeometryPass::Blended { .. } | GeometryPass::TemporalComposition { footprint: true } => {
            (false, GreaterEqual)
        }
    }
}

/// The colour targets `pass` writes, using `ambient` (`gbuffer::ambient_format`)
/// for the ambient attachment and `None` for omitted optional MRTs
/// (`source_id`, `anisotropy`): the layout of its render pass, which the
/// backdrop draws drawn in that pass take too (`stages::opaque::backdrop`).
pub(crate) fn targets(
    pass: GeometryPass,
    ambient: wgpu::TextureFormat,
) -> Vec<Option<wgpu::TextureFormat>> {
    use GeometryPass::*;
    match pass {
        Forward => vec![Some(gbuffer::COLOR)],
        OutlineStable { coated, anisotropy } | GBuffer { coated, anisotropy } => {
            let mut targets = vec![
                Some(gbuffer::NORMAL),
                Some(gbuffer::material_format(coated)),
                Some(gbuffer::MOTION),
                Some(gbuffer::F0),
            ];
            if anisotropy {
                targets.push(Some(gbuffer::ANISOTROPY));
            }
            targets
        }
        OutlineAnisotropy | GBufferAnisotropy => vec![Some(gbuffer::ANISOTROPY)],
        OutlineColor {
            source_id,
            deferred_gi,
        }
        | Lighting {
            source_id,
            deferred_gi,
            ..
        } => vec![
            Some(gbuffer::COLOR),
            Some(gbuffer::response_format(ambient, deferred_gi)),
            Some(gbuffer::MOTION),
            source_id.then_some(gbuffer::SOURCE_ID),
        ],
        OutlineFused(targets, deferred_gi)
        | Fused {
            targets,
            deferred_gi,
            ..
        } => vec![
            Some(gbuffer::NORMAL),
            Some(gbuffer::material_format(targets.coated)),
            Some(gbuffer::MOTION),
            Some(gbuffer::F0),
            Some(gbuffer::COLOR),
            Some(gbuffer::response_format(ambient, deferred_gi)),
            targets.source_id.then_some(gbuffer::SOURCE_ID),
            targets.anisotropy.then_some(gbuffer::ANISOTROPY),
        ],
        Depth | DirectionalShadow | PairedShadow | CaptureShadow | LocalShadow => Vec::new(),
        Blended { .. } => vec![Some(gbuffer::COLOR)],
        Receivers | WaterReceiver => vec![Some(gbuffer::RECEIVER), Some(gbuffer::MOTION)],
        TemporalComposition { .. }
        | PlanarCoverage
        | VolumeEntry
        | VolumeExit
        | VolumeSecondExit => Vec::new(),
    }
}

/// Whether a device with `limits` takes a pass writing `formats`: their slot
/// count, and the active (`Some`) targets' bytes per sample as WebGPU counts
/// them, each format's byte cost after aligning the running total to its
/// component alignment
/// (https://gpuweb.github.io/gpuweb/#abstract-opdef-calculating-color-attachment-bytes-per-sample,
/// wgpu-core's `validate_color_attachment_bytes_per_sample`). That charges
/// Rgba8Unorm and Rg11b10Ufloat eight bytes although each stores four, and
/// `None` slots zero bytes.
pub(super) fn attachments_fit(
    limits: &wgpu::Limits,
    formats: &[Option<wgpu::TextureFormat>],
) -> bool {
    let bytes = formats.iter().flatten().fold(0, |total: u32, format| {
        total.next_multiple_of(format.target_component_alignment().unwrap())
            + format.target_pixel_byte_cost().unwrap()
    });
    formats.len() <= limits.max_color_attachments as usize
        && bytes <= limits.max_color_attachment_bytes_per_sample
}

use super::{Alpha, Scene, ShaderId, shading};

/// All passes share their frame, material and optional fourth group with
/// the layout specialised for a game's fields. Groups 1 and 2 specialise independently.
pub(super) struct PassLayout {
    pub(super) ordinary: wgpu::PipelineLayout,
    pub(super) frame: wgpu::BindGroupLayout,
    pub(super) material: wgpu::BindGroupLayout,
    pub(super) extra: Option<wgpu::BindGroupLayout>,
}

impl PassLayout {
    pub(super) fn for_shader(
        &self,
        scene: &Scene,
        shader: Option<ShaderId>,
        modifiers: shading::material::Modifiers,
        scene_layout: &wgpu::BindGroupLayout,
    ) -> wgpu::PipelineLayout {
        let inputs = shader.and_then(|id| scene.shaders.get(id).unwrap().inputs.as_deref());
        let modified = modifiers != Default::default();
        if inputs.is_none() && !modified {
            return self.ordinary.clone();
        }
        let material = modified.then(|| {
            shading::bind::group2::modified_layout(
                scene.materials.device(),
                scene.materials.tier(),
                modifiers,
            )
        });
        let groups = [
            Some(&self.frame),
            Some(inputs.map_or(scene_layout, |i| &i.layout)),
            Some(material.as_ref().unwrap_or(&self.material)),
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

/// Vertex and fragment entry points for the draw's program.
pub(super) fn entries(
    pass: GeometryPass,
    alpha: Alpha,
    shaded: bool,
    unclipped_depth: bool,
) -> (&'static str, Option<&'static str>) {
    use crate::shading::programs::*;
    use GeometryPass::*;
    let masked = alpha == Alpha::Mask;
    // Casters are depth-only: their cull selects the side that casts. A
    // directional cascade's depth is unclipped, so casters between the
    // light and the cascade are drawn at its near plane, as Bevy's
    // `UNCLIPPED_DEPTH_ORTHO` shadow views and Wicked's directional
    // shadow cameras draw them; a device without `DEPTH_CLIP_CONTROL`
    // emulates it in the shader, as Bevy does. A masked material's
    // casters discard what it cuts out, as Bevy's do (MAY_DISCARD).
    match pass {
        // A shader's masked casters take their coverage from its surface
        // function, whose context their vertices carry.
        DirectionalShadow if masked && shaded && !unclipped_depth => (
            SHADOW_PULLED_SHADED_MASKED_UNCLIPPED_VS_ENTRY,
            Some(SHADOW_SHADED_MASKED_UNCLIPPED_FS_ENTRY),
        ),
        DirectionalShadow if masked && shaded => (
            SHADOW_PULLED_SHADED_MASKED_VS_ENTRY,
            Some(SHADOW_SHADED_MASKED_FS_ENTRY),
        ),
        CaptureShadow if masked && shaded && !unclipped_depth => (
            SHADOW_SHADED_MASKED_UNCLIPPED_VS_ENTRY,
            Some(SHADOW_SHADED_MASKED_UNCLIPPED_FS_ENTRY),
        ),
        CaptureShadow | LocalShadow if masked && shaded => (
            SHADOW_SHADED_MASKED_VS_ENTRY,
            Some(SHADOW_SHADED_MASKED_FS_ENTRY),
        ),
        DirectionalShadow if masked && !unclipped_depth => (
            SHADOW_PULLED_MASKED_UNCLIPPED_VS_ENTRY,
            Some(SHADOW_MASKED_UNCLIPPED_FS_ENTRY),
        ),
        DirectionalShadow if masked => {
            (SHADOW_PULLED_MASKED_VS_ENTRY, Some(SHADOW_MASKED_FS_ENTRY))
        }
        DirectionalShadow if !unclipped_depth => (
            SHADOW_PULLED_UNCLIPPED_VS_ENTRY,
            Some(SHADOW_UNCLIPPED_FS_ENTRY),
        ),
        DirectionalShadow => (SHADOW_PULLED_VS_ENTRY, None),
        PairedShadow if !unclipped_depth => (
            SHADOW_PAIRED_UNCLIPPED_VS_ENTRY,
            Some(SHADOW_UNCLIPPED_FS_ENTRY),
        ),
        PairedShadow => (SHADOW_PAIRED_VS_ENTRY, None),
        CaptureShadow if masked && !unclipped_depth => (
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
        Depth if alpha == Alpha::Blend => (SOURCE_VS_ENTRY, Some(BLENDED_DEPTH_FS_ENTRY)),
        Depth => (DEPTH_VS_ENTRY, None),
        GBuffer {
            anisotropy: true, ..
        } => (SOURCE_VS_ENTRY, Some(STABLE_FS_ENTRY)),
        GBuffer {
            anisotropy: false, ..
        } => (SOURCE_VS_ENTRY, Some(STABLE_LEGACY_FS_ENTRY)),
        OutlineFused(..) => ("ink_vs", Some("ink_fused_fs")),
        OutlineStable {
            anisotropy: true, ..
        } => ("ink_vs", Some("ink_stable_fs")),
        OutlineStable {
            anisotropy: false, ..
        } => ("ink_vs", Some("ink_legacy_fs")),
        OutlineAnisotropy => ("ink_vs", Some("ink_anisotropy_fs")),
        OutlineColor { .. } => ("ink_vs", Some("ink_color_fs")),
        GBufferAnisotropy => (SOURCE_VS_ENTRY, Some(ANISOTROPY_FS_ENTRY)),
        Lighting { .. } => (SOURCE_VS_ENTRY, Some(SOURCE_FS_ENTRY)),
        Fused { .. } => (SOURCE_VS_ENTRY, Some(FUSED_OPAQUE_FS_ENTRY)),
        CaptureShadow if !unclipped_depth => {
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
    }
}
