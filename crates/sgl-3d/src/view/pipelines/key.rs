//! What keys a geometry pipeline besides its pass and variant: the
//! diagnostics layers and the lit constants compiled into it, and the
//! constants each key sets.
use super::{Alpha, Cull, GeometryPass, Variant};
use crate::Scene;
use crate::content::identity::ShaderId;
use crate::settings::DisabledLayers;
use crate::shading::bind::group2;

/// The geometry shader's diagnostics layers, compiled as pipeline constants.
/// Every layer is on outside diagnostics builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LayerConstants {
    pub normal_maps: bool,
    pub bump_maps: bool,
    pub instance_emission: bool,
}

impl LayerConstants {
    pub const ALL: Self = Self {
        normal_maps: true,
        bump_maps: true,
        instance_emission: true,
    };

    /// Every layer `disable` keeps on.
    pub fn new(disable: &DisabledLayers) -> Self {
        Self {
            normal_maps: !disable.normal_maps,
            bump_maps: !disable.bump_maps,
            instance_emission: !disable.instance_emission,
        }
    }

    /// Only the diagnostic switches that change evaluated material maps.
    pub(crate) fn material_maps(self) -> Self {
        Self {
            normal_maps: self.normal_maps,
            bump_maps: self.bump_maps,
            ..Self::ALL
        }
    }

    fn map_constants(self) -> [(&'static str, f64); 2] {
        [
            ("normal_maps_enabled", f64::from(u8::from(self.normal_maps))),
            ("bump_maps_enabled", f64::from(u8::from(self.bump_maps))),
        ]
    }

    fn constants(self) -> Vec<(&'static str, f64)> {
        self.map_constants()
            .into_iter()
            .chain([(
                "instance_emission_enabled",
                f64::from(u8::from(self.instance_emission)),
            )])
            .collect()
    }
}

/// What lit shading compiles in only while the scene holds it, so a scene
/// without it pays nothing for it: the lit passes' and the world-space
/// reflection trace's constants that follow the scene's content.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct LitConstants {
    /// Local lights (`local_lights_enabled` in surface.wgsl), compiled in only
    /// while the scene holds at least one local light so sun-only scenes drop
    /// the clustered local-light loop and skip cluster lookups when decals are
    /// also absent.
    pub local_lights: bool,
    /// Clearcoat (`clearcoat_enabled` in surface.wgsl), compiled in only while
    /// a material or custom shader (`may_coat`) may coat a surface, dropping
    /// coat normal sampling, Fresnel, lobes and roughness filtering otherwise.
    pub clearcoat: bool,
    /// Anisotropy and non-unit environment scale (`anisotropy_enabled` in
    /// surface.wgsl), compiled in only while a material holds either, dropping
    /// tangent-frame anisotropy resolution and the anisotropic GGX branch
    /// otherwise.
    pub anisotropy: bool,
    /// Rectangle lights' shading (`rect_lights_enabled` in lights.wgsl), as
    /// Godot specialises its clustered pass on `cluster_has_area_light`.
    pub rect_lights: bool,
    /// Spot lights' cone attenuation and shadow filtering (`spot_lights_enabled`
    /// in light_records.wgsl), compiled in only while the scene holds a spot light
    /// so scenes without spot lights drop `local_shadow_spot_soft` from their
    /// fragment shaders.
    pub spot_lights: bool,
    /// Decals (`decals_enabled` in decals.wgsl). Neither Godot, whose
    /// clustered pass walks each cluster's decals whatever the scene holds,
    /// nor Bevy, whose `CLUSTERED_DECALS_ARE_USABLE` follows the device,
    /// specialises on them; the trade is a compile when the first decal is
    /// added or the last removed.
    pub decals: bool,
    /// Iridescent films (`films_enabled` in surface.wgsl), whose evaluation
    /// costs every lit fragment occupancy where it is compiled in, as
    /// Filament compiles it only into a material that has one
    /// (`MATERIAL_HAS_IRIDESCENCE`); the trade is a compile when the first
    /// filmed material is added or the last loses its film.
    pub films: bool,
    /// Sheens (`sheens_enabled` in surface.wgsl), compiled in only while a
    /// material has one, as Filament compiles its sheen only into a
    /// material that has one (`MATERIAL_HAS_SHEEN_COLOR`).
    pub sheens: bool,
    /// Diffuse transmission (`diffuse_transmission_enabled` in
    /// surface.wgsl): the transmitted lobe, its back-side shadows and
    /// indirect light, compiled in only while a material passes diffuse
    /// light through, as Bevy compiles it only into a material that does
    /// (`STANDARD_MATERIAL_DIFFUSE_TRANSMISSION`).
    pub diffuse_transmission: bool,
    /// Spot lights' cookies (`light_cookies_enabled` in light_cookie.wgsl),
    /// sampled only while the scene holds a cookied light, as Godot
    /// specialises its forward pipelines on `use_light_projector` (for each
    /// drawn element a projector reaches, where this follows the scene).
    pub light_cookies: bool,
    /// An occlusion map of its own and the specular and specular colour
    /// maps at ray hits (`occlusion_specular_maps_enabled`, declared in
    /// surface.wgsl and read in surface_ray.wgsl), sampled only while a
    /// material has one in effect,
    /// so a scene without them traces what it did before they existed.
    /// Raster takes them by material (`Variant::occlusion_specular`), so
    /// the geometry pipelines' keys leave this out.
    pub occlusion_specular: bool,
    /// Only the two hit-shading pipelines take this override.
    pub ray_hdr: bool,
    /// Only world reflection rays shade visible toon hits.
    pub ray_toon: bool,
}

impl LitConstants {
    /// What `scene` holds.
    pub fn of(scene: &Scene) -> Self {
        Self {
            local_lights: !scene.lights.is_empty(),
            clearcoat: scene.materials.counts.holds_clearcoat(),
            anisotropy: scene.materials.counts.holds_anisotropy(),
            rect_lights: scene.lights.holds_rect(),
            spot_lights: scene.lights.holds_spot(),
            decals: !scene.decals.is_empty(),
            films: scene.materials.counts.holds_films(),
            sheens: scene.materials.counts.holds_sheens(),
            diffuse_transmission: scene.materials.counts.holds_diffuse_transmission(),
            light_cookies: scene.lights.holds_cookie(),
            occlusion_specular: scene.materials.counts.holds_occlusion_specular(),
            ray_hdr: false,
            ray_toon: false,
        }
    }

    pub fn constants(self) -> [(&'static str, f64); 11] {
        [
            (
                "local_lights_enabled",
                f64::from(u8::from(self.local_lights)),
            ),
            ("clearcoat_enabled", f64::from(u8::from(self.clearcoat))),
            ("anisotropy_enabled", f64::from(u8::from(self.anisotropy))),
            ("rect_lights_enabled", f64::from(u8::from(self.rect_lights))),
            ("spot_lights_enabled", f64::from(u8::from(self.spot_lights))),
            ("decals_enabled", f64::from(u8::from(self.decals))),
            ("films_enabled", f64::from(u8::from(self.films))),
            ("sheens_enabled", f64::from(u8::from(self.sheens))),
            (
                "diffuse_transmission_enabled",
                f64::from(u8::from(self.diffuse_transmission)),
            ),
            (
                "light_cookies_enabled",
                f64::from(u8::from(self.light_cookies)),
            ),
            (
                "occlusion_specular_maps_enabled",
                f64::from(u8::from(self.occlusion_specular)),
            ),
        ]
    }
}

/// What a geometry pipeline's constants specialise on: the diagnostics
/// layers, the lit constants, whether the blended passes compile
/// transmission in, and whether soft shadow filtering is compiled in.
pub(super) type Specialisation = (LayerConstants, LitConstants, bool, bool);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PipelineKey {
    pub(super) pass: GeometryPass,
    pub(super) variant: Variant,
    /// The material's shader, whose programs it is created from; none for
    /// SGL3D's default provider's.
    pub(super) shader: Option<ShaderId>,
    layers: LayerConstants,
    lit: LitConstants,
    /// A blended pass's transmission (`transmission_enabled` in
    /// transmission.wgsl), compiled in only while the scene holds a
    /// transmissive material, so blended surfaces pay nothing for it
    /// otherwise, as `films` does for films.
    transmission: bool,
    /// Contact-hardening soft shadow filtering (`soft_shadows_enabled` in
    /// shadow_sampling.wgsl), compiled into camera lighting passes only while
    /// `ShadowFilter::Soft` is in effect.
    soft_shadows: bool,
}

impl PipelineKey {
    /// Shader-driven masked casters and depth-prepass draws take the
    /// diagnostics that can affect their alpha discard; other
    /// casters, plain depth-prepass draws and the volume layers take no layer
    /// or lit constants;
    /// indexed casters read the positions they are given, deformed or not,
    /// and pulled ones pull a deforming instance's deformed positions. Only
    /// the blended passes take `transmission`.
    pub fn new(
        pass: GeometryPass,
        variant: Variant,
        shader: Option<ShaderId>,
        (layers, lit): (LayerConstants, LitConstants),
        transmission: bool,
        soft_shadows: bool,
    ) -> Self {
        let depth_only = pass.outline() || pass.caster() || pass == GeometryPass::Depth;
        let constant = depth_only || pass.volume();
        let shaded_mask = variant.alpha == Alpha::Mask && shader.is_some();
        // The map bindings the pass's programs sample: none for a caster or
        // the depth prepass of an opaque material, the base map alone for a
        // masked material's without a shader (material_base_color), else
        // every one.
        let sampled: u32 = if !samples_maps(pass, variant.alpha) {
            0
        } else if depth_only && shader.is_none() {
            1 << group2::map_slot(group2::BASE_MAP)
        } else {
            u32::MAX
        };
        // Whether the pass's programs read the occlusion and specular maps:
        // every pass that samples every map but those whose outputs take
        // neither occlusion nor F0 (the receivers' traced lobe, which takes
        // only the G-buffer's lit bit of them, the depth prepass's, the
        // temporal composition's and the planar reflectors' coverage and the
        // anisotropy target),
        // unless a game's shader, which
        // may read them for coverage, runs there; never the volume layers,
        // which evaluate no material. Where they are not read, their
        // bindings are no binding the pass samples, so they key none of its
        // variants.
        let reads_occlusion_specular = sampled == u32::MAX
            && !pass.volume()
            && (shader.is_some()
                || !matches!(
                    pass,
                    GeometryPass::Receivers
                        | GeometryPass::WaterReceiver
                        | GeometryPass::Depth
                        | GeometryPass::TemporalComposition { .. }
                        | GeometryPass::PlanarCoverage
                        | GeometryPass::GBufferAnisotropy
                ));
        let sampled = if reads_occlusion_specular {
            sampled
        } else {
            sampled & !occlusion_specular_slots()
        };
        Self {
            pass,
            shader,
            variant: Variant {
                cull: if pass.directional_caster() {
                    Cull::None
                } else {
                    variant.cull
                },
                deformed: variant.deformed && pass.pulled(),
                shader_sampled: variant.shader_sampled & sampled,
                // Whether a sampled map takes the second set or a
                // transform, as the sampled bindings' mask or none: each
                // map's own bit is the record's (`map_uv_bits`), so
                // materials whose maps take them differently share
                // pipelines, and a key reduced again is unchanged.
                uv1: if variant.uv1 & sampled != 0 {
                    sampled
                } else {
                    0
                },
                transformed: if variant.transformed & sampled != 0 {
                    sampled
                } else {
                    0
                },
                toon: variant.toon
                    && matches!(
                        pass,
                        GeometryPass::Forward
                            | GeometryPass::Fused { .. }
                            | GeometryPass::Lighting { .. }
                            | GeometryPass::Blended { .. }
                    ),
                occlusion_specular: variant.occlusion_specular && reads_occlusion_specular,
                ..variant
            },
            layers: if pass.caster() && shaded_mask {
                layers.material_maps()
            } else if (pass.outline() || pass == GeometryPass::Depth) && shaded_mask {
                LayerConstants { ..layers }
            } else if constant {
                LayerConstants::ALL
            } else {
                layers
            },
            lit: if constant {
                LitConstants::default()
            } else {
                LitConstants {
                    occlusion_specular: false,
                    ray_hdr: false,
                    ray_toon: false,
                    ..lit
                }
            },
            transmission: transmission && matches!(pass, GeometryPass::Blended { .. }),
            soft_shadows: soft_shadows
                && matches!(
                    pass,
                    GeometryPass::Lighting { .. }
                        | GeometryPass::Fused { .. }
                        | GeometryPass::Blended { .. }
                ),
        }
    }

    /// The faces its pipeline culls: none in directional shadow passes
    /// (`DirectionalShadow`, `PairedShadow`, `CaptureShadow`), so single-sided
    /// shells block sunlight as voxel GI and ray-traced directional shadows do
    /// (Godot b13043816a's `CULL_VARIANT_DOUBLE_SIDED` / Wicked Engine
    /// 4323a33c's `RSTYPE_SHADOW_DOUBLESIDED`); its variant's, which are the
    /// back of a single-sided material at the batch's pose (`Cull::of`), in
    /// local shadows and camera passes; and the other side, the material's
    /// front, in the exit volume layers. A double-sided material's batches
    /// cull nothing in any pass: they hold poses of either winding, so the
    /// volume layers' fragment entries choose its side (`volume_entry_fs` and
    /// its siblings).
    pub(super) fn cull(self) -> Cull {
        match self.pass {
            GeometryPass::VolumeExit | GeometryPass::VolumeSecondExit => {
                self.variant.cull.mirrored()
            }
            GeometryPass::WaterReceiver => Cull::None,
            pass if pass.directional_caster() => Cull::None,
            _ => self.variant.cull,
        }
    }

    /// Whether the key belongs to this specialisation. Plain casters and
    /// volume layers belong to every specialisation; shader-driven masked
    /// casters follow the material-map diagnostics.
    pub(super) fn specialised(
        self,
        (layers, lit, transmission, soft_shadows): Specialisation,
    ) -> bool {
        self == Self::new(
            self.pass,
            self.variant,
            self.shader,
            (layers, lit),
            transmission,
            soft_shadows,
        )
    }

    /// The pipeline constants: a masked material's discard (`alpha_mask`,
    /// material_raster.wgsl), for the pulled passes deformed vertices, and
    /// for the camera and probe passes the layers and the lit constants and
    /// whether they write motion (`motion_vertices`, material_shader.wgsl:
    /// not probe captures, the lighting pass, the anisotropy fallback, the
    /// blended draws, the depth prepass, the temporal composition mask, the
    /// planar coverage mask or the volume layers), and for the blended passes
    /// whether transmission is compiled in.
    pub(super) fn constants(self) -> Vec<(&'static str, f64)> {
        // The temporal composition's footprint marks cut-out texels too.
        let discards = self.variant.alpha == Alpha::Mask
            && self.pass != (GeometryPass::TemporalComposition { footprint: true });
        let masked = ("alpha_mask", f64::from(u8::from(discards)));
        let deformed = (
            "deformed_vertices",
            f64::from(u8::from(self.variant.deformed)),
        );
        let constant = self.pass.outline()
            || self.pass.caster()
            || self.pass == GeometryPass::Depth
            || self.pass.volume();
        let opaque_depth = self.pass == GeometryPass::Depth && self.variant.alpha == Alpha::Opaque;
        let mut constants = Vec::new();
        if self.pass.caster() && self.variant.alpha == Alpha::Mask && self.shader.is_some() {
            constants.extend(self.layers.map_constants());
        }
        if !self.pass.caster() && !opaque_depth {
            constants.extend(self.layers.constants());
            if !constant {
                constants.extend(self.lit.constants());
            }
            constants.push((
                "soft_shadows_enabled",
                f64::from(u8::from(self.soft_shadows)),
            ));
            let motion = !matches!(
                self.pass,
                GeometryPass::Forward
                    | GeometryPass::Lighting { .. }
                    | GeometryPass::GBufferAnisotropy
                    | GeometryPass::OutlineAnisotropy
                    | GeometryPass::Blended { .. }
                    | GeometryPass::Depth
                    | GeometryPass::TemporalComposition { .. }
                    | GeometryPass::PlanarCoverage
            ) && !self.pass.volume();
            constants.push(("motion_vertices", f64::from(u8::from(motion))));
        }
        // The camera's opaque lighting alone leaves the dynamic GI cascades'
        // light to the opaque stage's resolve.
        if let GeometryPass::Lighting { deferred_gi, .. }
        | GeometryPass::Fused { deferred_gi, .. } = self.pass
        {
            constants.push(("deferred_gi_enabled", f64::from(u8::from(deferred_gi))));
        }
        if samples_maps(self.pass, self.variant.alpha) {
            constants.push(masked);
            constants.push((
                "material_shader_sampled_maps",
                f64::from(self.variant.shader_sampled),
            ));
            constants.push((
                "material_uv1_enabled",
                f64::from(u8::from(self.variant.uv1 != 0)),
            ));
            constants.push((
                "material_transforms_enabled",
                f64::from(u8::from(self.variant.transformed != 0)),
            ));
        }
        if self.pass.pulled() {
            constants.push(deformed);
        }
        if self.variant.toon {
            constants.push(("raster_toon_enabled", 1.));
        }
        if self.pass == GeometryPass::WaterReceiver {
            constants.push(("water_receiver", 1.));
        }
        if let GeometryPass::Blended { planar, .. } = self.pass {
            constants.push(("planar_receiver", f64::from(u8::from(planar))));
            constants.push((
                "transmission_enabled",
                f64::from(u8::from(self.transmission)),
            ));
        }
        constants
    }
}

/// The map bindings of an occlusion map of its own and the specular and
/// specular colour maps, a bit by `MAP_BINDINGS` index: those a program
/// samples only with their sampling provider (`Variant::occlusion_specular`).
fn occlusion_specular_slots() -> u32 {
    [
        group2::OCCLUSION_MAP,
        group2::SPECULAR_MAP,
        group2::SPECULAR_COLOR_MAP,
    ]
    .into_iter()
    .fold(0, |bits, binding| bits | 1 << group2::map_slot(binding))
}

/// Whether `pass`'s programs sample a material of `alpha`'s maps
/// (material_raster.wgsl), so take its `alpha_mask`,
/// `material_shader_sampled_maps`, `material_uv1_enabled` and
/// `material_transforms_enabled` constants: every pass but a caster or the
/// depth prepass of an opaque material, which reads no texel.
fn samples_maps(pass: GeometryPass, alpha: Alpha) -> bool {
    !(pass.caster() || ((pass.outline() || pass == GeometryPass::Depth) && alpha == Alpha::Opaque))
        || alpha == Alpha::Mask
}
