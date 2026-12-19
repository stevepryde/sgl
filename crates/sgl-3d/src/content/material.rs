//! A material's values, which `Scene::material` reads and
//! `Scene::set_material` replaces, and how its alpha is used.
use super::asset::Material;
use super::identity::{PlanarReflectorId, RenderTextureId};
use super::shader::MaterialShader;

/// How a material uses its alpha: glTF's `alphaMode`, with Bevy's
/// `AlphaMode` names (Bevy 9d12036, its phases and pipeline keys in
/// `crates/bevy_pbr/src/material.rs`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum AlphaMode {
    /// Alpha is ignored.
    #[default]
    Opaque,
    /// Opaque where the base alpha reaches `cutoff` and cut out below it, in
    /// every view, shadow and ray (glTF `MASK` and its `alphaCutoff`).
    Mask { cutoff: f32 },
    /// Blended over what lies behind it, sorted back to front by each mesh's
    /// bounds centre (glTF `BLEND`, which loads with both fields false). It
    /// casts no raster shadow. Rays pass through by default. Unmarked, it writes no
    /// depth or motion. Marked `receives_screen_space_reflections`, it is the
    /// surface the frame's screen-space reflections trace and its temporal
    /// effects reproject at the pixels where it is the nearest receiver:
    /// water or glass that reflects the scene in front of it.
    Blend {
        receives_screen_space_reflections: bool,
        /// Whether alpha fades its reflected and transmitted diffuse light
        /// and its emission, its reflections and highlights keeping their full
        /// strength, as glass
        /// does (Filament's `transparent` blending). False fades all of its
        /// light, glTF's alpha as coverage (Filament's `fade`).
        keeps_specular: bool,
    },
}

/// Coordinates of a repeating detail normal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DetailProjection {
    /// The mesh's first UV set.
    Uv,
    /// Three planes in render-frame world space.
    Triplanar,
}

/// A secondary linear normal map over the base lobe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MicroDetail {
    pub projection: DetailProjection,
    /// Positive repeats per UV unit or world metre.
    pub scale: f32,
    /// Nonnegative normal strength.
    pub strength: f32,
    /// Eye distances in metres where detail starts fading and disappears.
    pub fade_start: f32,
    pub fade_end: f32,
}

/// Water film on the dielectric fraction of a surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wetness {
    /// From dry (0) to fully covered (1).
    pub level: f32,
    /// From sealed (0) to fully porous (1). Controls diffuse darkening.
    pub porosity: f32,
}

/// One layer of a material's scrolling normals
/// ([`SurfaceMaterial::normal_layers`]): the material's normal map drawn at
/// its own scale, moving across the surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormalLayer {
    /// The direction and speed the layer moves across the surface, in the
    /// material's UV units per second along U and V. SGL3D rounds it to a
    /// whole number of repeats of the layer's map per hour, so the layer is
    /// where it was an hour earlier and long sessions keep their precision:
    /// in steps of 1/(3600 × `scale`) UV units per second, at most half a
    /// step off, and a layer slower than 1/7200 of a repeat per second
    /// stands still. At most 2^24 repeats per hour (about 4660 a second).
    pub velocity: [f32; 2],
    /// How many times the normal map repeats per unit of the material's UVs;
    /// positive.
    pub scale: f32,
    /// How much of the layer's slopes the surface takes, with the
    /// material's `normal_scale`: 1 as the map is authored, 0 none.
    pub strength: f32,
}

impl Default for NormalLayer {
    /// The map as authored, at the material's UVs, standing still.
    fn default() -> Self {
        Self {
            velocity: [0.; 2],
            scale: 1.,
            strength: 1.,
        }
    }
}

/// What one instance changes of the materials its model draws with
/// ([`Scene::set_instance_material_override`](crate::Scene::set_instance_material_override)):
/// a tint, alpha and emission controls, kept in the instance's own record,
/// so the materials, the model and its other instances stay as they are and
/// overridden instances still share their draws. The camera, shadow casters
/// and rays all take it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialOverride {
    /// Linear RGB multiplier of the base colour of every mesh the instance
    /// draws. Each channel must be finite and nonnegative.
    pub tint: [f32; 3],
    /// Multiplier of their alpha, clamped to `0..=1`. Below `0.999` it fades
    /// the instance: its opaque materials are drawn blended by their alpha,
    /// cast no shadow and stop no ray. A masked material stays masked and
    /// cuts out by the product. A blended one blends by it and tests it
    /// against any ray cutoff. Must be finite.
    pub alpha: f32,
    /// Linear RGB added to the light each of its meshes emits, after the
    /// material's emission and emission map. Each channel must be finite and
    /// nonnegative.
    pub emissive: [f32; 3],
    /// Whether the instance may contribute its own emission to diffuse GI.
    /// Set false on fixtures backed by an analytic light. The camera and
    /// reflections retain the glow. True respects each material's choice.
    pub emits_into_gi: bool,
}

impl Default for MaterialOverride {
    fn default() -> Self {
        Self {
            tint: [1.0; 3],
            alpha: 1.0,
            emissive: [0.0; 3],
            emits_into_gi: true,
        }
    }
}

impl MaterialOverride {
    /// The alpha below which an override fades its instance.
    const FADES_BELOW: f32 = 0.999;

    /// Whether this override leaves every base material unchanged.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.tint == [1.0; 3]
            && self.alpha == 1.0
            && self.emissive == [0.0; 3]
            && self.emits_into_gi
    }

    /// Whether its factors are finite and nonnegative (with `alpha` finite).
    pub(crate) fn valid(&self) -> bool {
        self.tint.iter().all(|v| v.is_finite() && *v >= 0.0)
            && self.emissive.iter().all(|v| v.is_finite() && *v >= 0.0)
            && self.alpha.is_finite()
    }

    /// Its alpha as applied: within `0..=1`.
    pub(crate) fn applied_alpha(&self) -> f32 {
        self.alpha.clamp(0.0, 1.0)
    }

    /// Whether it fades its instance, whose opaque materials are then drawn
    /// blended (`Instance::draws_blended`).
    pub(crate) fn fades(&self) -> bool {
        self.applied_alpha() < Self::FADES_BELOW
    }
}

/// Two-band lit diffuse shading. Components are linear, finite in
/// `0..=1` and stored at eight-bit normalized precision on the GPU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToonShading {
    /// Colour of the dark band and indirect fill in sun shadow.
    pub shadow_tint: [f32; 3],
    /// Band transition width, zero for a hard step.
    pub softness: f32,
    /// Screen-space diffuse occlusion only. Material occlusion still applies.
    pub diffuse_ao_strength: f32,
    /// Grazing highlight under the first active directional light.
    pub rim_color: [f32; 3],
}

impl Default for ToonShading {
    fn default() -> Self {
        Self {
            shadow_tint: [0.7; 3],
            softness: 0.,
            diffuse_ao_strength: 1.,
            rim_color: [0.; 3],
        }
    }
}

/// A material's values, read by [`Scene::material`](crate::Scene::material)
/// and replaced by [`Scene::set_material`](crate::Scene::set_material).
/// Author initial content with [`asset::Material`](crate::asset::Material);
/// the textures it was added with stay as they were.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceMaterial {
    /// Linear RGB base multiplier, each channel finite and nonnegative, and
    /// alpha in `0..=1`.
    pub base: [f32; 4],
    /// Linear RGB emission, each channel finite and nonnegative.
    pub emission: [f32; 3],
    /// Metallic factor in `0..=1`.
    pub metallic: f32,
    /// Perceptual roughness in `0..=1`.
    pub roughness: f32,
    /// Index of refraction, at least 1 or `f32::INFINITY`, which sets the
    /// dielectric F0, ((ior − 1) / (ior + 1))²: 1.5 gives 0.04, water's 1.33
    /// 0.02 ([`asset::Material::ior`](crate::asset::Material::ior)).
    pub ior: f32,
    /// Strength of the dielectric specular reflection in `0..=1`: 1 as the
    /// IOR gives it, 0 none. It scales the dielectric F0 and is its
    /// reflectance at grazing incidence (F90), which metallic mixes toward 1.
    pub specular: f32,
    /// Linear tint of the dielectric F0, finite and nonnegative: the F0 is
    /// the IOR's times this, at most 1, times `specular`.
    pub specular_color: [f32; 3],
    /// How much of the material's occlusion map applies, in `0..=1`; nothing
    /// without one
    /// ([`asset::Material::occlusion_texture`](crate::asset::Material::occlusion_texture)).
    pub occlusion_strength: f32,
    /// Clearcoat intensity in `0..=1`, which a clearcoat map's red channel
    /// multiplies.
    pub clearcoat: f32,
    /// Clearcoat perceptual roughness in `0..=1`, which a clearcoat
    /// roughness map's green channel multiplies.
    pub coat_roughness: f32,
    /// Finite scale applied to the clearcoat normal map's tangent-space X and Y
    /// components ([`Material::coat_normal_scale`]).
    pub coat_normal_scale: f32,
    /// A thin film's strength in `0..=1`, which an iridescence map's red
    /// channel multiplies ([`Material::iridescence`]).
    pub iridescence: f32,
    /// The film's index of refraction, at least 1.
    pub iridescence_ior: f32,
    /// The film's thinnest and thickest thickness in nanometres, each finite
    /// and nonnegative ([`Material::iridescence_thickness`]).
    pub iridescence_thickness: [f32; 2],
    /// A sheen's linear colour, each channel in `0..=1`, which a sheen
    /// colour map's RGB multiplies ([`Material::sheen_color`]): black none.
    pub sheen_color: [f32; 3],
    /// The sheen's perceptual roughness in `0..=1`, which a sheen roughness
    /// map's alpha multiplies ([`Material::sheen_roughness`]).
    pub sheen_roughness: f32,
    /// The share in `0..=1` of the light the base diffuses that passes to
    /// the surface's other side, which a diffuse transmission map's alpha
    /// multiplies ([`Material::diffuse_transmission`]): 0 none.
    pub diffuse_transmission: f32,
    /// The linear colour of the light it passes through, each channel finite
    /// and nonnegative, which a diffuse transmission colour map's RGB multiplies
    /// ([`Material::diffuse_transmission_color`]).
    pub diffuse_transmission_color: [f32; 3],
    /// Finite scale of the normal map's tangent-space X and Y.
    pub normal_scale: f32,
    /// Scrolling normals: the normal map drawn as two layers that move
    /// across the surface, their slopes added as superposed waves' are, at
    /// the frame's `FrameInput::elapsed_seconds`: water's moving waves, with
    /// no geometry uploaded per frame. Needs a normal map that repeats on
    /// both axes. `None` draws the map once at the material's UVs.
    pub normal_layers: Option<[NormalLayer; 2]>,
    /// Optional raster detail. Requires the asset's detail image.
    pub micro_detail: Option<MicroDetail>,
    /// Optional dielectric water film in raster shading.
    pub wetness: Option<Wetness>,
    /// Finite bump height multiplier: the height change over one pixel times this
    /// tilts a rasterised surface (the camera's and probe captures'), as
    /// three.js's `bumpScale`, and over one metre at a world-space
    /// reflection or dynamic GI ray's hit, which therefore usually shows the
    /// bump stronger (specs/decisions.md D-45).
    pub bump_scale: f32,
    /// The share of the light behind the surface that passes through it,
    /// refracted, in `0..=1` (`KHR_materials_transmission`), in place of
    /// that share of its diffuse light: glass, water, clear plastic. The
    /// sheen and coat dim it with the rest of the base light. A
    /// material with any transmission is drawn with the blended surfaces
    /// whatever its alpha mode (its alpha still covers as the mode says): it
    /// writes no depth, G-buffer or motion unless it is a `Blend` receiver
    /// of screen-space reflections, takes no ambient occlusion and casts no
    /// shadow, rays pass through it and probe captures leave it out, and
    /// what it shows through it is the opaque frame behind it, blurred by
    /// its roughness, not other blended or transmissive surfaces. Give glass
    /// its own material: a transmission map's zeros do not make the rest of
    /// the material opaque. On a device of the `Basic` binding tier, and
    /// in what screen-space reflections see of it, the light behind it
    /// passes unrefracted and unblurred, dimmed by the mean over colour
    /// channels of what the refracted light passes, so without its tint.
    pub transmission: f32,
    /// The thickness of the volume beneath the surface, in the mesh's units
    /// (the instance's scale applies), which the transmitted light crosses
    /// (`KHR_materials_volume`): 0 is a thin wall, which bends no light; a
    /// thicker one is a closed volume, whose back faces are not drawn.
    pub thickness: f32,
    /// The distance in metres light travels through the volume before white
    /// light takes `attenuation_color` (Beer-Lambert), positive, or
    /// `f32::INFINITY` for no attenuation.
    pub attenuation_distance: f32,
    /// The linear colour white light turns into at `attenuation_distance`,
    /// each channel in `0..=1`.
    pub attenuation_color: [f32; 3],
    /// How far transmitted light's colours spread, as 20 over the Abbe
    /// number, nonnegative (`KHR_materials_dispersion`): 0 none, 0.33 crown
    /// glass, 2 an exaggerated prism.
    pub dispersion: f32,
    /// Anisotropy strength in `0..=1`; zero is isotropic.
    pub anisotropy_strength: f32,
    /// Counter-clockwise tangent-space rotation of the anisotropy direction,
    /// in radians.
    pub anisotropy_rotation: f32,
    /// Multiplier of the environment's diffuse and specular light, finite
    /// and nonnegative.
    pub environment_scale: f32,
    /// Visibility group: every bit must be enabled by the frame's mask.
    /// Zero is always visible.
    pub visibility_group: u32,
    /// Whether the material bypasses lighting.
    pub unlit: bool,
    /// Optional two-band diffuse shading. Incompatible with unlit.
    pub toon: Option<crate::ToonShading>,
    /// Optional scene-linear contour on opaque or masked geometry.
    pub outline: Option<crate::MaterialOutline>,
    /// Whether global illumination gathers the light the material gives off
    /// itself (its emission, and an unlit material's whole colour): today
    /// the dynamic GI volume's probe rays. Set it false on a fixture that a
    /// scene light stands for, such as a lamp's glowing panel beside its
    /// rectangle light, so its light reaches other surfaces once, through
    /// the light, as Unity's emission "Global Illumination: None" keeps a
    /// glowing material's light out of its GI. The surface still glows,
    /// shows in reflections, blocks the probes' rays and, when lit, bounces
    /// the light that reaches it.
    pub emits_into_gi: bool,
    /// Whether both sides of each triangle are drawn.
    pub double_sided: bool,
    pub alpha: AlphaMode,
    /// For non-transmitting Blend, test authored coverage against this
    /// cutoff (0..=1) on rays. None keeps the surface transparent to rays.
    /// Directional shadow rays still respect the authored caster flag.
    pub ray_alpha_cutoff: Option<f32>,
    /// The game's shader (`Scene::add_shader`) its surfaces are evaluated
    /// through, which a game names with `Scene::set_material` after adding
    /// the material (an authored material has none): its vertex function
    /// places every vertex in every view that rasterises it and its surface
    /// function finishes every fragment from these values and the maps,
    /// with what culling allows for its displacement. Its parameters start as zeros
    /// (`Scene::set_shader_parameters`). A shader material's surface counts
    /// as moving for the temporal composition mask, and its `double_sided` holds
    /// even for a volume (`thickness` above 0). Rays, bakes and the static
    /// layers of local-light shadows see its rest geometry and these values.
    /// None by default.
    pub shader: Option<MaterialShader>,
    /// The render texture (`Scene::add_render_texture`) whose picture is
    /// its emission map in place of the image it was added with, which a
    /// game names with `Scene::set_material` after adding the material (an
    /// authored material has none): the surface emits the picture, decoded
    /// to linear as an sRGB image is, times `emission`. An in-world
    /// monitor: set `emission` to the screen's brightness and `base` to
    /// black, and add its material with an emission map whose sampler wraps
    /// `ClampToEdge` (a white texel will do), since the picture is sampled
    /// with the emission map's sampler, else the material's bound one, and
    /// the default repeats. Raster passes, probe captures among them, sample the picture;
    /// rays and dynamic GI see the material as it was added, its emission
    /// map or none. While the picture changes, the surface counts as moving
    /// for the temporal composition mask. None by default.
    pub emission_render_texture: Option<RenderTextureId>,
    /// The planar reflector (`Scene::add_planar_reflector`) whose plane the
    /// material's surfaces lie in, which a game names with
    /// `Scene::set_material` after adding the material (an authored
    /// material has none): each view that shows such a surface renders the
    /// scene mirrored in the plane and the surface's specular lobe takes
    /// that picture in place of its environment and probe specular, at the
    /// level `Settings::planar_reflections` chooses. A mirror: `metallic` 1,
    /// `roughness` 0 and a white `base`; water: a dielectric with a low
    /// `roughness` and moving `normal_layers`, which bend the picture. An
    /// opaque or masked mirror stays sharp up to the reflection cutoff.
    /// A blended material must be a lit `Blend` receiver with positive
    /// transmission. Its nearest surface filters the picture by roughness
    /// and may move around the plane within its shader displacement bound.
    /// Rays, dynamic GI and probe captures see the material without the
    /// picture. Opaque and masked surfaces mark temporal composition while
    /// showing the picture. A blended receiver that owns the surface writes
    /// depth and motion and leaves both temporal masks clear. None by default.
    pub planar_reflector: Option<PlanarReflectorId>,
}

impl Default for SurfaceMaterial {
    /// The values of the default authored material
    /// (`asset::Material::default()`, glTF 2.0's), lit by the whole
    /// environment (`environment_scale` 1). Set what
    /// differs and take the rest with `..Default::default()`, or from
    /// [`Scene::material`](crate::Scene::material) to change a material's
    /// current values.
    fn default() -> Self {
        Self::authored(&Material::default())
    }
}

impl SurfaceMaterial {
    pub(crate) fn blend_ray_mask(&self) -> Option<f32> {
        self.ray_alpha_cutoff
            .filter(|_| matches!(self.alpha, AlphaMode::Blend { .. }) && !self.transmissive())
    }

    pub(crate) fn active_detail(&self) -> Option<MicroDetail> {
        self.micro_detail.filter(|d| d.strength > 0.)
    }

    pub(crate) fn active_wetness(&self) -> Option<Wetness> {
        self.wetness.filter(|w| w.level > 0.)
    }

    /// The values of an authored material, as a scene adds them.
    pub(crate) fn authored(m: &Material) -> Self {
        Self {
            base: m.base,
            emission: m.emissive,
            metallic: m.metallic,
            roughness: m.roughness,
            ior: m.ior,
            specular: m.specular,
            specular_color: m.specular_color,
            occlusion_strength: m.occlusion_strength,
            clearcoat: m.clearcoat,
            coat_roughness: m.coat_roughness,
            coat_normal_scale: m.coat_normal_scale,
            iridescence: m.iridescence,
            iridescence_ior: m.iridescence_ior,
            iridescence_thickness: m.iridescence_thickness,
            sheen_color: m.sheen_color,
            sheen_roughness: m.sheen_roughness,
            diffuse_transmission: m.diffuse_transmission,
            diffuse_transmission_color: m.diffuse_transmission_color,
            normal_scale: m.normal_scale,
            normal_layers: m.normal_layers,
            micro_detail: m.micro_detail,
            wetness: m.wetness,
            bump_scale: m.bump_scale,
            transmission: m.transmission,
            thickness: m.thickness,
            attenuation_distance: m.attenuation_distance,
            attenuation_color: m.attenuation_color,
            dispersion: m.dispersion,
            anisotropy_strength: m.anisotropy_strength,
            anisotropy_rotation: m.anisotropy_rotation,
            environment_scale: 1.,
            visibility_group: m.visibility_group,
            unlit: m.unlit,
            toon: m.toon,
            outline: m.outline,
            emits_into_gi: m.emits_into_gi,
            double_sided: m.double_sided,
            alpha: m.alpha,
            ray_alpha_cutoff: None,
            shader: None,
            emission_render_texture: None,
            planar_reflector: None,
        }
    }

    /// Whether the material is drawn by the transparent stage rather than
    /// with opaque surfaces: blended, or transmissive whatever its alpha
    /// mode. This is the population every view, cache and ray takes it by.
    pub(crate) fn blended(&self) -> bool {
        matches!(self.alpha, AlphaMode::Blend { .. }) || self.transmissive()
    }

    /// Whether light behind it passes through it, refracted.
    pub(crate) fn transmissive(&self) -> bool {
        self.transmission > 0.
    }

    /// Whether it bounds a volume, whose back faces are not drawn
    /// (`KHR_materials_volume`: `doubleSided` does not apply to a volume).
    /// A material with a shader is the game's to shade on either side
    /// (its surface context's `front`), so its `double_sided` holds.
    pub(crate) fn volume(&self) -> bool {
        self.transmissive() && self.thickness > 0. && self.shader.is_none()
    }

    /// Whether the material is a blended receiver of screen-space
    /// reflections.
    pub(crate) fn receives_screen_space_reflections(&self) -> bool {
        matches!(
            self.alpha,
            AlphaMode::Blend {
                receives_screen_space_reflections: true,
                ..
            }
        )
    }

    /// Whether every view draws both faces of its meshes: a double-sided
    /// material's, but a volume's (`volume`) front faces alone.
    pub(crate) fn two_sided(&self) -> bool {
        self.double_sided && !self.volume()
    }

    /// Toon shading and camera ink do not change GI transport.
    pub(crate) fn transport_changed(&self, other: &Self) -> bool {
        Self {
            toon: other.toon,
            outline: other.outline,
            ..*self
        } != *other
    }

    /// Whether `other`'s meshes are drawn as other geometry than its, so
    /// surfaces may appear or depart where nothing moved: other faces, its
    /// visibility group, alpha mode or cutoff, a masked base alpha, whether
    /// it is blended or a blended receiver of screen-space reflections
    /// (which writes the G-buffer's motion), or its shader, whose vertex
    /// function places vertices and whose surface function may cut texels
    /// out. A masked shader can derive coverage from every evaluated
    /// material field. Toon shading runs later and cannot affect it. Shadow
    /// casters' caches and the camera's view-wide temporal signal
    /// (`Scene::set_material`) both take it.
    pub(crate) fn draws_other_geometry(&self, other: &Self) -> bool {
        let drawn = |values: &Self| {
            let (mode, alpha) = match values.alpha {
                AlphaMode::Mask { .. } => (values.alpha, values.base[3]),
                // Whether it keeps its specular light is shading alone.
                AlphaMode::Blend {
                    receives_screen_space_reflections,
                    ..
                } => (
                    AlphaMode::Blend {
                        receives_screen_space_reflections,
                        keeps_specular: false,
                    },
                    1.,
                ),
                AlphaMode::Opaque => (values.alpha, 1.),
            };
            (
                values.two_sided(),
                values.visibility_group,
                mode,
                values.blended(),
                alpha,
                values.shader,
            )
        };
        self.transport_changed(other)
            && (drawn(self) != drawn(other)
                || (other.shader.is_some() && matches!(other.alpha, AlphaMode::Mask { .. })))
    }
}

/// Ink along expanded back faces. Requires prepared outline geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialOutline {
    /// Nonnegative scene-linear RGB.
    pub color: [f32; 3],
    /// Positive nominal width in metres.
    pub width: f32,
    /// Minimum width in physical output pixels.
    pub min_pixels: f32,
    /// Positive maximum width in physical output pixels.
    pub max_pixels: f32,
}
impl Default for MaterialOutline {
    fn default() -> Self {
        Self {
            color: [0.; 3],
            width: 0.003,
            min_pixels: 0.5,
            max_pixels: 4.,
        }
    }
}
