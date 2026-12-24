//! Group 0 of one view: the lit, unlit and shadow layouts, the frame's
//! `FrameUniform` buffer, neutral stand-ins, and the groups built from
//! them, which the view owns and stages borrow. The layouts are made once
//! (`Layouts`, which the renderer holds) and shared by every view's groups and
//! the geometry pipelines. The scene layout (group 1) matches the scene's
//! own groups; group 2's is the geometry pipelines' (`view::pipelines`), of
//! the device's binding tier.
use super::FrameViews;
use crate::FrameEnvironment;
use crate::scene::environments::Environments;
use crate::scene::probes::UploadedProbes;
use crate::shading;
use crate::shading::bind::{LitLayout, group0};
use crate::view::cached_group::CachedGroup;
use crate::{Scene, shading::uniforms::FrameUniform};
use bytemuck::Zeroable;
use std::sync::{Arc, Mutex};

/// A view owns its face bindings. The refresh atlas can invalidate them
/// even while this view is omitted from the render list.
pub(crate) type RefreshGroups = Mutex<[[CachedGroup; 2]; 6]>;

/// The shadow maps, local-light shadow records and comparison sampler lit
/// group 0 binds, which the shadow stage draws.
pub(crate) struct ShadowMaps {
    /// The directional shadow cascades, one per layer.
    pub directional: wgpu::TextureView,
    /// The frame's local-light shadow atlas.
    pub local_atlas: wgpu::TextureView,
    /// Its static layers, which probe captures and ray hits sample.
    pub local_layers: wgpu::TextureView,
    /// Where each light's shadow is in it.
    pub local_records: wgpu::Buffer,
    pub sampler: wgpu::Sampler,
}

/// The fog volume every group 0 binds, which the fog stage writes, and the
/// sampler that filters it.
#[derive(Clone, Copy)]
pub(crate) struct FogVolume<'a> {
    pub view: &'a wgpu::TextureView,
    pub sampler: &'a wgpu::Sampler,
}

/// The local-light shadows a lit group 0 binds: an atlas and the records
/// that place each light's shadow in it.
#[derive(Clone, Copy)]
pub(crate) struct LocalShadows<'a> {
    pub atlas: &'a wgpu::TextureView,
    pub records: &'a wgpu::Buffer,
}

/// What group 0 binds for the frame's environment: the backdrop (unlit
/// group 0's `backdrop_map`) and the PMREM atlas (`environment_map`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct EnvironmentViews {
    pub backdrop: wgpu::TextureView,
    pub pmrem: wgpu::TextureView,
}

impl EnvironmentViews {
    /// The one resolver of what group 0 binds for `environment`: a live
    /// map's panorama and atlas; for a procedural sky, the view's sky stage's
    /// `sky` views, its sky-view table as the backdrop and its environment
    /// atlas, in the format a map's is; the black stand-in for none or an
    /// ended map (or a sky whose stage holds no tables).
    pub fn resolve(
        environments: &Environments,
        environment: &FrameEnvironment,
        sky: Option<[&wgpu::TextureView; 2]>,
    ) -> Self {
        let neutral = environments.frame(None);
        let (backdrop, pmrem) = match environment {
            FrameEnvironment::None => (&neutral.backdrop, &neutral.pmrem),
            FrameEnvironment::Map(id) => {
                let map = environments.frame(Some(*id));
                (&map.backdrop, &map.pmrem)
            }
            FrameEnvironment::Sky(_) => match sky {
                Some([sky_view, atlas]) => (sky_view, atlas),
                None => (&neutral.backdrop, &neutral.pmrem),
            },
        };
        Self {
            backdrop: backdrop.clone(),
            pmrem: pmrem.clone(),
        }
    }
}

/// The groups that bind one scene's resources, the frame's environment and
/// the views' clusters.
struct SceneGroups {
    /// `Scene::resources` they were built from.
    resources: u64,
    /// The environment's textures they bind.
    environment: EnvironmentViews,
    /// The camera's clusters and the ray hits' lists they bind.
    clusters: [wgpu::Buffer; 2],
    /// The local-light shadow records they bind.
    local_records: wgpu::Buffer,
    /// The shadow maps they bind: the directional cascades, the local-light
    /// atlas and its static layers.
    shadow_maps: [wgpu::TextureView; 3],
    /// The fog volume they bind.
    fog: wgpu::TextureView,
    /// The active directional atlas or its stand-in.
    dynamic_gi: wgpu::TextureView,
    /// The camera's lit group, with the installed probes, which its
    /// blended surfaces sample: source completion adds opaque surfaces'
    /// probe specular from the G-buffer, but blended surfaces write none.
    camera_lit: wgpu::BindGroup,
    /// The lit group of world-space ray hits: their light and decal lists,
    /// the static shadow layers and the installed probes, since they run no
    /// source completion and add probe specular themselves, as captures do.
    ray_hit_lit: wgpu::BindGroup,
    /// The camera's sky and transient group.
    camera_unlit: wgpu::BindGroup,
}

/// The bind group layouts the geometry pipelines are made with and every
/// view's groups are made from, made once for the device.
pub(crate) struct Layouts {
    /// Lit group 0's layout, of the device's binding tier.
    pub lit: LitLayout,
    pub unlit: wgpu::BindGroupLayout,
    pub shadow: wgpu::BindGroupLayout,
    /// Group 1's layout (`shading::bind::scene`).
    pub scene: wgpu::BindGroupLayout,
    /// The blended pipelines' group 3 (`shading::bind::blended`).
    pub blended: wgpu::BindGroupLayout,
    /// The lighting pass's group 3 while ray-traced shadows run
    /// (`shading::bind::shadow_mask`).
    pub shadow_mask: wgpu::BindGroupLayout,
    /// The lighting pass's group 3 while contact shadows run
    /// (`shading::bind::contact_shadow`).
    pub contact_shadow: wgpu::BindGroupLayout,
    /// The GPU-built cascades' casters' group 3
    /// (`shading::bind::caster_positions`).
    pub caster_positions: wgpu::BindGroupLayout,
}

impl Layouts {
    /// The layouts of `device`'s binding tier.
    pub fn new(device: &wgpu::Device) -> Self {
        let lit = shading::bind::lit(device, shading::bind::BindingTier::of(&device.limits()));
        Self {
            unlit: shading::bind::unlit(device),
            shadow: shading::bind::shadow(device),
            scene: shading::bind::scene(device),
            blended: shading::bind::blended(device, lit.tier),
            shadow_mask: shading::bind::shadow_mask(device),
            contact_shadow: shading::bind::contact_shadow(device),
            caster_positions: shading::bind::caster_positions(device),
            lit,
        }
    }
}

pub(crate) struct FrameBindings {
    /// Lit group 0's layout, of the device's binding tier.
    pub lit: LitLayout,
    pub unlit: wgpu::BindGroupLayout,
    pub shadow: wgpu::BindGroupLayout,
    /// Group 1's layout (`shading::bind::scene`).
    pub scene: wgpu::BindGroupLayout,
    /// The blended pipelines' group 3 (`shading::bind::blended`), which the
    /// transparent stage binds.
    pub blended: wgpu::BindGroupLayout,
    /// The lighting pass's group 3 while ray-traced shadows run
    /// (`shading::bind::shadow_mask`), which the opaque stage binds.
    pub shadow_mask: wgpu::BindGroupLayout,
    /// The lighting pass's group 3 while contact shadows run, which the
    /// opaque stage binds.
    pub contact_shadow: wgpu::BindGroupLayout,
    /// The frame's `FrameUniform`, shared by every view of the frame.
    pub frame: wgpu::Buffer,
    /// No specular probes: lit groups bind this while the scene has none
    /// installed.
    pub empty_probes: UploadedProbes,
    pub shadow_maps: ShadowMaps,
    /// The fog volume every group 0 binds and its sampler, which the fog
    /// stage writes.
    fog: (wgpu::TextureView, wgpu::Sampler),
    /// The voxel atlas or the stage's neutral stand-in.
    dynamic_gi: wgpu::TextureView,
    camera_view: wgpu::Buffer,
    cascades: [wgpu::BindGroup; super::cascades::MAX_SHADOW_CASCADES],
    groups: Option<SceneGroups>,
    alternate: Option<SceneGroups>,
    /// Each live probe refresh face's lit and unlit groups
    /// (`refresh_groups`).
    pub(crate) refresh: Arc<RefreshGroups>,
    refresh_scene: Option<u64>,
    refresh_resources: u64,
    refresh_gi: Option<u64>,
    pub gi_generation: Option<u64>,
}

impl FrameBindings {
    /// Group 0 for `views` over `layouts`, binding `shadow_maps`, `fog`
    /// and the `dynamic_gi` atlas until a frame refreshes it, with the
    /// layouts of groups 1 and 3.
    pub fn new(
        device: &wgpu::Device,
        layouts: &Layouts,
        views: &FrameViews,
        shadow_maps: ShadowMaps,
        fog: FogVolume<'_>,
        dynamic_gi: &wgpu::TextureView,
    ) -> Self {
        let shadow = layouts.shadow.clone();
        let frame = crate::scene::buffer(
            device,
            "camera frame",
            bytemuck::bytes_of(&FrameUniform::zeroed()),
            wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        let shadow_group = |label, view: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &shadow,
                entries: &shading::bind::uniforms(view, &frame),
            })
        };
        let cascades = std::array::from_fn(|index| {
            shadow_group("directional shadow cascade", &views.cascades[index].buffer)
        });
        Self {
            lit: layouts.lit.clone(),
            unlit: layouts.unlit.clone(),
            shadow,
            scene: layouts.scene.clone(),
            blended: layouts.blended.clone(),
            shadow_mask: layouts.shadow_mask.clone(),
            contact_shadow: layouts.contact_shadow.clone(),
            frame,
            empty_probes: UploadedProbes::empty(device),
            shadow_maps,
            fog: (fog.view.clone(), fog.sampler.clone()),
            dynamic_gi: dynamic_gi.clone(),
            camera_view: views.camera.buffer.clone(),
            cascades,
            groups: None,
            alternate: None,
            refresh_scene: None,
            refresh_resources: 0,
            refresh_gi: None,
            gi_generation: None,
            refresh: Arc::new(Mutex::new(std::array::from_fn(|_| {
                [
                    CachedGroup::new(layouts.lit.layout.clone()),
                    CachedGroup::new(layouts.unlit.clone()),
                ]
            }))),
        }
    }

    /// Binds `shadows` from now on and lets go of the camera's groups,
    /// which bound the maps they replace, so the maps a view released
    /// (`Shadows::release`) live no longer while it renders nothing; the
    /// next `refresh` makes the groups again.
    pub fn release_shadow_maps(&mut self, shadows: ShadowMaps) {
        self.shadow_maps = shadows;
        self.groups = None;
        self.alternate = None;
        self.forget_refresh_groups();
    }

    /// The same GI atlas used by inline lighting and source completion.
    pub fn dynamic_gi_atlas(&self) -> &wgpu::TextureView {
        &self.dynamic_gi
    }

    /// Rebuilds the camera's groups when `scene` is another scene, has
    /// replaced a resource they bind, `environment` (the frame's, resolved
    /// by `EnvironmentViews::resolve`) binds other textures, `views`
    /// replaced a cluster buffer, `shadows` replaced a map or its
    /// local-light shadow records, `fog` its volume, or the dynamic GI stage
    /// its probes (`dynamic_gi`).
    #[allow(clippy::too_many_arguments)]
    pub fn refresh(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        environment: EnvironmentViews,
        views: &FrameViews,
        shadows: ShadowMaps,
        fog: FogVolume<'_>,
        (dynamic_gi, generation): (&wgpu::TextureView, Option<u64>),
    ) {
        if self.gi_generation != generation {
            self.groups = None;
            self.alternate = None;
            self.gi_generation = generation;
        }
        if self.refresh_scene.is_some_and(|id| {
            id != scene.id
                || self.refresh_resources != scene.resources
                || self.refresh_gi != generation
                || !scene.has_live_probes()
                || self.shadow_maps.directional != shadows.directional
                || self.fog.0 != *fog.view
        }) {
            self.forget_refresh_groups();
        }
        self.shadow_maps = shadows;
        self.fog = (fog.view.clone(), fog.sampler.clone());
        self.dynamic_gi = dynamic_gi.clone();
        let clusters = [
            views.clusters.buffer().clone(),
            views.ray_lists.buffer().clone(),
        ];
        let local_records = self.shadow_maps.local_records.clone();
        let maps = &self.shadow_maps;
        let shadow_maps = [
            maps.directional.clone(),
            maps.local_atlas.clone(),
            maps.local_layers.clone(),
        ];
        let same_except_gi = |groups: &SceneGroups| {
            groups.resources == scene.resources
                && groups.environment == environment
                && groups.clusters == clusters
                && groups.local_records == local_records
                && groups.shadow_maps == shadow_maps
                && groups.fog == self.fog.0
        };
        if self.alternate.as_ref().is_some_and(|g| !same_except_gi(g)) {
            self.alternate = None;
        }
        if self
            .alternate
            .as_ref()
            .is_some_and(|g| g.dynamic_gi == self.dynamic_gi)
        {
            std::mem::swap(&mut self.groups, &mut self.alternate);
        }
        if self
            .groups
            .as_ref()
            .is_some_and(|groups| same_except_gi(groups) && groups.dynamic_gi == self.dynamic_gi)
        {
            return;
        }
        let probes = scene.specular_probes().unwrap_or(&self.empty_probes);
        let camera_lit = self.lit_group(
            device,
            scene,
            &environment,
            [&self.camera_view, &self.frame],
            probes,
            &clusters[0],
            self.local_shadows(),
            &self.dynamic_gi,
        );
        let ray_hit_lit = self.lit_group(
            device,
            scene,
            &environment,
            [&self.camera_view, &self.frame],
            probes,
            &clusters[1],
            self.static_local_shadows(&self.shadow_maps.local_records),
            &self.dynamic_gi,
        );
        let camera_unlit =
            self.unlit_group(device, scene, &environment, &self.camera_view, &self.frame);
        self.alternate = self
            .groups
            .take()
            .filter(|old| same_except_gi(old) && old.dynamic_gi != self.dynamic_gi);
        self.groups = Some(SceneGroups {
            resources: scene.resources,
            environment,
            clusters,
            local_records,
            shadow_maps,
            fog: self.fog.0.clone(),
            dynamic_gi: self.dynamic_gi.clone(),
            camera_lit,
            ray_hit_lit,
            camera_unlit,
        });
    }

    fn groups(&self) -> &SceneGroups {
        self.groups
            .as_ref()
            .expect("FrameBindings::refresh before drawing")
    }

    pub fn water_group<'a>(
        &self,
        device: &wgpu::Device,
        scene: &Scene,
        group: &'a mut CachedGroup,
        lit: bool,
        basin: &wgpu::Buffer,
        span: &wgpu::TextureView,
    ) -> &'a wgpu::BindGroup {
        let extra = [
            (group0::BASIN, basin.as_entire_binding()),
            (group0::WATER_SPAN, wgpu::BindingResource::TextureView(span)),
        ];
        let buffers = [&self.camera_view, &self.frame];
        if lit {
            let probes = scene.specular_probes().unwrap_or(&self.empty_probes);
            let entries = lit_entries(
                (&self.shadow_maps, &self.fog),
                (scene, self.environment(), buffers, probes),
                (
                    &self.groups().clusters[0],
                    self.local_shadows(),
                    &self.dynamic_gi,
                ),
            );
            group.get_for_alternating(
                device,
                "wet surfaces",
                entries.into_iter().chain(extra),
                group0::DYNAMIC_GI_ATLAS,
                self.gi_generation,
            )
        } else {
            let entries = unlit_entries(&self.fog, scene, self.environment(), buffers);
            group.get_from(
                device,
                "wet effects",
                entries.into_iter().chain(extra),
                None,
            )
        }
    }
    pub fn camera_lit(&self) -> &wgpu::BindGroup {
        &self.groups().camera_lit
    }

    pub fn ray_hit_lit(&self) -> &wgpu::BindGroup {
        &self.groups().ray_hit_lit
    }

    pub fn camera_unlit(&self) -> &wgpu::BindGroup {
        &self.groups().camera_unlit
    }

    /// The frame environment's textures the groups bind.
    pub fn environment(&self) -> &EnvironmentViews {
        &self.groups().environment
    }

    /// The fog volume every group 0 binds.
    pub fn fog(&self) -> FogVolume<'_> {
        FogVolume {
            view: &self.fog.0,
            sampler: &self.fog.1,
        }
    }

    /// Directional shadow cascade `index`'s shadow group.
    pub fn cascade(&self, index: usize) -> &wgpu::BindGroup {
        &self.cascades[index]
    }

    /// The frame's local-light shadows.
    pub fn local_shadows(&self) -> LocalShadows<'_> {
        LocalShadows {
            atlas: &self.shadow_maps.local_atlas,
            records: &self.shadow_maps.local_records,
        }
    }

    /// The local-light shadows' static layers, placed by `records`: what
    /// probe captures and ray hits sample.
    pub fn static_local_shadows<'a>(&'a self, records: &'a wgpu::Buffer) -> LocalShadows<'a> {
        LocalShadows {
            atlas: &self.shadow_maps.local_layers,
            records,
        }
    }

    /// A lit group 0: `view` and `frame`,
    /// the scene's lighting, decals and `environment`'s
    /// atlas, `probes`, the view's `clusters`, the `local` shadows its lights take,
    /// the fog volume and the `dynamic_gi` volume's probes.
    #[allow(clippy::too_many_arguments)]
    pub fn lit_group(
        &self,
        device: &wgpu::Device,
        scene: &Scene,
        environment: &EnvironmentViews,
        buffers: [&wgpu::Buffer; 2],
        probes: &UploadedProbes,
        clusters: &wgpu::Buffer,
        local: LocalShadows<'_>,
        dynamic_gi: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let entries = lit_entries(
            (&self.shadow_maps, &self.fog),
            (scene, environment, buffers, probes),
            (clusters, local, dynamic_gi),
        );
        let entries = entries.map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(LIT_LABEL),
            layout: &self.lit.layout,
            entries: &entries,
        })
    }

    /// An unlit group 0: `view` and `frame` with the backdrop and PMREM
    /// atlas of `environment` and the fog volume.
    pub fn unlit_group(
        &self,
        device: &wgpu::Device,
        scene: &Scene,
        environment: &EnvironmentViews,
        view: &wgpu::Buffer,
        frame: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let entries = unlit_entries(&self.fog, scene, environment, [view, frame]);
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(UNLIT_LABEL),
            layout: &self.unlit,
            entries: &entries.map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource }),
        })
    }

    /// Live probe refresh face `face`'s lit and unlit groups, as
    /// `lit_group` and `unlit_group` make them over the face's `buffers`
    /// (its view, then the frame), with the scene's installed probes and
    /// the refresh's own local-light shadows: kept while they bind the
    /// same resources, so a warmed refresh makes none (AR-14).
    #[allow(clippy::too_many_arguments)]
    pub fn refresh_groups(
        &mut self,
        device: &wgpu::Device,
        face: usize,
        scene: &Scene,
        environment: &EnvironmentViews,
        buffers: [&wgpu::Buffer; 2],
        clusters: &wgpu::Buffer,
        local: LocalShadows<'_>,
        (dynamic_gi, generation): (&wgpu::TextureView, Option<u64>),
    ) -> [wgpu::BindGroup; 2] {
        if self.refresh_gi != generation {
            self.forget_refresh_groups();
            self.refresh_gi = generation;
        }
        let probes = scene.specular_probes().unwrap_or(&self.empty_probes);
        let lit = lit_entries(
            (&self.shadow_maps, &self.fog),
            (scene, environment, buffers, probes),
            (clusters, local, dynamic_gi),
        );
        let unlit = unlit_entries(&self.fog, scene, environment, buffers);
        self.refresh_scene = Some(scene.id);
        self.refresh_resources = scene.resources;
        let [lit_group, unlit_group] = &mut self.refresh.lock().unwrap()[face];
        [
            lit_group
                .get_for_alternating(
                    device,
                    LIT_LABEL,
                    lit.into_iter(),
                    group0::DYNAMIC_GI_ATLAS,
                    generation,
                )
                .clone(),
            unlit_group.get(device, UNLIT_LABEL, &unlit).clone(),
        ]
    }

    /// Lets go of the live probe refresh faces' groups and what they bind,
    /// so that the targets and maps a resize or release replaced live no
    /// longer (#1007); the next refresh makes them again.
    pub fn forget_refresh_groups(&mut self) {
        self.refresh_scene = None;
        self.refresh_resources = 0;
        self.refresh_gi = None;
        for groups in &mut *self.refresh.lock().unwrap() {
            for group in groups {
                group.forget();
            }
        }
    }

    /// A shadow group 0: `view` and `frame`.
    pub fn shadow_group(
        &self,
        device: &wgpu::Device,
        view: &wgpu::Buffer,
        frame: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow view"),
            layout: &self.shadow,
            entries: &shading::bind::uniforms(view, frame),
        })
    }

    /// `shadow_group` over a view uniform at `view` within a buffer of
    /// several.
    pub fn shadow_group_at(
        &self,
        device: &wgpu::Device,
        view: wgpu::BufferBinding<'_>,
        frame: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let [mut view_entry, frame_entry] = shading::bind::uniforms(view.buffer, frame);
        view_entry.resource = wgpu::BindingResource::Buffer(view);
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow view"),
            layout: &self.shadow,
            entries: &[view_entry, frame_entry],
        })
    }
}

/// Lit group 0's label.
const LIT_LABEL: &str = "scene lighting and local environment";
/// Unlit group 0's label.
const UNLIT_LABEL: &str = "sky and transient frame";

/// Lit resources in the same order for both tiers, including the
/// voxel atlas or the stand-in when no cascades are active.
fn lit_entries<'a>(
    (shadow_maps, fog): (&'a ShadowMaps, &'a (wgpu::TextureView, wgpu::Sampler)),
    (scene, environment, [view, frame], probes): (
        &'a Scene,
        &'a EnvironmentViews,
        [&'a wgpu::Buffer; 2],
        &'a UploadedProbes,
    ),
    (clusters, local, dynamic_gi): (&'a wgpu::Buffer, LocalShadows<'a>, &'a wgpu::TextureView),
) -> [(u32, wgpu::BindingResource<'a>); 21] {
    let environments = &scene.environments;
    let texture = |binding, view| (binding, wgpu::BindingResource::TextureView(view));
    let sampler = |binding, sampler| (binding, wgpu::BindingResource::Sampler(sampler));
    let buffer = |binding, buffer: &'a wgpu::Buffer| (binding, buffer.as_entire_binding());
    [
        buffer(group0::VIEW, view),
        buffer(group0::FRAME, frame),
        sampler(group0::LINEAR_SAMPLER, &scene.gi_sampler),
        texture(group0::DIRECTIONAL_SHADOW_MAP, &shadow_maps.directional),
        texture(group0::LOCAL_SHADOW_ATLAS, local.atlas),
        buffer(group0::LOCAL_SHADOWS, local.records),
        sampler(group0::SHADOW_SAMPLER, &shadow_maps.sampler),
        texture(group0::ENVIRONMENT_MAP, &environment.pmrem),
        sampler(group0::ENVIRONMENT_SAMPLER, &environments.sampler),
        texture(group0::LOOKUP_TABLES, &scene.lookup_tables),
        buffer(group0::LIGHTS, scene.lights.buffer()),
        buffer(group0::CLUSTERS, clusters),
        buffer(group0::DECALS, scene.decals.buffer()),
        texture(group0::DECAL_ATLAS, &scene.decals.atlas.view),
        sampler(group0::DECAL_SAMPLER, &scene.decals.sampler),
        texture(group0::BAKED, &probes.view),
        buffer(group0::COLLECTION, &probes.metadata),
        texture(group0::FOG_VOLUME, &fog.0),
        sampler(group0::FOG_SAMPLER, &fog.1),
        texture(group0::LIGHT_GRID, scene.light_grid.view()),
        texture(group0::DYNAMIC_GI_ATLAS, dynamic_gi),
    ]
}

/// An unlit group 0's entries: the `buffers` (the view, then the frame)
/// with `environment`'s backdrop and PMREM atlas, `scene`'s environment
/// sampler and the `fog` volume.
fn unlit_entries<'a>(
    fog: &'a (wgpu::TextureView, wgpu::Sampler),
    scene: &'a Scene,
    environment: &'a EnvironmentViews,
    [view, frame]: [&'a wgpu::Buffer; 2],
) -> [(u32, wgpu::BindingResource<'a>); 7] {
    let texture = wgpu::BindingResource::TextureView;
    let sampler = wgpu::BindingResource::Sampler;
    [
        (group0::VIEW, view.as_entire_binding()),
        (group0::FRAME, frame.as_entire_binding()),
        (group0::BACKDROP_MAP, texture(&environment.backdrop)),
        (group0::ENVIRONMENT_MAP, texture(&environment.pmrem)),
        (
            group0::ENVIRONMENT_SAMPLER,
            sampler(&scene.environments.sampler),
        ),
        (group0::FOG_VOLUME, texture(&fog.0)),
        (group0::FOG_SAMPLER, sampler(&fog.1)),
    ]
}
