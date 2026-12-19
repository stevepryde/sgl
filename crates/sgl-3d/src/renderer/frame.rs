//! One frame: the frame's scene work once (`shared::Shared::run_scene`),
//! then each of its views in two parts: its head (`prepare_view`,
//! the sky's tables and, in the primary view's order, the scene's GPU work)
//! and its remaining stages. The primary view's head runs first; the views
//! then render in the frame's order (`order::of`), a view that draws a
//! render texture before the views that show it, and each view's reflected
//! views, of the planar reflectors it shows (`reflected`), between its head
//! and its remaining stages.
use super::prepare_view::{Role, begin, begin_view};
use super::reflected::{self, Shown};
use super::shared::Shared;
use super::view::{ViewFrame, ViewOutput};
use super::view_stages::{Drawn, finish_view};
use crate::Scene;
use crate::content::identity::PlanarReflectorId;
use crate::scene::named_surfaces::Gathered;
use crate::settings::Settings;
use crate::stages::accumulate::Accumulation;
use crate::stages::post::smaa::Tables as SmaaTables;
use crate::stages::post::smaa_may_run;
use crate::stages::prepare::Prepare;
use crate::stages::reflections::planar::Picture;
use crate::view::capture::Phase;
use crate::view::effective::Effective;
use crate::view::history::HistoryFrame;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// A secondary view's `settings` with what a scene has one of taken from
/// the frame's `primary` view's: hardware ray tracing, dynamic GI and
/// anisotropic filtering. The diagnostics layers follow in `secondary`.
fn scene_wide(settings: &Settings, primary: &Settings) -> Settings {
    Settings {
        hardware_ray_tracing: primary.hardware_ray_tracing,
        dynamic_gi: primary.dynamic_gi.resolve(primary.preset),
        anisotropic_filtering: primary.anisotropic_filtering.resolve(primary.preset),
        ..*settings
    }
}

/// A secondary view's `effective` configuration with the primary view's
/// pipeline layers and material filtering, which the scene and the shared
/// pipelines have one of.
fn secondary(effective: Effective, primary: &Effective) -> Effective {
    Effective {
        layers: primary.layers,
        anisotropy: primary.anisotropy,
        ..effective
    }
}

/// The lists a frame gathers, kept on `Shared` from frame to frame so that
/// a frame allocates none of them once each has grown (AR-14). Per-view
/// lists hold as many lists as the most views a frame has had, of which a
/// frame uses its own; a frame empties them all when it ends, so that
/// nothing it bound (a render texture, a reflected view's picture) lives
/// on in them (#1007).
#[derive(Default)]
pub(super) struct FrameScratch {
    /// Each view's settings.
    settings: Vec<Settings>,
    /// The scene's surfaces that name a planar reflector.
    mirrors: Gathered<crate::scene::planar_reflectors::MirrorSurface>,
    /// Per view, the reflectors it shows.
    shows: Vec<Vec<Shown>>,
    /// The reflectors one view's `reflected::shown` tested.
    tested: Vec<PlanarReflectorId>,
    /// The frame's order of views.
    order: super::order::Scratch,
    /// Per view, its begun frame, while it renders.
    begun: Vec<Option<(HistoryFrame, Effective)>>,
    /// Per view, the reflectors it shows with their reflected views' begun
    /// frames.
    reflections: Vec<Vec<(Shown, (HistoryFrame, Effective))>>,
    /// Per view, the render texture it draws into.
    pictures: Vec<Option<wgpu::TextureView>>,
    /// One view's reflected views' pictures.
    shown_pictures: Vec<Picture>,
}

impl FrameScratch {
    /// Empties every list, keeping its room.
    fn clear(&mut self) {
        self.settings.clear();
        self.mirrors.clear();
        self.shows.iter_mut().for_each(Vec::clear);
        self.tested.clear();
        self.begun.clear();
        self.reflections.iter_mut().for_each(Vec::clear);
        self.pictures.clear();
        self.shown_pictures.clear();
    }
}

/// Encodes one frame of `scene` seen by `views`, the first the primary:
/// the scene's frame begins, the frame's order of views is settled, each
/// view it renders begins its frame (settling its last render and beginning
/// its history), the frame's scene work runs once, steered by the primary
/// view, whose head then runs, and each view renders in the frame's order,
/// holding `finished`, the flag `Renderer::finish_frame` sets for this
/// attempt. Returns the scene's frame attempt.
pub(super) fn render(
    shared: &mut Shared,
    (device, queue, encoder): (&wgpu::Device, &wgpu::Queue, &mut wgpu::CommandEncoder),
    scene: &mut Scene,
    views: &mut [ViewFrame<'_>],
    finished: &Arc<AtomicBool>,
    capture: Option<(Phase, &mut Accumulation)>,
) -> u64 {
    #[cfg(feature = "diagnostics")]
    shared.ray_frames.begin();
    let caustics = scene.caustics.is_some()
        && views
            .iter()
            .any(|v| v.settings.water_caustics != crate::settings::CausticsQuality::Off);
    let sampled = |output: &wgpu::TextureView| {
        scene.samples_output(
            output.texture(),
            caustics,
            views
                .iter()
                .filter_map(|v| v.input.hdr_effect.as_ref().map(crate::HdrEffect::effect)),
        )
    };
    for frame in views.iter() {
        if let ViewOutput::Texture(output) = frame.output {
            assert!(
                !sampled(output),
                "ViewOutput::Texture aliases a live shader input. Use a separate output texture."
            );
        }
        // Diagnostic views can escape as cloned textures. A mask left
        // unbound last frame can become an attachment again this frame.
        #[cfg(any(test, feature = "diagnostics"))]
        {
            let targets = &frame.view.targets;
            assert!(
                !sampled(&targets.composite)
                    && !targets
                        .held_temporal_masks()
                        .is_some_and(|m| sampled(&m[1])),
                "Diagnostic attachment aliases a live shader input. Copy the texture first."
            );
        }
    }
    let planning = shared.compiler.planning();
    shared.ocean.encode(
        &shared.compiler,
        (device, queue, encoder),
        scene,
        views[0].settings.ocean,
        (&views[0].input.camera, views[0].view.render_size()),
        views[0].timing,
    );
    shared.water.encode(
        &shared.compiler,
        (device, queue, encoder),
        scene,
        views[0].timing,
    );
    let attempt = scene.begin_frame(device, queue);
    let mut scratch = std::mem::take(&mut shared.frame);
    frame(
        shared,
        (device, queue, encoder),
        scene,
        views,
        (attempt, finished),
        planning,
        &mut scratch,
        capture,
    );
    #[cfg(feature = "diagnostics")]
    shared.ray_frames.copy(device, encoder);
    scratch.clear();
    shared.frame = scratch;
    attempt
}

/// `render`'s frame, attempt `attempt` of `scene`, into the lists of
/// `scratch`.
#[allow(clippy::too_many_arguments)]
fn frame(
    shared: &mut Shared,
    (device, queue, encoder): (&wgpu::Device, &wgpu::Queue, &mut wgpu::CommandEncoder),
    scene: &mut Scene,
    views: &mut [ViewFrame<'_>],
    (attempt, finished): (u64, &Arc<AtomicBool>),
    planning: bool,
    scratch: &mut FrameScratch,
    mut capture: Option<(Phase, &mut Accumulation)>,
) {
    let FrameScratch {
        settings,
        mirrors,
        shows,
        tested,
        order,
        begun,
        reflections,
        pictures,
        shown_pictures,
    } = scratch;
    let count = views.len();
    let sample = capture.as_ref().map(|(phase, _)| *phase);
    let primary_settings = *views[0].settings;
    // Each view's settings, with what a scene has one of the primary's.
    settings.extend(views.iter().enumerate().map(|(index, frame)| match index {
        0 => primary_settings,
        _ => scene_wide(frame.settings, &primary_settings),
    }));
    // The scene's surfaces that name a planar reflector: none, and nothing
    // more of this, where no material names one or no view's level asks
    // for a picture. Then, per view, the reflectors it shows.
    let pictured = settings
        .iter()
        .any(|settings| settings.planar_reflections != crate::settings::PlanarReflections::Off);
    if pictured {
        scene.mirrors(mirrors);
    }
    if shows.len() < count {
        shows.resize_with(count, Vec::new);
    }
    if reflections.len() < count {
        reflections.resize_with(count, Vec::new);
    }
    let (shows, reflections) = (&mut shows[..count], &mut reflections[..count]);
    for ((frame, settings), shown) in views.iter().zip(settings.iter()).zip(shows.iter_mut()) {
        let view = &*frame.view;
        reflected::shown(
            scene,
            &mirrors.surfaces,
            (frame.input, settings, view.sizes.render),
            |reflector| {
                view.reflected
                    .iter()
                    .find(|held| held.reflector == reflector)
                    .map(|held| held.size)
            },
            (shown, tested),
        );
    }
    // The views the frame renders, in render order; none where no view
    // draws a render texture: all of them, as listed.
    let order = super::order::of(scene, views, shows, order);
    let renders = |index: usize| order.is_none_or(|order| order.contains(&index));
    let mut primary_effective = None;
    for (index, frame) in views.iter_mut().enumerate() {
        let shows = &mut shows[index];
        let settings = settings[index];
        // The view's reflected views: those of the reflectors it shows,
        // and those it showed within the idle period. A view the frame
        // leaves out shows nothing, which counts as a frame of it.
        let reflected_settings = reflected::settings(&settings);
        if !renders(index) {
            shows.clear();
        }
        if !shows.is_empty() || !frame.view.reflected.is_empty() {
            let full = reflected::full_size(frame.view.sizes.render, settings.planar_reflections);
            reflected::keep(
                (device, queue),
                shared,
                frame.view,
                shows,
                (scene, &reflected_settings, full),
            );
            let held = &frame.view.reflected;
            shows.retain(|shown| held.iter().any(|held| held.reflector == shown.reflector));
        }
        // Invalidate both cached depth parities when the last picture
        // leaves, including on a producer that skips every stage below.
        let view = &mut frame.view;
        if shows.is_empty() && !view.views.mirrors.is_empty() {
            view.views.mirrors.clear();
            view.reflections.forget_picture_bindings();
            view.transparent.forget_picture();
            if let Some(fx) = &mut view.post_fx {
                fx.forget_coverage();
            }
        }
        if !renders(index) {
            // No submission for this view. A finished gap already invalidates
            // camera history. Planning and abandoned skips must leave it intact.
            view.reflections.idle_planar(!view.reflected.is_empty());
            begun.push(None);
            continue;
        }
        // What the view shows, for the stages that mark its surfaces.
        let mirrors = &mut frame.view.views.mirrors;
        mirrors.clear();
        mirrors.extend(shows.iter().map(|shown| shown.reflector));
        let waterline = crate::stages::transparent::waterline::visible(
            scene,
            frame.input,
            frame.view.sizes.render,
        );
        let (history, effective) = begin(
            frame.view,
            (device, queue),
            shared,
            scene,
            (frame.input, &settings, waterline),
            shows,
            sample,
        );
        let effective = match &primary_effective {
            Some(primary) => secondary(effective, primary),
            None => effective,
        };
        if effective.hdr_effect
            && let Some(effect) = frame.input.hdr_effect
        {
            scene.prepare_effect_inputs(effect.effect(), attempt);
        }
        let primary = *primary_effective.get_or_insert(effective);
        begun.push(Some((history, effective)));
        let held = &mut frame.view.reflected;
        reflections[index].extend(shows.drain(..).filter_map(|shown| {
            let reflected = held
                .iter_mut()
                .find(|held| held.reflector == shown.reflector)?;
            reflected.view.views.reflected = Some(crate::view::Reflected {
                reflector: shown.reflector,
                plane: shown.plane,
                clip: shown.clip,
                crest: shown.crest,
            });
            let (history, effective) = begin(
                &mut reflected.view,
                (device, queue),
                shared,
                scene,
                (&shown.input, &reflected_settings, None),
                &[],
                sample,
            );
            #[allow(unused_mut)]
            let mut effective = secondary(effective, &primary);
            // The frame probe and diagnostic source-identity capture observe
            // the views a game lists, never a planar reflector's picture.
            #[cfg(feature = "diagnostics")]
            {
                effective.frame_probe = false;
            }
            effective.source_id = false;
            Some((shown, (history, effective)))
        }));
    }
    let primary_effective = primary_effective.expect("the primary view renders");
    // SMAA's tables, made the first frame a view may run SMAA and shared
    // by every view from then on: here, not in the post stage, as their
    // decode takes tens of kilobytes of debug stack (#893). A planning pass
    // makes them as a frame would. Reflected views run no antialiasing
    // (`reflected::settings`).
    for (frame, begun) in views.iter_mut().zip(begun.iter()) {
        if let Some((_, effective)) = begun
            && smaa_may_run(effective, frame.view.sizes)
        {
            let tables = shared
                .smaa_tables
                .get_or_insert_with(|| SmaaTables::new(device, queue));
            frame.view.post.hold_smaa_tables(tables);
        }
    }
    let effectives = begun
        .iter()
        .flatten()
        .chain(reflections.iter().flatten().map(|(_, begun)| begun))
        .map(|(_, effective)| effective);
    // Update ray instances when any view of the frame traces.
    let traced = effectives
        .clone()
        .any(|effective| Prepare::traces(scene, effective));
    if !scene.instances.displaced.is_empty() && (traced || scene.instances.displacement_live) {
        let listed = begun.iter().zip(views.iter()).filter_map(|(begun, frame)| {
            begun
                .as_ref()
                .map(|(_, effective)| (*effective, frame.input, frame.view.sizes.render))
        });
        let reflected = reflections
            .iter()
            .flatten()
            .map(|(shown, (_, effective))| (*effective, &shown.input, shown.crop.size));
        shared.prepare.reach.displacements(
            (device, queue),
            scene,
            views[0].input,
            traced,
            listed.chain(reflected),
        );
    }
    shared.run_scene(
        (device, queue),
        scene,
        &primary_effective,
        views[0].input,
        // A planning pass's commands are never submitted.
        (traced, views[0].timing.filter(|_| !planning)),
    );
    let time = views[0].input.elapsed_seconds;
    let timing = views[0].timing.filter(|_| !planning);
    scene.ray_emission.clock(time);
    let refresh = if !scene.ray_emission.is_empty() {
        // All ray consumers share the scene visibility mask installed by run_scene.
        use crate::settings::WorldSpaceReflections::{All, Moving, Off};
        let scope = effectives.fold(Off, |scope, e| match e.world_space {
            All => All,
            Moving if scope == Off => Moving,
            _ => scope,
        });
        let gi = primary_effective.dynamic_gi.is_some() && scene.dynamic_gi[0].is_some();
        scene.prepare_emission(device, queue, gi, scope)
    } else {
        false
    };
    shared.ray_producers.encode(
        &shared.compiler,
        (device, queue, encoder),
        scene,
        time,
        timing,
    );
    if refresh {
        shared
            .mip_chains
            .refresh_emission(&shared.compiler, device, encoder, scene, timing);
    }
    // The render textures the frame's views draw into, whose pictures
    // change with it.
    if order.is_some() {
        for (index, frame) in views.iter().enumerate() {
            pictures.push(match frame.output {
                ViewOutput::RenderTexture(id) if renders(index) => {
                    scene.render_textures.drawn(id);
                    scene
                        .render_textures
                        .get(id)
                        .ok()
                        .map(|held| held.view.clone())
                }
                _ => None,
            });
        }
    }
    let scene = &*scene;
    let head = |shared: &mut Shared,
                encoder: &mut wgpu::CommandEncoder,
                frame: &mut ViewFrame<'_>,
                begun: (HistoryFrame, Effective),
                role: Role| {
        begin_view(
            shared,
            frame.view,
            (device, queue, encoder),
            scene,
            // A planning pass's commands are never submitted.
            (frame.input, frame.timing.filter(|_| !planning)),
            begun,
            (role, attempt, finished),
        )
    };
    // The primary view's head first: the scene's GPU work runs in it, before
    // any view draws.
    let mut primary = Some(head(
        shared,
        encoder,
        &mut views[0],
        begun[0].take().expect("the primary view began"),
        Role::Primary,
    ));
    let mut listed = 0..count;
    let mut ordered = order.unwrap_or(&[]).iter().copied();
    while let Some(index) = match &order {
        Some(_) => ordered.next(),
        None => listed.next(),
    } {
        let frame = &mut views[index];
        let begun = if index == 0 {
            primary.take().expect("the primary view renders once")
        } else {
            let began = begun[index].take().expect("a rendered view began");
            head(shared, encoder, frame, began, Role::Secondary)
        };
        // Its reflected views, whole, before the stages that sample their
        // pictures: each an ordinary view at the mirrored eye that stops
        // after its transparent stage.
        // A planning pass's commands are never submitted.
        let timing = frame.timing.filter(|_| !planning);
        let mut held = std::mem::take(&mut frame.view.reflected);
        shown_pictures.clear();
        for (shown, began) in reflections[index].drain(..) {
            let Some(reflected) = held
                .iter_mut()
                .find(|held| held.reflector == shown.reflector)
            else {
                continue;
            };
            let view = &mut *reflected.view;
            let began = begin_view(
                shared,
                view,
                (device, queue, encoder),
                scene,
                (&shown.input, timing),
                began,
                (Role::Secondary, attempt, finished),
            );
            finish_view(
                shared,
                view,
                (device, queue, encoder),
                scene,
                Drawn {
                    input: &shown.input,
                    output: None,
                    pictures: &[],
                    keeps_pictures: false,
                    timing,
                },
                began,
                None,
            );
            shown_pictures.push(shown.picture(view));
        }
        frame.view.reflected = held;
        let keeps_pictures = !frame.view.reflected.is_empty();
        let output = match frame.output {
            ViewOutput::Texture(output) => output,
            ViewOutput::RenderTexture(_) => pictures[index]
                .as_ref()
                .expect("a rendered view's render texture lives"),
        };
        finish_view(
            shared,
            frame.view,
            (device, queue, encoder),
            scene,
            Drawn {
                input: frame.input,
                output: Some(output),
                pictures: shown_pictures,
                // The planar method's targets and pipeline live as long as
                // the reflected views it composites.
                keeps_pictures,
                // A planning pass's commands are never submitted.
                timing: frame.timing.filter(|_| !planning),
            },
            begun,
            capture.take().map(|(_, stage)| stage),
        );
    }
}
