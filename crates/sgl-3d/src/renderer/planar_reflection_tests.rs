//! Planar reflections at the frame boundary: what a view holds for a
//! reflector while it shows it and after (the architecture's Frame,
//! "Planar reflections"), how a reflected view's history follows its
//! consumer's frames (the register's F-12) and what the consumer's
//! temporal composition mask holds over a reflector's surface (M-16).
use super::{Renderer, View, ViewFrame, ViewOutput};
use crate::asset::Asset;
use crate::settings::{
    Antialiasing, Bloom, PlanarReflections, ReflectionMethod, ScreenSpaceReflections, Settings,
};
use crate::{
    Camera, FrameInput, InstanceState, Mobility, PlanarReflector, Scene, SurfaceMaterial,
    test_support,
};
use glam::{Mat4, Vec2, Vec3};

const SIZE: [u32; 2] = [64, 64];

/// TAA, whose resolve reads the temporal masks.
fn settings() -> Settings {
    Settings {
        antialiasing: Antialiasing::Taa,
        bloom: Bloom::Off,
        atmosphere: false,
        ..Settings::default()
    }
}

/// A camera at the origin looking down -Z, or back along +Z.
fn input(back: bool) -> FrameInput {
    let view = if back {
        Mat4::from_rotation_y(std::f32::consts::PI)
    } else {
        Mat4::IDENTITY
    };
    FrameInput::new(Camera {
        view,
        projection: crate::perspective(1., 1., 0.1),
        eye: Vec3::ZERO,
    })
}

/// A quad of the corners `(position, normal)`, anticlockwise from its
/// front, drawn with `material`.
fn quad(corners: [(Vec3, Vec3); 4], material: crate::asset::Material) -> Asset {
    let mut asset = test_support::cube();
    asset.meshes[0] = crate::asset::CpuMesh {
        vertices: corners
            .map(|(position, normal)| crate::asset::Vertex {
                uv1: [0.0; 2],
                tangent: [1., 0., 0., 1.],
                position: position.to_array(),
                normal: normal.to_array(),
                uv: [0.; 2],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    };
    asset.materials[0] = material;
    asset
}

/// A smooth white metal: a mirror's material.
fn metal() -> crate::asset::Material {
    crate::asset::Material {
        base: [1.; 4],
        metallic: 1.,
        roughness: 0.,
        ..test_support::cube().materials.remove(0)
    }
}

/// A metal square 0.8 m wide, 3 m before the origin, facing it: 15.6
/// texels about the centre of a 64-texel view from the origin.
fn mirror() -> Asset {
    let corner = |x: f32, y: f32| (Vec3::new(x * 0.4, y * 0.4, -3.), Vec3::Z);
    quad(
        [
            corner(-1., -1.),
            corner(1., -1.),
            corner(1., 1.),
            corner(-1., 1.),
        ],
        metal(),
    )
}

/// A main view at the origin before a mirror; `reflects` names the
/// mirror's plane in its material.
struct Stage {
    device: wgpu::Device,
    queue: wgpu::Queue,
    scene: Scene,
    renderer: Renderer,
    main: View,
    output: wgpu::TextureView,
    /// The main view's settings, but for its planar reflections' level.
    settings: Settings,
    /// The reflector, where the mirror's material names it.
    reflector: Option<crate::PlanarReflectorId>,
    /// The mirror's material.
    material: crate::MaterialId,
    /// The instance that made the device, where its report is read.
    instance: Option<wgpu::Instance>,
}

impl Stage {
    /// None without a device, or where TAA does not run.
    fn new(reflects: bool) -> Option<Stage> {
        let (device, queue) = test_support::device()?;
        Stage::on((device, queue, None), reflects, Antialiasing::Taa)
    }

    /// On a device whose report counts what it holds, without
    /// antialiasing, so a frame's targets are the reflections' alone.
    fn counted() -> Option<Stage> {
        let (instance, device, queue) = test_support::counted_device()?;
        Stage::on((device, queue, Some(instance)), true, Antialiasing::Off)
    }

    fn on(
        gpu: (wgpu::Device, wgpu::Queue, Option<wgpu::Instance>),
        reflects: bool,
        antialiasing: Antialiasing,
    ) -> Option<Stage> {
        let settings = Settings {
            antialiasing,
            ..settings()
        };
        Stage::of(gpu, vec![(mirror(), reflects)], SIZE, settings)
    }

    /// A main view of `size` at the origin with `settings`, before
    /// `parts`: each an asset, placed as it is, and whether its material
    /// names the reflector, a plane 3 m before the origin that faces it.
    /// The first part is the mirror.
    fn of(
        (device, queue, instance): (wgpu::Device, wgpu::Queue, Option<wgpu::Instance>),
        parts: Vec<(Asset, bool)>,
        size: [u32; 2],
        settings: Settings,
    ) -> Option<Stage> {
        let mut scene = Scene::new(&device, &queue);
        let mut named = None;
        let mut material = None;
        for (asset, reflects) in parts {
            let ids = scene.add_asset(&device, &queue, asset).unwrap();
            scene
                .add_instance(
                    &device,
                    &queue,
                    InstanceState::new(ids.model),
                    Mobility::Static,
                )
                .unwrap();
            material.get_or_insert(ids.materials[0]);
            if !reflects {
                continue;
            }
            let reflector = *named.get_or_insert_with(|| {
                scene
                    .add_planar_reflector(PlanarReflector::new(Vec3::new(0., 0., -3.), Vec3::Z))
                    .unwrap()
            });
            let values = scene.material(ids.materials[0]).unwrap();
            scene
                .set_material(
                    &queue,
                    ids.materials[0],
                    SurfaceMaterial {
                        planar_reflector: Some(reflector),
                        ..values
                    },
                )
                .unwrap();
        }
        let renderer = Renderer::new(&device);
        let format = crate::shading::gbuffer::COLOR;
        let main = View::new(&renderer, &device, &queue, format, size, 1., &settings).unwrap();
        if main.antialiasing_in_effect(&settings) != settings.antialiasing {
            eprintln!("skipping: {:?} does not run here", settings.antialiasing);
            return None;
        }
        Some(Stage {
            output: crate::view::targets::target(&device, "planar reflection frame", size, format),
            main,
            renderer,
            scene,
            device,
            queue,
            settings,
            reflector: named,
            material: material.expect("a stage has a part"),
            instance,
        })
    }

    /// What the device holds of the programs a view is made of: render
    /// and compute pipelines, pipeline and bind group layouts, and shader
    /// modules; and of its targets: textures and texture views.
    fn held(&self) -> ([usize; 5], [usize; 2]) {
        let report = self.instance.as_ref().unwrap().generate_report().unwrap();
        let hub = report.hub_report();
        (
            [
                hub.render_pipelines.num_allocated,
                hub.compute_pipelines.num_allocated,
                hub.pipeline_layouts.num_allocated,
                hub.bind_group_layouts.num_allocated,
                hub.shader_modules.num_allocated,
            ],
            [hub.textures.num_allocated, hub.texture_views.num_allocated],
        )
    }

    /// The texels of the largest texture the main view's reflected view
    /// keeps for its picture (its composite and depth) and for its
    /// directional shadows (a cascade's side), where it holds one.
    fn kept_texels(&self) -> Option<(u32, u32)> {
        let reflected = &self.main.reflected.first()?.view;
        let side = |view: &wgpu::TextureView| view.texture().width() * view.texture().height();
        Some((
            side(&reflected.targets.composite).max(side(&reflected.targets.depth)),
            reflected.shadows.directional.array.texture().width(),
        ))
    }

    /// Renders, submits and finishes a frame of the main view looking at
    /// the mirror, or `back`, away from it, at `level`.
    fn frame(&mut self, back: bool, level: PlanarReflections) {
        self.frame_seen(&input(back), level);
    }

    /// Renders, submits and finishes a frame of the main view seeing
    /// `input` at `level`.
    fn frame_seen(&mut self, input: &FrameInput, level: PlanarReflections) {
        let settings = Settings {
            planar_reflections: level,
            ..self.settings
        };
        self.main
            .resize(&self.device, self.main.sizes.output, 1., &settings);
        let mut views = [ViewFrame {
            view: &mut self.main,
            input,
            settings: &settings,
            output: ViewOutput::Texture(&self.output),
            timing: None,
        }];
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.renderer.render(
            &self.device,
            &self.queue,
            &mut encoder,
            &mut self.scene,
            &mut views,
        );
        self.queue.submit([encoder.finish()]);
        self.renderer.finish_frame(&mut self.scene);
    }

    /// The main view's transparency and composition mask at texel
    /// (column, row), in 0..=1.
    fn composition(&self, (column, row): (u32, u32)) -> f32 {
        let masks = self.main.targets.temporal_masks().unwrap();
        let texels = test_support::read(&self.device, &self.queue, masks[1].texture(), 1);
        f32::from(texels[(row * SIZE[0] + column) as usize]) / 255.
    }

    /// The texels of `view`, a target of the main view's render size, rows
    /// from the top.
    fn texels(&self, view: &wgpu::TextureView) -> Vec<[f32; 4]> {
        test_support::read_view(&self.device, &self.queue, view, self.main.sizes.render)
    }

    /// The main view's composite.
    fn composite(&self) -> Vec<[f32; 4]> {
        self.texels(&self.main.targets.composite)
    }

    /// The planar method's result, premultiplied radiance and confidence,
    /// in a frame without a screen-space method.
    fn planar_result(&self) -> Vec<[f32; 4]> {
        self.texels(self.main.reflections.planar_result().unwrap())
    }

    /// What the frame's screen-space method traced from, as its traced
    /// lobe's perceptual roughness per texel, and its result.
    fn method(&self) -> (Vec<f32>, Vec<[f32; 4]>) {
        let (roughness, [from, result]) = match self.settings.reflection_method {
            ReflectionMethod::Crystal => {
                let post_fx = self.main.post_fx.as_ref().unwrap();
                (3, post_fx.traced_from_and_result().unwrap())
            }
            ReflectionMethod::Velvet => {
                let velvet = self.main.reflections.velvet().unwrap();
                (3, velvet.traced_from_and_result().unwrap())
            }
        };
        let from = self.texels(from).iter().map(|t| t[roughness]).collect();
        (from, self.texels(result))
    }

    /// What the main view holds for a planar reflection: its reflected
    /// views, its reflections' planar method with its targets, and the
    /// temporal masks a shown reflector's surface is marked in under TAA.
    fn holds(&self) -> (usize, bool, bool) {
        (
            self.main.reflected.len(),
            self.main.reflections.holds_planar(),
            self.main.targets.temporal_masks().is_some(),
        )
    }
}

// The cost of an absent reflection. Plausible defects: a view makes a
// reflected view, or the planar method, for a reflector it has not shown;
// it keeps one at a level of `Off`, or for a reflector the scene no longer
// holds, or across a resize that changes its picture's size; it reports
// one it only keeps as shown; a scene that holds a reflector keeps a TAA
// view's temporal masks, and so its composition pass, in frames that show
// no picture. The fixture: a view under TAA, turned away from a mirror,
// then before it, away, before it, at `Off`; then shown and kept across a
// resize; then shown, kept while its material stops naming the reflector,
// and the reflector removed. The oracle is the contract: a view makes a
// reflected view and the planar method only for a reflector it shows,
// keeps them unshown while the reflector is away within the idle period,
// and releases them at once at `Off`, for a removed reflector and across a
// resize; the masks follow what it shows; a scene without a reflector
// holds none of them.
#[test]
fn a_view_holds_a_reflected_view_only_while_it_shows_the_reflector() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    let level = PlanarReflections::Half;
    let shown = |stage: &mut Stage| stage.main.planar_reflections(&stage.device).len();
    for (frame, (back, level, held, showing)) in [
        (true, level, (0, false, false), 0),
        (false, level, (1, true, true), 1),
        (true, level, (1, true, false), 0),
        (false, level, (1, true, true), 1),
        (false, PlanarReflections::Off, (0, false, false), 0),
    ]
    .into_iter()
    .enumerate()
    {
        stage.frame(back, level);
        assert_eq!(stage.holds(), held, "frame {frame}");
        assert_eq!(shown(&mut stage), showing, "frame {frame}");
    }
    // Kept, then a resize that changes the picture's size.
    stage.frame(false, level);
    stage.frame(true, level);
    assert_eq!(stage.holds().0, 1, "kept while away");
    stage.main.resize(&stage.device, [48, 48], 1., &settings());
    stage.frame(true, level);
    assert_eq!(stage.holds(), (0, false, false), "released across a resize");
    // Kept, then the reflector removed.
    stage.frame(false, level);
    let values = stage.scene.material(stage.material).unwrap();
    stage
        .scene
        .set_material(
            &stage.queue,
            stage.material,
            SurfaceMaterial {
                planar_reflector: None,
                ..values
            },
        )
        .unwrap();
    stage.frame(false, level);
    assert_eq!(stage.holds().0, 1, "kept while no material names it");
    stage
        .scene
        .remove_planar_reflector(stage.reflector.unwrap())
        .unwrap();
    stage.frame(false, level);
    assert_eq!(
        stage.holds(),
        (0, false, false),
        "released with the reflector"
    );
    let Some(mut plain) = Stage::new(false) else {
        return;
    };
    plain.frame(false, level);
    assert_eq!(plain.holds(), (0, false, false));
}

// F-12, for a reflected view. Plausible defects: a reflected view kept
// while its reflector is away continues, when it returns, a history it
// does not have. The fixture: a view before a mirror for two frames,
// turned away for one, and back for two. The oracle is the contract's: a
// reflected view's first frame restarts, its second continues, it renders
// nothing while kept, and after a frame that did not show the reflector
// its first frame restarts again, while the consumer, rendered throughout,
// continues.
#[test]
fn a_reflected_view_restarts_when_its_reflector_returns() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    let level = PlanarReflections::Half;
    let continued = |view: &View| view.rendered.as_ref().unwrap().history.valid;
    for (frame, (back, reflected)) in [
        (false, Some(false)),
        (false, Some(true)),
        (true, None),
        (false, Some(false)),
        (false, Some(true)),
    ]
    .into_iter()
    .enumerate()
    {
        stage.frame(back, level);
        let held = stage
            .main
            .reflected
            .first()
            .filter(|held| held.idle == 0)
            .map(|held| continued(&held.view));
        assert_eq!(held, reflected, "frame {frame}: the reflected view");
        assert_eq!(
            continued(&stage.main),
            frame > 0,
            "frame {frame}: the consumer"
        );
    }
}

// M-16. Plausible defect: a reflector's surface, whose picture moves while
// its own motion vectors stand still, is not marked for TAA and FSR, so the
// reflection ghosts. The fixture: a view under TAA before a mirror, and
// the same mirror without its reflector. The oracle is the register's
// rule: the mirror's texels are marked transparency and composition 1 in
// every frame the view shows its picture, a texel beside it is never
// marked, and without the reflector the scene holds no masks at all.
#[test]
fn a_reflectors_surface_is_marked_while_its_picture_shows() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    for frame in 0..3 {
        stage.frame(false, PlanarReflections::Half);
        let mirror = stage.composition((32, 32));
        assert!(
            (mirror - 1.).abs() <= 1. / 255.,
            "frame {frame}: the mirror's composition mask is {mirror}"
        );
        let beside = stage.composition((4, 4));
        assert!(
            beside <= 1. / 255.,
            "frame {frame}: the composition mask beside the mirror is {beside}"
        );
    }
    let Some(mut plain) = Stage::new(false) else {
        return;
    };
    plain.frame(false, PlanarReflections::Half);
    assert!(plain.main.targets.temporal_masks().is_none());
}

// Plausible defect: a view whose projection is not a perspective one shows
// a reflector, whose picture's lookup and clip then take view rays from an
// eye the view does not have. The fixture: the view before the mirror with
// an orthographic camera that holds it. The oracle is the contract: an
// orthographic view shows no reflector and holds nothing for one.
#[test]
fn an_orthographic_view_shows_no_reflector() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    let orthographic = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        // Reversed Z over 0.1..100 m, 4 m wide: the mirror, 0.8 m wide and
        // 3 m ahead, is in it.
        projection: glam::camera::rh::proj::directx::orthographic(-2., 2., -2., 2., 100., 0.1),
        eye: Vec3::ZERO,
    });
    stage.frame_seen(&orthographic, PlanarReflections::Half);
    assert_eq!(stage.holds().0, 0);
    // The same view through a perspective camera shows it.
    stage.frame(false, PlanarReflections::Half);
    assert_eq!(stage.holds().0, 1);
}

// #945. Plausible defect: a view rendering the scene mirrored for a
// reflector whose only surface its instance's material override has faded:
// drawn blended, that surface is no part of the opaque depth, where a
// reflector's picture is composed, so the reflected view would be rendered
// for no pixel. The oracle is the contract: a blended surface shows no
// reflector (a blended material is refused one,
// `SceneError::BlendedPlanarReflector`), and a view makes a reflected view
// only for a reflector it shows: none while the mirror is faded, from the
// view's first frame, and one once the fade ends.
#[test]
fn a_surface_its_instances_override_fades_shows_no_reflector() {
    let Some(mut stage) = Stage::new(true) else {
        return;
    };
    let (mirror, _) = stage.scene.instances.slots.iter().next().unwrap();
    let faded = crate::MaterialOverride {
        alpha: 0.5,
        ..crate::MaterialOverride::default()
    };
    for (over, held) in [(Some(faded), 0), (None, 1)] {
        stage
            .scene
            .set_instance_material_override(&stage.queue, mirror, over)
            .unwrap();
        stage.frame(false, PlanarReflections::Half);
        assert_eq!(stage.holds().0, held, "under {over:?}");
    }
}

// #888, #1007. Plausible defects: a view releases a reflector's reflected
// view, or its planar method, the frame the reflector leaves it, and makes
// them again, with every stage's programs, the frame it returns, which
// costs that frame milliseconds of CPU; it keeps them and makes a program
// all the same on return; or, kept, it holds its picture's targets and
// shadow maps while it shows nothing, itself or through a group that
// bound them (source completion's, a blended draw's, group 0's). The
// fixture: a view without antialiasing (whose targets are then the
// reflections' alone) before a mirror, with a blended pane behind it that
// only the mirror shows, turned away for 30 frames, well within the idle
// period, and back, the device polled after each frame so that it holds
// only what is still referenced. The oracles: the device's own report holds the same
// pipelines, layouts and shader modules while the reflector is away and in
// the frame it returns as while it showed it, and the same textures again
// once it returns; while away, the kept view's picture targets hold one
// texel and its cascades one texel a side, where showing they held the
// picture and the `Low` cascades (1024), and the device holds no more
// textures than while showing, less the planar method's (its coverage
// mask and its own result), which the viewer releases while it shows no
// picture: the kept view holds as many targets as it did, each replaced.
#[test]
fn a_reflector_that_returns_within_the_idle_period_makes_nothing() {
    let Some((instance, device, queue)) = test_support::counted_device() else {
        return;
    };
    let corner = |x: f32, y: f32| (Vec3::new(x * 0.3, y * 0.3, 1.), -Vec3::Z);
    let pane = quad(
        [
            corner(-1., -1.),
            corner(1., -1.),
            corner(1., 1.),
            corner(-1., 1.),
        ],
        crate::asset::Material {
            base: [1., 0., 0., 0.5],
            alpha: crate::AlphaMode::Blend {
                receives_screen_space_reflections: false,
                keeps_specular: false,
            },
            double_sided: true,
            ..test_support::cube().materials.remove(0)
        },
    );
    let Some(mut stage) = Stage::of(
        (device, queue, Some(instance)),
        vec![(mirror(), true), (pane, false)],
        SIZE,
        Settings {
            antialiasing: Antialiasing::Off,
            ..settings()
        },
    ) else {
        return;
    };
    let level = PlanarReflections::Half;
    let frame = |stage: &mut Stage, back| {
        stage.frame(back, level);
        stage
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    };
    for _ in 0..3 {
        frame(&mut stage, false);
    }
    let (programs, targets) = stage.held();
    let (picture, cascade) = stage.kept_texels().unwrap();
    assert!(picture > 1 && cascade == 1024, "{picture} {cascade}");
    let planar = 1 + usize::from(stage.main.reflections.planar_result().is_some());
    for away in 0..30 {
        frame(&mut stage, true);
        let (held_programs, held_targets) = stage.held();
        assert_eq!(held_programs, programs, "away, frame {away}");
        assert_eq!(stage.kept_texels(), Some((1, 1)), "away, frame {away}");
        assert!(
            held_targets[0] <= targets[0] - planar,
            "away, frame {away}: the device holds {} textures, {} while showing, \
             of which the planar method's {planar}",
            held_targets[0],
            targets[0]
        );
    }
    assert_eq!(stage.main.planar_reflections(&stage.device).len(), 0);
    frame(&mut stage, false);
    assert_eq!(stage.held(), (programs, targets), "the frame it returns");
    assert_eq!(stage.kept_texels(), Some((picture, cascade)));
    assert_eq!(stage.main.planar_reflections(&stage.device).len(), 1);
}

// #888. Plausible defect: a reflector left behind pins its reflected view's
// programs and the planar method for good. The fixture: the view before a
// mirror, then turned away for one frame more than the idle period. The
// oracle is the contract: the view then holds no reflected view and no
// planar method, and the device holds fewer pipelines and textures than
// while it showed it.
#[test]
fn a_reflector_away_past_the_idle_period_is_released() {
    let Some(mut stage) = Stage::counted() else {
        return;
    };
    let level = PlanarReflections::Half;
    for _ in 0..3 {
        stage.frame(false, level);
    }
    let showing = stage.held();
    for _ in 0..super::reflected::REFLECTED_VIEW_IDLE_FRAMES {
        stage.frame(true, level);
    }
    assert_eq!(stage.holds().0, 1, "kept for the idle period");
    stage.frame(true, level);
    assert_eq!(stage.holds(), (0, false, false), "released after it");
    let away = stage.held();
    assert!(
        away.0[0] < showing.0[0] && away.1[0] < showing.1[0],
        "the device holds {away:?} after the release, {showing:?} while showing it"
    );
}

// Plausible defects: sprites left out of a reflected view, which runs the
// transparent stage; faced to the consumer's camera rather than the
// reflected one, or placed through the reflected view's oblique, cropped
// projection wrongly, so a mirror shows them on the wrong side or not at
// all. The fixture: a masked red sprite 0.6 m wide 1 m behind the camera,
// which the camera does not see, 0.2 m to its right, before the mirror
// 3 m ahead. The oracle is the mirror's geometry: the sprite's mirror
// image stands 7 m ahead, 0.2 m to the right, so the view sees it red in
// the mirror along (0.2, 0, -7) and not along (-0.2, 0, -7), where the
// mirror shows the empty sky.
#[test]
fn a_sprite_shows_in_a_mirror_where_its_mirror_image_stands() {
    use crate::sprite::{Sprite, SpriteBatch, SpriteBlend};
    let Some(mut stage) = Stage::counted() else {
        return;
    };
    let red = crate::asset::Image::Rgba8(image::RgbaImage::from_pixel(
        1,
        1,
        image::Rgba([255, 0, 0, 255]),
    ));
    let image = stage
        .scene
        .add_sprite_image(&stage.device, &stage.queue, &red)
        .unwrap();
    let batch = stage
        .scene
        .add_sprite_batch(&SpriteBatch {
            blend: SpriteBlend::Masked { cutoff: 0.5 },
            ..SpriteBatch::new(image)
        })
        .unwrap();
    let sprite = Sprite::new(Vec3::new(0.2, 0., 1.), glam::Vec2::splat(0.6));
    stage
        .scene
        .set_sprites(&stage.device, &stage.queue, batch, &[sprite])
        .unwrap();
    stage.frame(false, PlanarReflections::Full);
    let composite = test_support::read(
        &stage.device,
        &stage.queue,
        stage.main.targets.composite.texture(),
        8,
    );
    // The texel along a direction from the camera at the origin.
    let texel = |direction: Vec3| {
        let x = direction.x / -direction.z / 0.5f32.tan();
        let column = ((x * 0.5 + 0.5) * SIZE[0] as f32) as u32;
        let row = SIZE[1] / 2;
        let at = ((row * SIZE[0] + column) * 8) as usize;
        [0, 1].map(|c| test_support::half(&composite[at + c * 2..at + c * 2 + 2]))
    };
    let [shown, shown_green] = texel(Vec3::new(0.2, 0., -7.));
    let [opposite, _] = texel(Vec3::new(-0.2, 0., -7.));
    assert!(
        shown > 0.5 && shown_green < 0.1,
        "the mirror image: {shown}, {shown_green}"
    );
    assert!(opposite < 0.1, "the other side: {opposite}");
}

// A reflected view shades the scene's materials through the same owner as
// every view, so a map's UV set and transform hold in a mirror (Material
// map coordinates). Plausible defect: the reflected view's pipelines drawn
// without the material's second set or its transform. The fixture: an
// unlit, double-sided, masked red quad 1.2 m wide, 1 m behind the camera,
// which the camera does not see; its base map (`half_cut_out`: its left
// half cut out) is on the second set, which runs against world X, through
// a transform that mirrors it back (u' = 1 - u), so its +X half is kept;
// its first set lies in the map's kept half. The oracle is the mirror's
// geometry, as for the sprite above: the view sees the quad red in the
// mirror along (0.2, 0, -7) and the sky along (-0.2, 0, -7); read from
// the first set both show red, and from the second untransformed the two
// swap.
#[test]
fn a_map_on_the_second_set_through_a_transform_holds_in_a_mirror() {
    use crate::asset::{UvSet, UvTransform};
    let Some(mut stage) = Stage::counted() else {
        return;
    };
    let mut quad = test_support::masked(test_support::cube(), 0.5);
    quad.meshes[0] = crate::asset::CpuMesh {
        vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .map(|(x, y): (f32, f32)| crate::asset::Vertex {
                position: [x * 0.6, y * 0.6, 1.],
                normal: [0., 0., -1.],
                uv: [0.9, 0.5],
                uv1: [(1. - x) * 0.5, 0.5],
                color: [1.; 4],
                ..bytemuck::Zeroable::zeroed()
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    };
    let material = &mut quad.materials[0];
    material.base = [1., 0., 0., 1.];
    material.unlit = true;
    material.double_sided = true;
    let base = material.base_texture.as_mut().unwrap();
    base.uv_set = UvSet::Uv1;
    base.transform = UvTransform {
        offset: [1., 0.],
        rotation: 0.,
        scale: [-1., 1.],
    };
    let ids = stage
        .scene
        .add_asset(&stage.device, &stage.queue, quad)
        .unwrap();
    stage
        .scene
        .add_instance(
            &stage.device,
            &stage.queue,
            InstanceState::new(ids.model),
            Mobility::Static,
        )
        .unwrap();
    stage.frame(false, PlanarReflections::Full);
    let composite = test_support::read(
        &stage.device,
        &stage.queue,
        stage.main.targets.composite.texture(),
        8,
    );
    // The texel along a direction from the camera at the origin.
    let texel = |direction: Vec3| {
        let x = direction.x / -direction.z / 0.5f32.tan();
        let column = ((x * 0.5 + 0.5) * SIZE[0] as f32) as u32;
        let row = SIZE[1] / 2;
        let at = ((row * SIZE[0] + column) * 8) as usize;
        [0, 1].map(|c| test_support::half(&composite[at + c * 2..at + c * 2 + 2]))
    };
    let [kept, kept_green] = texel(Vec3::new(0.2, 0., -7.));
    let [cut, _] = texel(Vec3::new(-0.2, 0., -7.));
    assert!(
        kept > 0.5 && kept_green < 0.1,
        "the kept half in the mirror: {kept}, {kept_green}"
    );
    assert!(cut < 0.1, "the cut-out half in the mirror: {cut}");
}

/// tan of half the stages' vertical field of view, 1 rad, at aspect 1.
fn half_field() -> f32 {
    0.5f32.tan()
}

/// An unlit, double-sided square of `colour`, `half` metres from its centre
/// `at` to each side, in a plane of constant z.
fn card(at: Vec3, half: f32, colour: [f32; 3]) -> Asset {
    let corner = |x: f32, y: f32| (at + Vec3::new(x * half, y * half, 0.), Vec3::NEG_Z);
    let [r, g, b] = colour;
    quad(
        [
            corner(-1., -1.),
            corner(1., -1.),
            corner(1., 1.),
            corner(-1., 1.),
        ],
        crate::asset::Material {
            base: [r, g, b, 1.],
            unlit: true,
            double_sided: true,
            ..test_support::cube().materials.remove(0)
        },
    )
}

/// The mirror law, and D-77's lookup, for a point `at` of a reflector in
/// the stages' plane (z = -3, facing +Z) whose shading normal is `normal`,
/// seen from the origin, before a wall at z = `wall` behind the viewer:
/// where the reflected ray meets the wall, and where in the viewer's image,
/// seen through the plane (NDC, the mirror image unflipped), the picture is
/// read: the reflected ray followed as far as the mirror direction reaches
/// the wall (D-77 (8)), mirrored in the plane and projected.
fn reflected(at: Vec3, normal: Vec3, wall: f32) -> (Vec3, Vec2) {
    let incoming = at.normalize();
    let ray = incoming - 2. * incoming.dot(normal) * normal;
    let hit = at + ray * ((wall - at.z) / ray.z);
    let mirror_ray = incoming * Vec3::new(1., 1., -1.);
    let reach = (wall - at.z) / mirror_ray.z;
    let read = at + ray * reach;
    // Mirrored in z = -3, then seen from the origin looking down -Z.
    let image = Vec3::new(read.x, read.y, -6. - read.z);
    (hit, image.truncate() / -image.z / half_field())
}

// #966, D-128: the border fade. Plausible defects: a lookup that a
// surface's own normal sends out of its reflector's picture reads the
// picture's border texel at full confidence, so the border is smeared over
// the reflector; the confidence is cut to 0 at the picture's edge in one
// step; a reflector that runs off the screen, whose picture has no guard
// band there, loses its picture near the edge where its normal does not
// lean. The fixture: a 256-pixel view before a mirror that runs off the
// right of the screen (x from 0.3 m to 1.9 m, 3 m ahead, where the screen
// ends at 1.64 m), whose shading normal leans toward +X from 0 at its left
// edge to 0.09 rad at its right; a bright wall 50 m behind the viewer, so
// the picture is bright wherever it is read, where the reflector's
// fallback, the dark environment, is not. The oracle is the mirror law
// (`reflected`), computed here per pixel of the middle row: where the
// picture is read a quarter of the image inside its edge, the method's
// result is the picture at confidence 1; where it is read beyond the
// image's edge, which no picture reaches past, confidence is 0 and the
// composite is the one the same frame gives with planar reflections off;
// between them confidence falls monotonically, through at least three
// pixels strictly between, by under 0.45 a pixel. Before #966 every pixel
// held confidence 1 and the wall's radiance.
#[test]
fn a_lookup_that_leaves_the_picture_fades_to_the_fallback() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    const SIDE: u32 = 256;
    let (left, right, lean, wall) = (0.3, 1.9, 0.09f32, 50.);
    let leaning = Vec3::new(lean.sin(), 0., lean.cos());
    let mirror = quad(
        [
            (Vec3::new(left, -0.5, -3.), Vec3::Z),
            (Vec3::new(right, -0.5, -3.), leaning),
            (Vec3::new(right, 0.5, -3.), leaning),
            (Vec3::new(left, 0.5, -3.), Vec3::Z),
        ],
        metal(),
    );
    let bright = card(Vec3::new(0., 0., wall), 400., [1.; 3]);
    let Some(mut stage) = Stage::of(
        (device, queue, None),
        vec![(mirror, true), (bright, false)],
        [SIDE; 2],
        Settings {
            antialiasing: Antialiasing::Off,
            ..settings()
        },
    ) else {
        return;
    };
    stage.frame(false, PlanarReflections::Full);
    let (result, shown) = (stage.planar_result(), stage.composite());
    stage.frame(false, PlanarReflections::Off);
    let fallback = stage.composite();
    let row = SIDE / 2;
    let (mut whole, mut gone, mut between) = (0, 0, 0);
    let mut last = 1f32;
    for column in 0..SIDE {
        // The pixel's centre on the mirror's plane.
        let ndc = |texel: u32| (texel as f32 + 0.5) / SIDE as f32 * 2. - 1.;
        let at = Vec3::new(
            ndc(column) * half_field() * 3.,
            -ndc(row) * half_field() * 3.,
            -3.,
        );
        // Within the mirror, a pixel clear of its left edge.
        if at.x < left + 0.03 {
            continue;
        }
        let share = (at.x - left) / (right - left);
        let normal = Vec3::Z.lerp(leaning, share).normalize();
        let (_, read) = reflected(at, normal, wall);
        let index = (row * SIDE + column) as usize;
        let confidence = result[index][3];
        let differs = (shown[index][0] - fallback[index][0]).abs();
        if read.x < 0.75 {
            whole += 1;
            assert!(
                confidence > 0.998 && result[index][0] > 0.5 && differs > 0.5,
                "column {column}, read at {read}: {:?}, {differs} from the fallback",
                result[index]
            );
        } else if read.x > 1.03 {
            gone += 1;
            assert!(
                confidence < 0.002 && differs < 0.02,
                "column {column}, read at {read}: {:?}, {differs} from the fallback",
                result[index]
            );
        }
        between += u32::from(confidence > 0.02 && confidence < 0.98);
        assert!(
            confidence <= last + 1e-3 && last - confidence < 0.45,
            "column {column}: confidence {confidence} after {last}"
        );
        last = confidence;
    }
    assert!(
        whole > 20 && gone > 20 && between >= 3,
        "{whole} pixels read inside, {gone} beyond the image, {between} between"
    );
}

// #966, D-128: the guard band. Plausible defects: a picture cropped to its
// reflector's bounds, so what a leaning surface reads beside them is not in
// it; a guard band that fades from its first texel, so what it holds shows
// dimmed. The fixture: a 256-pixel view before a mirror 0.8 m wide whose
// shading normal leans 0.02 rad toward +X, or not at all; a green wall
// 20 m behind the viewer with a red marker 0.3 m wide on it where the
// mirror law (`reflected`) sends the ray from a point of the mirror 5 cm
// inside its right edge. The marker's image through the plane lies beside
// the mirror's bounds, within the inner half of the guard band (a
// thirty-second of the image: 8 texels), which the fixture asserts. The
// oracle: the leaning mirror shows the marker at that point, red, at
// confidence 1; the flat mirror shows the wall there, green. Before #966
// the picture ended a texel beside the bounds and the point read its
// border texel, the wall.
#[test]
fn a_leaning_reflector_reads_the_guard_band_beside_its_bounds() {
    const SIDE: u32 = 256;
    let (wall, half_width) = (20., 0.4);
    let at = Vec3::new(half_width - 0.05, 0., -3.);
    for (lean, marker_shows) in [(0.02f32, true), (0., false)] {
        let Some((device, queue)) = test_support::device() else {
            return;
        };
        let leaning = Vec3::new(0.02f32.sin(), 0., 0.02f32.cos());
        let (hit, read) = reflected(at, leaning, wall);
        // In texels of the image beyond the mirror's right bound.
        let beside = (read.x - half_width / 3. / half_field()) * SIDE as f32 / 2.;
        assert!(
            (2.5..5.5).contains(&beside),
            "the fixture reads the guard band's inner half: {beside} texels beside the bounds"
        );
        let normal = Vec3::new(lean.sin(), 0., lean.cos());
        let corner = |x: f32, y: f32| (Vec3::new(x * half_width, y * half_width, -3.), normal);
        let mirror = quad(
            [
                corner(-1., -1.),
                corner(1., -1.),
                corner(1., 1.),
                corner(-1., 1.),
            ],
            metal(),
        );
        let green = card(Vec3::new(0., 0., wall), 200., [0., 1., 0.]);
        let marker = card(hit - Vec3::Z * 0.01, 0.15, [1., 0., 0.]);
        let Some(mut stage) = Stage::of(
            (device, queue, None),
            vec![(mirror, true), (green, false), (marker, false)],
            [SIDE; 2],
            Settings {
                antialiasing: Antialiasing::Off,
                ..settings()
            },
        ) else {
            return;
        };
        stage.frame(false, PlanarReflections::Full);
        let column = ((at.x / 3. / half_field() * 0.5 + 0.5) * SIDE as f32) as u32;
        let index = (SIDE / 2 * SIDE + column) as usize;
        let [red, green, _, confidence] = stage.planar_result()[index];
        assert!(
            confidence > 0.998,
            "leaning {lean}: confidence {confidence}"
        );
        assert_eq!(
            red > 0.5 && green < 0.2,
            marker_shows,
            "leaning {lean}: the mirror reads ({red}, {green}) at column {column}"
        );
        assert_eq!(
            green > 0.5 && red < 0.2,
            !marker_shows,
            "leaning {lean}: the mirror reads ({red}, {green}) at column {column}"
        );
    }
}

// #966. Plausible defect: the planar method holding a result of its own
// beside a screen-space method's, with a pass that copies one into the
// other. The fixture: a view without antialiasing before a mirror, with
// and without each screen-space method, showing the mirror's picture and
// with planar reflections off. The oracle is wgpu's own count of the
// device's textures, once it has freed what earlier frames let go of: what
// showing the picture adds to the view (the reflected view, the same
// whatever the viewer's method, and the planar method's targets) is one
// texture more without a method, the planar method's own result, than
// beside one, whose result takes the pictures in place. Before #966 the
// planar method held the same three targets in both.
#[test]
fn the_planar_method_holds_a_result_only_without_a_screen_space_method() {
    use PlanarReflections::{Half, Off as Hidden};
    use ScreenSpaceReflections::{Full, Off};
    for method in [ReflectionMethod::Crystal, ReflectionMethod::Velvet] {
        let Some((instance, device, queue)) = test_support::counted_device() else {
            return;
        };
        let Some(mut stage) = Stage::of(
            (device, queue, Some(instance)),
            vec![(mirror(), true)],
            SIZE,
            Settings {
                antialiasing: Antialiasing::Off,
                reflection_method: method,
                ..settings()
            },
        ) else {
            return;
        };
        let mut textures = |traced, planar| {
            stage.settings.screen_space_reflections = traced;
            for _ in 0..3 {
                stage.frame(false, planar);
                stage
                    .device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
            }
            stage.held().1[0] as i64
        };
        let without_method = textures(Off, Half) - textures(Off, Hidden);
        let beside_method = textures(Full, Half) - textures(Full, Hidden);
        assert_eq!(
            without_method - beside_method,
            1,
            "{method:?}: showing the picture adds {without_method} textures without a \
             screen-space method and {beside_method} beside one"
        );
    }
}

// #966. Plausible defects: the screen-space method tracing a reflector's
// surface, whose result the picture then replaces; leaving untraced a
// blended receiver over a reflector, whose result is the method's own; the
// picture written to a result other than the method's, or over a receiver.
// The fixture: a view with each method at full resolution before the
// mirror (texels 25 to 39 of 64), with a blended receiver, smooth metal,
// 2 m ahead over the mirror's right half and the sky beside it (texels 34
// to 49). The oracle is each method's own contract: it traces a surface
// whose traced lobe's perceptual roughness is below its cutoff, and never
// one of roughness 1 (R-6, R-25) or, for Crystal, a negative one (DFX-71).
// So, read from what each method traces from: while the view shows the
// reflector, its bare surface has that roughness and with planar
// reflections off its own, under the cutoff; the receiver's lobe, over the
// mirror and beside it, and the sky are the same in both. And, read from the method's own result: the bare mirror holds
// the picture at confidence 1 while it shows and the method's miss
// without; under the receiver it never holds a picture.
#[test]
fn a_screen_space_method_leaves_a_reflectors_surface_untraced() {
    for (method, untraced) in [
        (ReflectionMethod::Crystal, -1.),
        (ReflectionMethod::Velvet, 1.),
    ] {
        let Some((device, queue)) = test_support::device() else {
            return;
        };
        let pane = |x: f32, y: f32| (Vec3::new(0.325 + x * 0.275, y * 0.6, -2.), Vec3::Z);
        let receiver = quad(
            [pane(-1., -1.), pane(1., -1.), pane(1., 1.), pane(-1., 1.)],
            crate::asset::Material {
                base: [1., 1., 1., 0.5],
                metallic: 1.,
                roughness: 0.05,
                alpha: crate::AlphaMode::Blend {
                    receives_screen_space_reflections: true,
                    keeps_specular: false,
                },
                ..test_support::cube().materials.remove(0)
            },
        );
        let Some(mut stage) = Stage::of(
            (device, queue, None),
            vec![(mirror(), true), (receiver, false)],
            SIZE,
            Settings {
                antialiasing: Antialiasing::Off,
                screen_space_reflections: ScreenSpaceReflections::Full,
                reflection_method: method,
                ..settings()
            },
        ) else {
            return;
        };
        let texel = |column: u32| (32 * SIZE[0] + column) as usize;
        let (bare, covered, beside, sky) = (texel(28), texel(37), texel(45), texel(4));
        stage.frame(false, PlanarReflections::Half);
        let (shown, shown_result) = stage.method();
        stage.frame(false, PlanarReflections::Off);
        let (plain, plain_result) = stage.method();
        assert_eq!(
            shown[bare], untraced,
            "{method:?}: the mirror while it shows"
        );
        assert!(
            plain[bare] < 0.2,
            "{method:?}: the mirror without its picture: {}",
            plain[bare]
        );
        for (name, at) in [("under", covered), ("beside", beside), ("sky", sky)] {
            assert_eq!(shown[at], plain[at], "{method:?}: {name} the receiver");
        }
        assert!(
            plain[covered] < 0.2 && plain[beside] < 0.2,
            "{method:?}: the receiver is traced: {} {}",
            plain[covered],
            plain[beside]
        );
        assert_eq!(shown_result[bare][3], 1., "{method:?}: the picture");
        assert!(
            plain_result[bare][3] < 0.5,
            "{method:?}: the method's own result on the mirror: {:?}",
            plain_result[bare]
        );
        assert!(
            shown_result[covered][3] < 0.5,
            "{method:?}: under the receiver: {:?}",
            shown_result[covered]
        );
    }
}

// Final colour cannot distinguish an overwritten trace from a skipped
// one. Read the method adapters' own roughness and confidence instead.
#[test]
fn a_covered_transmitting_lobe_is_not_traced_again() {
    for (method, untraced) in [
        (ReflectionMethod::Crystal, -1.),
        (ReflectionMethod::Velvet, 1.),
    ] {
        let Some(mut stage) = Stage::counted() else {
            return;
        };
        let values = stage.scene.material(stage.material).unwrap();
        stage
            .scene
            .set_material(
                &stage.queue,
                stage.material,
                SurfaceMaterial {
                    alpha: crate::AlphaMode::Blend {
                        receives_screen_space_reflections: true,
                        keeps_specular: true,
                    },
                    transmission: 1.,
                    metallic: 0.,
                    roughness: 0.05,
                    ..values
                },
            )
            .unwrap();
        stage.settings.screen_space_reflections = ScreenSpaceReflections::Full;
        stage.settings.reflection_method = method;
        let centre = 32 * 64 + 32;
        stage.frame(false, PlanarReflections::Off);
        let (plain, _) = stage.method();
        assert!(
            (0. ..0.2).contains(&plain[centre]),
            "{method:?} {:?}",
            plain[centre]
        );
        stage.frame(false, PlanarReflections::Half);
        let (shown, result) = stage.method();
        assert_eq!(shown[centre], untraced, "{method:?}");
        assert_eq!(result[centre][3], 1.);
        stage.frame(false, PlanarReflections::Off);
        assert_eq!(stage.method().0[centre], plain[centre]);
    }
}

// A producer skipped by the frame order never reaches mark or composition.
// Compare wgpu's live textures and views with the same warmed producer
// rendering normally without a picture, both while kept and at Off.
#[test]
fn a_hidden_feed_releases_its_water_picture_and_bindings() {
    use PlanarReflections::{Half, Off};
    for method in [
        None,
        Some(ReflectionMethod::Crystal),
        Some(ReflectionMethod::Velvet),
    ] {
        let Some(mut stage) = Stage::counted() else {
            return;
        };
        let description = crate::RenderTexture::new(SIZE);
        let texture = stage
            .scene
            .add_render_texture(&stage.device, description)
            .unwrap();
        let (screen, _) =
            test_support::add_static(&stage.device, &stage.queue, &mut stage.scene, mirror());
        let screen = screen.materials[0];
        let values = stage.scene.material(screen).unwrap();
        stage
            .scene
            .set_material(
                &stage.queue,
                screen,
                SurfaceMaterial {
                    emission_render_texture: Some(texture),
                    ..values
                },
            )
            .unwrap();
        let values = stage.scene.material(stage.material).unwrap();
        stage
            .scene
            .set_material(
                &stage.queue,
                stage.material,
                SurfaceMaterial {
                    alpha: crate::AlphaMode::Blend {
                        receives_screen_space_reflections: true,
                        keeps_specular: true,
                    },
                    transmission: 1.,
                    metallic: 0.,
                    ..values
                },
            )
            .unwrap();
        let settings = Settings {
            planar_reflections: Off,
            screen_space_reflections: ScreenSpaceReflections::Off,
            ..stage.settings
        };
        let mut feed = View::new(
            &stage.renderer,
            &stage.device,
            &stage.queue,
            description.format(),
            SIZE,
            1.,
            &settings,
        )
        .unwrap();
        let mut frame = |hidden, faces, level| {
            let normal = if faces { Vec3::Z } else { -Vec3::Z };
            stage
                .scene
                .set_planar_reflector(
                    stage.reflector.unwrap(),
                    PlanarReflector::new(-Vec3::Z * 3., normal),
                )
                .unwrap();
            let feed_settings = Settings {
                planar_reflections: level,
                screen_space_reflections: if method.is_some() {
                    ScreenSpaceReflections::Full
                } else {
                    ScreenSpaceReflections::Off
                },
                reflection_method: method.unwrap_or(ReflectionMethod::Crystal),
                ..settings
            };
            let mut encoder = stage.device.create_command_encoder(&Default::default());
            let mut views = [
                ViewFrame {
                    view: &mut stage.main,
                    input: &input(hidden),
                    settings: &settings,
                    output: ViewOutput::Texture(&stage.output),
                    timing: None,
                },
                ViewFrame {
                    view: &mut feed,
                    input: &input(false),
                    settings: &feed_settings,
                    output: ViewOutput::RenderTexture(texture),
                    timing: None,
                },
            ];
            stage.renderer.render(
                &stage.device,
                &stage.queue,
                &mut encoder,
                &mut stage.scene,
                &mut views,
            );
            stage.queue.submit([encoder.finish()]);
            stage.renderer.finish_frame(&mut stage.scene);
            stage
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            assert_eq!(
                feed.planar_reflections(&stage.device).len(),
                usize::from(!hidden && faces && level != Off)
            );
            stage.held().1
        };
        for _ in 0..4 {
            frame(false, true, Off);
        }
        let disabled = frame(false, true, Off);
        frame(false, true, Half);
        let idle = frame(false, false, Half);
        frame(false, true, Half);
        assert_eq!(frame(true, true, Half), idle, "{method:?} hidden");
        assert_eq!(frame(true, true, Off), disabled, "{method:?} disabled");
    }
}

// The mirror image of the wall crosses the water at row 46. A submerged
// shelf hides the left half of the reflected camera's picture, leaving SSR
// alone there and a partial footprint at its edge. At each method's fade
// midpoint, compare against the same wall traced with the picture disabled.
#[test]
fn water_misses_keep_the_screen_methods_roughness_fade() {
    use PlanarReflections::{Full, Off};
    for (method, roughness) in [
        (ReflectionMethod::Crystal, 0.175),
        (ReflectionMethod::Velvet, 0.35),
    ] {
        let Some((device, queue)) = test_support::device() else {
            return;
        };
        let horizontal = |y, x| {
            quad(
                [(-20., -0.5), (x, -0.5), (x, -30.), (-20., -30.)]
                    .map(|(x, z)| (Vec3::new(x, y, z), Vec3::Y)),
                metal(),
            )
        };
        let wall = quad(
            [(-6., -2.), (6., -2.), (6., 3.), (-6., 3.)]
                .map(|(x, y)| (Vec3::new(x, y, -10.), Vec3::Z)),
            crate::asset::Material {
                base: [0., 0., 20., 1.],
                unlit: true,
                ..Default::default()
            },
        );
        let Some(mut stage) = Stage::of(
            (device, queue, None),
            vec![
                (horizontal(-1., 20.), true),
                (wall, false),
                (horizontal(-1.1, 0.), false),
            ],
            SIZE,
            Settings {
                reflection_method: method,
                antialiasing: Antialiasing::Off,
                screen_space_reflections: ScreenSpaceReflections::Off,
                ..settings()
            },
        ) else {
            return;
        };
        stage
            .scene
            .set_planar_reflector(
                stage.reflector.unwrap(),
                PlanarReflector::new(-Vec3::Y, Vec3::Y),
            )
            .unwrap();
        let values = stage.scene.material(stage.material).unwrap();
        let shader = test_support::add_test_shader(&mut stage.scene);
        stage
            .scene
            .set_material(
                &stage.queue,
                stage.material,
                SurfaceMaterial {
                    alpha: crate::AlphaMode::Blend {
                        receives_screen_space_reflections: true,
                        keeps_specular: true,
                    },
                    shader: Some(crate::MaterialShader {
                        shader,
                        displacement_bound: 0.25,
                    }),
                    roughness,
                    metallic: 0.,
                    transmission: 1.,
                    base: [0., 0., 0., 1.],
                    ..values
                },
            )
            .unwrap();
        test_support::set_test_params(
            &mut stage.scene,
            &stage.queue,
            stage.material,
            Default::default(),
        );
        stage.frame(false, Full);
        let picture = stage.planar_result();
        let direct = stage.composite();
        stage.settings.screen_space_reflections = ScreenSpaceReflections::Full;
        let mut sample = |level| {
            for _ in 0..4 {
                stage.frame(false, level);
            }
            (stage.method().1, stage.composite())
        };
        let (ssr, control) = sample(Off);
        let (combined, shown) = sample(Full);
        for (row, col, partial) in [(53, 12, false), (46, 31, true)] {
            let i = row * 64 + col;
            let coverage = picture[i][3];
            assert!(
                if partial {
                    (0.05..0.95).contains(&coverage)
                } else {
                    coverage == 0.
                },
                "{method:?} {row}: {coverage}"
            );
            assert!(
                ssr[i][3] > 0.1 && control[i][2] > 0.1,
                "{method:?} {row} no wall: {:?}",
                ssr[i]
            );
            // The two independent controls isolate the reflected wall.
            // Its residual share must keep the same fade in the composite
            // and the same confidence in the method result. Allow 1% for
            // binary16 roughness and multiple half-float stores.
            let expected = direct[i][2] + (1. - coverage) * control[i][2];
            let confidence = coverage + (1. - coverage) * 0.5 * ssr[i][3];
            assert!(
                (shown[i][2] - expected).abs() < expected * 0.01,
                "{method:?} {row} got {} expected {expected}",
                shown[i][2]
            );
            assert!(
                (combined[i][3] - confidence).abs() < 0.01,
                "{method:?} {row} got {} expected {confidence}",
                combined[i][3]
            );
        }
    }
}

// A flat sheet filling the entire screen sees a uniform white wall. The
// half-texel footprint at the very last pixel cannot lose any light.
#[test]
fn reduced_water_pictures_keep_the_outermost_rows_and_columns() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut sheet = mirror();
    for vertex in &mut sheet.meshes[0].vertices {
        vertex.position[0] *= 6.;
        vertex.position[1] *= 6.;
    }
    let Some(mut stage) = Stage::of(
        (device, queue, None),
        vec![(sheet, true), (card(Vec3::Z, 20., [1.; 3]), false)],
        SIZE,
        Settings {
            antialiasing: Antialiasing::Off,
            screen_space_reflections: ScreenSpaceReflections::Off,
            ..settings()
        },
    ) else {
        return;
    };
    let values = stage.scene.material(stage.material).unwrap();
    for roughness in [0.0, 0.4] {
        stage
            .scene
            .set_material(
                &stage.queue,
                stage.material,
                SurfaceMaterial {
                    alpha: crate::AlphaMode::Blend {
                        receives_screen_space_reflections: true,
                        keeps_specular: true,
                    },
                    metallic: 0.,
                    roughness,
                    transmission: 1.,
                    ..values
                },
            )
            .unwrap();
        for level in [PlanarReflections::Half, PlanarReflections::Quarter] {
            stage.frame(false, level);
            let result = stage.planar_result();
            let side = SIZE[0] as usize;
            for p in 0..side {
                for i in [p, side * (side - 1) + p, p * side, p * side + side - 1] {
                    assert!(
                        result[i].iter().all(|v| (*v - 1.).abs() < 0.002),
                        "roughness {roughness} {level:?} pixel {i}: {:?}",
                        result[i]
                    );
                }
            }
        }
    }
}

// A non-mirror opaque blocker coplanar with transmitting water wins the
// surface (strictly nearer receiver depth test) and must not acquire planar
// coverage, lose SSR, or inherit a mirror sharing the reflector ID.
#[test]
fn coplanar_opaque_blocker_keeps_ssr_and_gets_no_mirror_picture() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut blocker = mirror();
    for vertex in &mut blocker.meshes[0].vertices {
        vertex.position[0] *= 0.35;
        vertex.position[1] *= 0.35;
    }
    blocker.materials[0].base = [0., 0., 0., 1.];
    blocker.materials[0].roughness = 0.05;
    blocker.materials[0].metallic = 1.;
    let mut shared_mirror = mirror();
    for vertex in &mut shared_mirror.meshes[0].vertices {
        vertex.position[0] = vertex.position[0] * 0.25 + 0.7;
        vertex.position[1] *= 0.25;
    }
    let Some(mut stage) = Stage::of(
        (device, queue, None),
        vec![
            (mirror(), true),
            (blocker, false),
            (shared_mirror, true),
            (card(Vec3::Z, 20., [1., 0., 0.]), false),
        ],
        SIZE,
        Settings {
            antialiasing: Antialiasing::Off,
            screen_space_reflections: ScreenSpaceReflections::Full,
            reflection_method: ReflectionMethod::Crystal,
            ..settings()
        },
    ) else {
        return;
    };
    let values = stage.scene.material(stage.material).unwrap();
    stage
        .scene
        .set_material(
            &stage.queue,
            stage.material,
            SurfaceMaterial {
                alpha: crate::AlphaMode::Blend {
                    receives_screen_space_reflections: true,
                    keeps_specular: true,
                },
                metallic: 0.,
                transmission: 1.,
                ..values
            },
        )
        .unwrap();
    stage.settings.screen_space_reflections = ScreenSpaceReflections::Off;
    stage.frame(false, PlanarReflections::Full);
    let side = SIZE[0] as usize;
    let center = (side / 2) * side + side / 2;
    let planar = stage.planar_result();
    assert!(
        planar[center].iter().all(|v| v.abs() < 0.001),
        "coplanar opaque blocker received planar picture: {:?}",
        planar[center]
    );
    stage.settings.screen_space_reflections = ScreenSpaceReflections::Full;
    stage.frame(false, PlanarReflections::Full);
    let (traced_roughness, ssr_result) = stage.method();
    assert!(
        (0.0..0.2).contains(&traced_roughness[center]),
        "coplanar opaque blocker was excluded from SSR: roughness {}",
        traced_roughness[center]
    );
    assert!(
        ssr_result[center][0] < 0.01,
        "coplanar opaque blocker received shared mirror picture under SSR: {:?}",
        ssr_result[center]
    );
}

mod toon_tests {
    use super::*;

    // A white Lambert card behind the eye is visible only in the mirror.
    // At normal incidence its reflected radiance must drop to 40% of PBR.
    #[test]
    fn reflected_view_uses_the_edited_band() {
        let Some(mut stage) = Stage::counted() else {
            return;
        };
        let corner = |x, y| (Vec3::new(x, y, 1.), Vec3::NEG_Z);
        let card = quad(
            [
                corner(-2., -2.),
                corner(-2., 2.),
                corner(2., 2.),
                corner(2., -2.),
            ],
            crate::asset::Material {
                base: [1.; 4],
                metallic: 0.,
                specular: 0.,
                ..Default::default()
            },
        );
        let id = test_support::add_static(&stage.device, &stage.queue, &mut stage.scene, card)
            .0
            .materials[0];
        let mut input = input(false);
        input.directional_lights[0] = Some(crate::DirectionalLight {
            direction: Vec3::Z,
            ..Default::default()
        });
        let [plain, band] = [None, Some(crate::ToonShading::default())].map(|toon| {
            let mut m = stage.scene.material(id).unwrap();
            m.toon = toon;
            stage.scene.set_material(&stage.queue, id, m).unwrap();
            stage.frame_seen(&input, PlanarReflections::Full);
            stage.composite()[32 * 64 + 32][0]
        });
        assert!(
            plain > 0.9 && (band / plain - 0.4).abs() < 0.01,
            "{plain} -> {band}"
        );
    }
}
