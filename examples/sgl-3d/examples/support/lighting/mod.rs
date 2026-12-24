//! Same public-API lighting routes for the native replay, scenarios and WebGPU.
#[path = "../cuboid.rs"]
mod geometry;
mod measure;
#[cfg(test)]
pub use measure::open_storey;
#[cfg(not(target_arch = "wasm32"))]
pub use measure::reference;
pub use measure::{checkpoint, instrument, validate};

use geometry::cuboid;
use sgl_3d::{
    AutoExposure, Backdrop, Camera, DirectionalLight, DirectionalShadow, DynamicGiVolume,
    FrameInput, InstanceId, InstanceState, Mobility, Renderer, Scene, View, ViewFrame, ViewOutput,
    asset::{Asset, Material},
    glam::{Mat4, Vec3, camera},
    settings::{
        AmbientOcclusionQuality, Antialiasing, Bloom, DynamicGiQuality, SceneResolution,
        ScreenSpaceReflections, Settings, ShadowQuality,
    },
    timing::GpuTiming,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    Door,
    Floors,
    Tunnel,
    Demolition,
    Streaming,
}
#[cfg_attr(test, allow(dead_code))]
pub const ROUTES: [Route; 5] = [
    Route::Door,
    Route::Floors,
    Route::Tunnel,
    Route::Demolition,
    Route::Streaming,
];
pub const SIZE: [u32; 2] = [96, 64];
pub const OPEN: u32 = 48;
pub const CLOSE: u32 = 160;
pub const FRAMES: u32 = 272;
pub const LIGHT: [f32; 3] = [8., 4., 2.];
pub const ALBEDO: f32 = 0.6;
const PROP_SIZE: Vec3 = Vec3::new(0.6, 0.8, 0.6);

pub fn settings() -> Settings {
    Settings {
        dynamic_gi: DynamicGiQuality::High,
        scene_resolution: SceneResolution::Full,
        antialiasing: Antialiasing::Off,
        atmosphere: false,
        bloom: Bloom::Off,
        shadow_quality: ShadowQuality::Low,
        ambient_occlusion: AmbientOcclusionQuality::High,
        screen_space_reflections: ScreenSpaceReflections::Full,
        ..Default::default()
    }
}

fn matte(rgb: [f32; 3]) -> Material {
    Material {
        base: [rgb[0], rgb[1], rgb[2], 1.],
        metallic: 0.,
        specular: 0.,
        roughness: 1.,
        ..Default::default()
    }
}
fn panel(rgb: [f32; 3]) -> Material {
    Material {
        emissive: rgb,
        ..matte([0.; 3])
    }
}
// Visible cutaway surfaces. The reference chamber must have no extra
// bounce paths, even though the viewer needs to see the sliding panel.
fn lining(rgb: [f32; 3]) -> Material {
    Material {
        emissive: rgb,
        emits_into_gi: false,
        ..matte([0.; 3])
    }
}

pub struct Stage<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub scene: Scene,
    pub view: View,
    pub output: wgpu::TextureView,
    pub settings: Settings,
    pub input: FrameInput,
    pub route: Route,
    pub receiver: InstanceId,
    pub point: Vec3,
    pub mirror: Option<InstanceId>,
    barrier: Option<InstanceId>,
    prop: Option<InstanceId>,
    chunk: Vec<InstanceId>,
    thickness: f32,
    phase: Vec3,
}

fn output(device: &wgpu::Device, size: [u32; 2]) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("lighting replay"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

struct Builder<'a> {
    scene: &'a mut Scene,
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
}
impl Builder<'_> {
    fn slab(
        &mut self,
        center: Vec3,
        size: Vec3,
        material: Material,
        mobility: Mobility,
    ) -> InstanceId {
        let half = size * 0.5;
        let asset = Asset {
            meshes: vec![cuboid(-half, half, 0)],
            materials: vec![material],
            images: vec![],
            rig: Default::default(),
            ignored: vec![],
            lights: Default::default(),
            instanced: vec![],
        };
        let model = self
            .scene
            .add_asset(self.device, self.queue, asset)
            .unwrap()
            .model;
        let mut state = InstanceState::new(model);
        state.pose = Mat4::from_translation(center);
        self.scene
            .add_instance(self.device, self.queue, state, mobility)
            .unwrap()
    }
    fn wall(&mut self, center: Vec3, size: Vec3, material: Material) -> InstanceId {
        self.slab(center, size, material, Mobility::Static)
    }
    fn barrier(&mut self, thickness: f32, mobility: Mobility) -> InstanceId {
        self.slab(
            Vec3::ZERO,
            Vec3::new(thickness, 3.2, 4.2),
            lining([0.12, 0.25, 0.31]),
            mobility,
        )
    }
    fn chunk(&mut self, blue: bool) -> (InstanceId, Vec<InstanceId>) {
        let receiver = self.wall(
            Vec3::new(0., 0., -2.1),
            Vec3::new(16., 4., 0.2),
            matte([ALBEDO; 3]),
        );
        let color = if blue { [1., 3., 8.] } else { LIGHT };
        let mut chunk = vec![
            receiver,
            self.wall(
                Vec3::new(0., 0., 2.6),
                Vec3::new(16., 3., 0.2),
                panel(color),
            ),
            self.wall(
                Vec3::new(0., -1.6, 0.),
                Vec3::new(16., 0.2, 5.),
                matte([0.3; 3]),
            ),
        ];
        for index in -3..=3 {
            chunk.push(self.wall(
                Vec3::new(index as f32 * 2., -1.05, -0.75),
                Vec3::new(0.5, 0.9, 0.5),
                matte([0.32, 0.42, 0.52]),
            ));
        }
        (receiver, chunk)
    }
}

impl<'a> Stage<'a> {
    pub fn new(
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
        renderer: &Renderer,
        route: Route,
        size: [u32; 2],
        settings: Settings,
    ) -> Self {
        let mut scene = Scene::new(device, queue);
        let mut builder = Builder {
            device,
            queue,
            scene: &mut scene,
        };
        let mut input = FrameInput::new(Camera {
            view: Mat4::IDENTITY,
            projection: Mat4::IDENTITY,
            eye: Vec3::ZERO,
        });
        input.backdrop = Backdrop::Color([0.012, 0.019, 0.03]);
        let mut barrier = None;
        let mut prop = None;
        let mut mirror = None;
        let mut chunk = vec![];
        let receiver;
        let mut point = Vec3::ZERO;
        let thickness = 0.12;
        match route {
            Route::Door | Route::Demolition => {
                receiver = builder.wall(
                    Vec3::new(2.6, 0., 0.),
                    Vec3::new(0.2, 3., 4.),
                    matte([ALBEDO; 3]),
                );
                point.x = 2.5;
                builder.wall(
                    Vec3::new(-2.6, 0., 0.),
                    Vec3::new(0.2, 2., 3.2),
                    panel(LIGHT),
                );
                builder.wall(
                    Vec3::new(0., 0., -2.1),
                    Vec3::new(5.4, 3., 0.2),
                    lining([0.025, 0.037, 0.052]),
                );
                for side in [-1., 1.] {
                    builder.wall(
                        Vec3::new(0., side * 1.6, 0.),
                        Vec3::new(5.4, 0.2, 4.),
                        lining([0.063, 0.078, 0.095]),
                    );
                    for index in 1..=4 {
                        builder.wall(
                            Vec3::new(side * index as f32 * 0.5, 0., -1.99),
                            Vec3::new(0.012, 3., 0.01),
                            lining([0.01; 3]),
                        );
                    }
                }
                barrier = Some(builder.barrier(
                    thickness,
                    if route == Route::Door {
                        Mobility::MovingStructure
                    } else {
                        Mobility::Static
                    },
                ));
                if route == Route::Demolition {
                    prop = Some(builder.slab(
                        Vec3::ZERO,
                        PROP_SIZE,
                        matte([0.2, 0.55, 0.7]),
                        Mobility::Moving,
                    ));
                }
            }
            Route::Floors => {
                receiver = builder.wall(
                    Vec3::new(0., -2.6, 0.),
                    Vec3::new(4., 0.2, 4.),
                    matte([ALBEDO; 3]),
                );
                point.y = -2.5;
                builder.wall(
                    Vec3::new(0., 2.6, 0.),
                    Vec3::new(3.2, 0.2, 3.2),
                    panel(LIGHT),
                );
                builder.wall(
                    Vec3::new(0., 0., -2.1),
                    Vec3::new(4., 5.4, 0.2),
                    matte([0.4; 3]),
                );
                barrier = Some(builder.wall(
                    Vec3::ZERO,
                    Vec3::new(4.4, thickness, 4.4),
                    matte([0.48; 3]),
                ));
                for step in 0..8 {
                    let offset = step as f32;
                    builder.wall(
                        Vec3::new(-1.6, -2.35 + 0.3 * offset, 1.55 - 0.4 * offset),
                        Vec3::new(0.7, 0.15, 0.42),
                        matte([0.45, 0.24, 0.12]),
                    );
                }
            }
            Route::Tunnel => {
                receiver = builder.wall(
                    Vec3::new(0., -0.1, 0.),
                    Vec3::new(10., 0.2, 24.),
                    matte([0.45; 3]),
                );
                builder.wall(
                    Vec3::new(0., 3.1, 5.),
                    Vec3::new(8., 0.2, 10.),
                    matte([0.45; 3]),
                );
                for side in [-1., 1.] {
                    builder.wall(
                        Vec3::new(side * 3.1, 1.5, 5.),
                        Vec3::new(0.2, 3., 10.),
                        matte([0.38, 0.45, 0.5]),
                    );
                }
                mirror = Some(builder.wall(
                    Vec3::new(1.6, 0., -2.),
                    Vec3::new(2., 0.04, 12.),
                    Material {
                        metallic: 1.,
                        roughness: 0.08,
                        base: [0.95; 4],
                        ..Default::default()
                    },
                ));
                builder.wall(
                    Vec3::new(1.6, 1., -4.),
                    Vec3::new(1., 2., 0.5),
                    panel([6., 0.4, 0.06]),
                );
                input.directional_lights[0] = Some(DirectionalLight {
                    direction: Vec3::new(0.1, -1., 0.1).normalize(),
                    color: [1., 0.96, 0.86],
                    illuminance: 12.,
                    shadow: Some(DirectionalShadow {
                        distance: 30.,
                        cascades: 2,
                    }),
                    ..Default::default()
                });
                input.exposure.automatic = Some(AutoExposure {
                    correction_max: 2.,
                    // Meter the road as middle grey in daylight.
                    compensation: sgl_3d::CompensationCurve::new(&[[0., 0.18_f32.log2()]]).unwrap(),
                    ..Default::default()
                });
                for z in [1., 4., 7.] {
                    for side in [-1., 1.] {
                        builder.wall(
                            Vec3::new(side * 2.92, 1.5, z),
                            Vec3::new(0.15, 3., 0.25),
                            matte([0.16, 0.22, 0.28]),
                        );
                        builder.wall(
                            Vec3::new(side * 2.83, 1.55, z),
                            Vec3::new(0.04, 2., 0.08),
                            panel([0.15, 0.42, 0.55]),
                        );
                    }
                }
            }
            Route::Streaming => {
                // A newly loaded chunk has no incident light history. A neutral
                // diffuse fill keeps it visible without carrying over old colour.
                input.hemisphere_light = sgl_3d::HemisphereLight {
                    sky_color: [1.; 3],
                    ground_color: [1.; 3],
                    intensity: 1.,
                };
                (receiver, chunk) = builder.chunk(false);
            }
        }
        let view = View::new(
            renderer,
            device,
            queue,
            wgpu::TextureFormat::Rgba8Unorm,
            size,
            1.,
            &settings,
        )
        .unwrap();
        Self {
            device,
            queue,
            scene,
            view,
            output: output(device, size),
            settings,
            input,
            route,
            receiver,
            point,
            mirror,
            barrier,
            prop,
            chunk,
            thickness,
            phase: Vec3::ZERO,
        }
    }

    fn builder(&mut self) -> Builder<'_> {
        Builder {
            device: self.device,
            queue: self.queue,
            scene: &mut self.scene,
        }
    }
    #[cfg(test)]
    pub fn layout(&mut self, thickness: f32, phase: Vec3) {
        let floor = self.barrier.expect("inter-storey floor");
        let mut state = *self.scene.instance(floor).unwrap();
        state.pose = Mat4::from_scale(Vec3::new(1., thickness / self.thickness, 1.));
        self.scene.set_instance(self.queue, floor, state).unwrap();
        self.phase = phase;
    }
    #[cfg(test)]
    pub fn remove_floor(&mut self) {
        self.scene
            .remove_instance(self.barrier.take().unwrap())
            .unwrap();
    }
    #[cfg(test)]
    pub fn resize(&mut self, size: [u32; 2]) {
        self.output = output(self.device, size);
        self.view.resize(self.device, size, 1., &self.settings);
    }
    fn move_to(&mut self, id: InstanceId, position: Vec3) {
        let mut state = *self.scene.instance(id).unwrap();
        state.pose = Mat4::from_translation(position);
        self.scene.set_instance(self.queue, id, state).unwrap();
    }
    pub fn draw(
        &mut self,
        renderer: &mut Renderer,
        frame: u32,
        timing: Option<&GpuTiming>,
    ) -> wgpu::SubmissionIndex {
        let travel = ((frame as f32 - OPEN as f32) / ((CLOSE - OPEN) as f32)).clamp(0., 1.);
        let mut eye = Vec3::new(0., 0., 6.5);
        let mut target = Vec3::ZERO;
        let mut center = self.phase;
        let mut extent = Vec3::new(2.5, 1.5, 2.);
        let mut cut = frame == 0;
        match self.route {
            Route::Door => {
                let slide = frame
                    .saturating_sub(OPEN)
                    .min(CLOSE.saturating_sub(frame))
                    .min(16);
                self.move_to(
                    self.barrier.unwrap(),
                    Vec3::NEG_Z * (4.2 * slide as f32 / 16.),
                );
            }
            Route::Demolition => {
                if frame == OPEN {
                    self.scene
                        .remove_instance(self.barrier.take().unwrap())
                        .unwrap();
                }
                if frame == CLOSE {
                    let thickness = self.thickness;
                    self.barrier = Some(self.builder().barrier(thickness, Mobility::Static));
                }
                self.move_to(
                    self.prop.unwrap(),
                    Vec3::new(0.6 + travel, -1.1, 1.2 - 2.4 * travel),
                );
            }
            Route::Floors => {
                eye = Vec3::new(1.2 * (travel - 0.5), 0., 7.5);
                extent = Vec3::new(2., 2.5, 2.);
            }
            Route::Tunnel => {
                eye = Vec3::new(0., 1.4, 8. - 10. * travel);
                target = eye + Vec3::new(0., -1.4, -3.);
                self.point = target;
                center = target + Vec3::Y;
                extent = Vec3::new(2., 1.5, 3.);
            }
            Route::Streaming => {
                if frame == CLOSE {
                    for id in self.chunk.drain(..) {
                        self.scene.remove_instance(id).unwrap();
                    }
                    self.scene
                        .move_origin(self.device, self.queue, Vec3::X * 32768.)
                        .unwrap();
                    (self.receiver, self.chunk) = self.builder().chunk(true);
                    cut = true;
                }
                let pan = if frame < CLOSE {
                    travel
                } else {
                    (frame - CLOSE) as f32 / (FRAMES - CLOSE) as f32
                };
                let x = 8. * pan - 4.;
                eye = Vec3::new(x, 0., 1.8);
                target = Vec3::new(x, 0., -2.);
                self.point = target;
                center = Vec3::X * x;
                extent = Vec3::new(2., 1.5, 2.);
            }
        }
        let coarse = DynamicGiVolume::covering(center, extent, 1.).unwrap();
        let fine = DynamicGiVolume::covering(center, extent * 0.5, 0.5).unwrap();
        let grids = [fine, coarse];
        let start = usize::from(matches!(self.route, Route::Door | Route::Demolition));
        self.scene
            .set_dynamic_gi_volumes(self.device, &grids[start..])
            .unwrap();
        let texture = self.output.texture();
        self.input.camera = Camera {
            eye,
            view: camera::rh::view::look_at_mat4(eye, target, Vec3::Y),
            projection: sgl_3d::perspective(
                55f32.to_radians(),
                texture.width() as f32 / texture.height() as f32,
                0.05,
            ),
        };
        self.input.elapsed_seconds = frame as f64 / 60.;
        self.input.frame_time_ms = 1000. / 60.;
        self.input.camera_cut = cut;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        renderer.render(
            self.device,
            self.queue,
            &mut encoder,
            &mut self.scene,
            &mut [ViewFrame {
                view: &mut self.view,
                input: &self.input,
                settings: &self.settings,
                output: ViewOutput::Texture(&self.output),
                timing,
            }],
        );
        let submission = self.queue.submit([encoder.finish()]);
        renderer.finish_frame(&mut self.scene);
        submission
    }
}
