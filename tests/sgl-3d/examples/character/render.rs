//! Normal SGL3D deformation. Rendering only reads completed simulation poses.
use super::{
    asset, court,
    kaze::{DT, Result},
    player::{Input, Player},
};
use sgl_3d::{
    animation::{MotionRoot, Pose},
    deformation::JointMatrices,
    glam::{Mat4, Vec3},
    settings::*,
    *,
};

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl Gpu {
    pub fn new(
        instance: &wgpu::Instance,
        surface: Option<&wgpu::Surface>,
    ) -> Result<(Self, wgpu::Adapter)> {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            compatible_surface: surface,
            ..Default::default()
        }))?;
        let descriptor =
            graphics_device::device_descriptor(&adapter, wgpu::ExperimentalFeatures::disabled());
        let (device, queue) = pollster::block_on(adapter.request_device(&descriptor))?;
        Ok((Self { device, queue }, adapter))
    }
}

pub struct Stage {
    pub gpu: Gpu,
    pub player: Player,
    scene: Scene,
    hero: InstanceId,
    renderer: Renderer,
    view: View,
    settings: Settings,
    clouds: SkyLayer,
    matrices: Vec<Mat4>,
    joints: JointMatrices,
    previous: Pose,
    prev_root: MotionRoot,
    prev_camera: Vec3,
    display: Pose,
}

fn copy(to: &mut Pose, from: &Pose) {
    to.nodes.copy_from_slice(&from.nodes);
    to.morph_weights.copy_from_slice(&from.morph_weights);
}

impl Stage {
    pub fn new(
        gpu: Gpu,
        size: [u32; 2],
        surface: Option<(&wgpu::SurfaceConfiguration, &wgpu::SurfaceCapabilities)>,
        replay: bool,
    ) -> Result<Self> {
        let mut scene = Scene::new(&gpu.device, &gpu.queue);
        let mut data = asset::load(&asset("kaze.glb"))?;
        let player = Player::new(std::mem::take(&mut data.rig), replay)?;
        let hero = court::add_hero(&gpu, &mut scene, data)?;
        court::build(&gpu, &mut scene)?;
        let sky = scene.add_sky_layer(concat!(
            include_str!("noise.wgsl"),
            include_str!("sky_clouds.wgsl")
        ))?;
        let clouds = scene.sky_layer(sky, bytemuck::bytes_of(&[1f32]))?;
        let settings = Settings {
            scene_resolution: SceneResolution::FullHd,
            antialiasing: Antialiasing::Taa,
            tone_mapping: ToneMapping::KhronosPbrNeutral,
            screen_space_reflections: ScreenSpaceReflections::Off,
            contact_shadows: ContactShadows::Short,
            ..Default::default()
        };
        let renderer = Renderer::new(&gpu.device);
        let view = if let Some((config, caps)) = surface {
            View::new_surface(
                &renderer,
                &gpu.device,
                &gpu.queue,
                config,
                caps,
                1.,
                &settings,
            )?
        } else {
            View::new(
                &renderer,
                &gpu.device,
                &gpu.queue,
                wgpu::TextureFormat::Rgba8Unorm,
                size,
                1.,
                &settings,
            )?
        };
        let previous = Pose::rest(&player.rig);
        Ok(Self {
            gpu,
            scene,
            hero,
            renderer,
            view,
            settings,
            clouds,
            matrices: Vec::new(),
            joints: JointMatrices::default(),
            display: previous.clone(),
            previous,
            prev_root: player.root,
            prev_camera: player.camera,
            player,
        })
    }

    pub fn advance(&mut self, input: Input) -> Result<()> {
        copy(&mut self.previous, self.player.animator.pose());
        self.prev_root = self.player.root;
        self.prev_camera = self.player.camera;
        self.player.step(input)?;
        Ok(())
    }

    pub fn draw(
        &mut self,
        view: &wgpu::TextureView,
        size: [u32; 2],
        fraction: f32,
        offset: Vec3,
        dt: f32,
    ) -> Result<()> {
        let Gpu { device, queue } = &self.gpu;
        let player = &self.player;
        let mut root = player.root;
        let mut follow = player.camera;
        let pose = if fraction < 1. && player.tick > 1 {
            copy(&mut self.display, &self.previous);
            self.display.blend(player.animator.pose(), fraction);
            root.pos = self.prev_root.pos.lerp(root.pos, fraction);
            root.yaw = self.prev_root.yaw + (root.yaw - self.prev_root.yaw) * fraction;
            follow = self.prev_camera.lerp(follow, fraction);
            &self.display
        } else {
            player.animator.pose()
        };

        pose.local_matrices(&mut self.matrices);
        player
            .rig
            .joint_matrices(&self.matrices, &mut self.joints)?;
        self.scene.set_instance(
            queue,
            self.hero,
            InstanceState {
                pose: Mat4::from_rotation_translation(root.rotation(), root.pos),
                ..*self.scene.instance(self.hero)?
            },
        )?;
        self.scene.set_instance_deformation(
            queue,
            self.hero,
            self.joints.matrices(),
            &pose.morph_weights,
        )?;
        let target = follow + Vec3::Y * 0.92;
        let eye = target + offset;
        let mut input = FrameInput::new(Camera {
            eye,
            view: glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y),
            projection: perspective(0.77, size[0] as f32 / size[1] as f32, 0.035),
        });
        input.elapsed_seconds = ((player.tick.saturating_sub(2) as f32
            + if player.tick <= 1 { 0. } else { fraction })
            * DT)
            .into();
        input.frame_time_ms = dt * 1000.;
        input.camera_cut = player.tick == 1;
        input.atmosphere = true;
        input.environment = FrameEnvironment::Sky(Sky {
            layer: Some(self.clouds),
            ground_height: -8.,
            aerial_perspective: 0.28,
            sun_disc: 0.,
            ..Default::default()
        });
        input.directional_lights[0] = Some(DirectionalLight {
            direction: -Vec3::new(0.62, 0.81, 0.43),
            illuminance: 3.85,
            color: [1., 0.88, 0.68],
            shadow: Some(DirectionalShadow {
                distance: 42.,
                cascades: 3,
            }),
            ..Default::default()
        });
        input.hemisphere_light = HemisphereLight {
            sky_color: [0.53, 0.74, 1.],
            ground_color: [0.36, 0.46, 0.32],
            intensity: 0.63,
        };
        input.diffuse_environment.intensity = 0.38;
        input.reflection_environment.intensity = 0.32;
        input.bloom.intensity = 0.085;
        input.ambient_occlusion_radius = 0.54;
        self.view.resize(device, size, 1., &self.settings);
        let mut encoder = device.create_command_encoder(&Default::default());
        self.renderer.render(
            device,
            queue,
            &mut encoder,
            &mut self.scene,
            &mut [ViewFrame {
                view: &mut self.view,
                input: &input,
                settings: &self.settings,
                output: ViewOutput::Texture(view),
                timing: None,
            }],
        );
        queue.submit([encoder.finish()]);
        self.renderer.finish_frame(&mut self.scene);
        Ok(())
    }
}
