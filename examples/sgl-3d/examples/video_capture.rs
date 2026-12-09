//! Deterministic offline fixed-rate video capture combining `sgl-core::replay`,
//! `sgl-3d`, `sgl-2d`, and `sgl-capture`.
//!
//! Run with:
//! `cargo run --release -p sgl-3d-examples --example video_capture -- --size 1920x1080 --frames 30 --output target/capture.mp4`
//!
//! Options:
//! - `--size WxH` (default `640x360`, even dimensions >= 2)
//! - `--frames N` (default `60`)
//! - `--fps N` (default `60`)
//! - `--quality low|standard|high|lossless` (default `standard`)
//! - `--output path.mp4` (default `target/video_capture.mp4`)
//! - `--direct` renders straight to an `sgl-3d` output texture and reads back
//!   with `sgl_3d::read_output_texture` instead of composing an `sgl-2d` HUD.

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use sgl_2d::assets::Assets;
    use sgl_2d::canvas::{DrawList, Gpu, LightingSpace, Overlay, Rect, blit::SCENE_FORMAT};
    use sgl_3d::asset::{Asset, CpuMesh, Material, Vertex};
    use sgl_3d::glam::{Mat4, Vec3, camera};
    use sgl_3d::settings::{RenderPreset, Settings};
    use sgl_3d::{
        Backdrop, Camera, DirectionalLight, DirectionalShadow, FrameInput, HemisphereLight,
        InstanceState, Mobility, Renderer, Scene, View, ViewFrame, ViewOutput, perspective,
    };
    use sgl_capture::{VideoConfig, VideoQuality, VideoWriter};
    use sgl_core::replay::{Recorder, Recording, Replayer};
    use sgl_core::time::FixedClock;
    use sgl_core::{Digest, SplitMix64, StateHasher};
    use std::error::Error;
    use std::path::PathBuf;
    use std::time::Instant;

    pub struct Options {
        pub width: u32,
        pub height: u32,
        pub frames: u32,
        pub fps: u32,
        pub quality: VideoQuality,
        pub output: PathBuf,
        pub direct: bool,
    }

    impl Options {
        pub fn parse() -> Result<Self, Box<dyn Error>> {
            let mut options = Self {
                width: 640,
                height: 360,
                frames: 60,
                fps: 60,
                quality: VideoQuality::Standard,
                output: PathBuf::from("target/video_capture.mp4"),
                direct: false,
            };
            let mut args = std::env::args().skip(1);
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--size" => {
                        let raw = args.next().ok_or("--size requires WxH")?;
                        let (w, h) = raw
                            .split_once('x')
                            .or_else(|| raw.split_once('X'))
                            .ok_or("--size must be formatted as WxH")?;
                        options.width = w.parse()?;
                        options.height = h.parse()?;
                    }
                    "--frames" => {
                        options.frames = args.next().ok_or("--frames requires a count")?.parse()?;
                    }
                    "--fps" => {
                        options.fps = args.next().ok_or("--fps requires a rate")?.parse()?;
                    }
                    "--quality" => {
                        let raw = args.next().ok_or("--quality requires a tier")?;
                        options.quality = match raw.to_ascii_lowercase().as_str() {
                            "low" => VideoQuality::Low,
                            "standard" => VideoQuality::Standard,
                            "high" => VideoQuality::High,
                            "lossless" => VideoQuality::Lossless,
                            _ => return Err(format!("unknown quality tier {raw}").into()),
                        };
                    }
                    "--output" => {
                        options.output =
                            PathBuf::from(args.next().ok_or("--output requires a path")?);
                    }
                    "--direct" => options.direct = true,
                    "--help" | "-h" => {
                        println!(
                            "video_capture [--size WxH] [--frames N] [--fps N] [--quality low|standard|high|lossless] [--output path.mp4] [--direct]"
                        );
                        std::process::exit(0);
                    }
                    other => return Err(format!("unknown argument {other}").into()),
                }
            }
            if options.frames == 0 {
                return Err("--frames must be at least 1".into());
            }
            Ok(options)
        }
    }

    const REPLAY_VERSION: &str = "video-capture-demo-v1";

    struct DemoSim {
        x: f32,
        yaw: f32,
        rng: SplitMix64,
    }

    impl DemoSim {
        fn new(seed: u64) -> Self {
            Self {
                x: -1.8,
                yaw: 0.0,
                rng: SplitMix64::new(seed),
            }
        }

        fn step(&mut self, steer: i8, dt: f32) {
            let jitter = ((self.rng.next_u64() & 0xff) as f32 / 255.0 - 0.5) * 0.02;
            self.x += (f32::from(steer) * 0.9 + jitter) * dt;
            self.yaw += 1.2 * dt;
        }

        fn digest(&self) -> Digest {
            let mut h = StateHasher::new();
            h.u32(self.x.to_bits());
            h.u32(self.yaw.to_bits());
            h.finish()
        }
    }

    fn record_demo_session(frames: u32, fps: u32) -> Result<Vec<u8>, Box<dyn Error>> {
        let seed = 0x561d_e0c0_0000_0001;
        let clock = FixedClock::with_hz(fps as f32);
        let dt = clock.fixed_dt();
        let mut recorder = Recorder::new(REPLAY_VERSION, fps, seed)?;
        let mut sim = DemoSim::new(seed);
        for frame in 0..frames {
            let steer = if (frame / 15) % 2 == 0 { 2i8 } else { -1i8 };
            let step = recorder.push_step(steer);
            sim.step(steer, dt);
            if frame % 10 == 9 || frame + 1 == frames {
                recorder.record_digest(step, sim.digest())?;
            }
        }
        Ok(recorder.finish().to_bytes()?)
    }

    fn cuboid(center: Vec3, size: Vec3, material: usize) -> CpuMesh {
        let half = size * 0.5;
        let mut mesh = CpuMesh {
            vertices: Vec::new(),
            indices: Vec::new(),
            material,
            deformation: Default::default(),
        };
        for (normal, u, v) in [
            (Vec3::X, -Vec3::Z, Vec3::Y),
            (-Vec3::X, Vec3::Z, Vec3::Y),
            (Vec3::Y, Vec3::X, -Vec3::Z),
            (-Vec3::Y, Vec3::X, Vec3::Z),
            (Vec3::Z, Vec3::X, Vec3::Y),
            (-Vec3::Z, -Vec3::X, Vec3::Y),
        ] {
            let start = mesh.vertices.len() as u32;
            for [s, t] in [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]] {
                mesh.vertices.push(Vertex {
                    uv1: [0.0; 2],
                    tangent: [u.x, u.y, u.z, 1.],
                    lightmap_bounds: [0., 0., 1., 1.],
                    lightmap_uv: [0.; 2],
                    position: (center + (normal + u * s + v * t) * half).to_array(),
                    normal: normal.to_array(),
                    uv: [(s + 1.) * 0.5, (t + 1.) * 0.5],
                    color: [1.; 4],
                });
            }
            mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| start + i));
        }
        mesh
    }

    fn median(values: &[f64]) -> f64 {
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        let mid = sorted.len() / 2;
        if sorted.len() % 2 == 1 {
            sorted[mid]
        } else {
            0.5 * (sorted[mid - 1] + sorted[mid])
        }
    }

    pub fn run(options: Options) -> Result<(), Box<dyn Error>> {
        let replay_bytes = record_demo_session(options.frames, options.fps)?;
        let recording = Recording::<i8>::from_bytes(&replay_bytes)?;
        let mut replayer = Replayer::new(recording, REPLAY_VERSION)?;

        let gpu = Gpu::headless_with(|adapter| wgpu::DeviceDescriptor {
            required_features: sgl_3d::graphics_device::features(adapter),
            required_limits: sgl_3d::graphics_device::limits(adapter),
            ..Default::default()
        })?;
        let (device, queue) = (&gpu.device, &gpu.queue);

        let size = [options.width, options.height];
        let mut canvas = sgl_2d::canvas::Renderer::headless(
            &gpu,
            options.width,
            options.height,
            [0.0; 3],
            LightingSpace::Gamma,
        );
        let direct_texture = if options.direct {
            Some(device.create_texture(&wgpu::TextureDescriptor {
                label: Some("video capture output"),
                size: wgpu::Extent3d {
                    width: options.width,
                    height: options.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            }))
        } else {
            None
        };
        let direct_view = direct_texture
            .as_ref()
            .map(|texture| texture.create_view(&Default::default()));

        let world_asset = Asset {
            meshes: vec![cuboid(Vec3::new(0., -0.25, 0.), Vec3::new(12., 0.5, 8.), 0)],
            materials: vec![Material {
                name: "floor".into(),
                base: [0.16, 0.2, 0.24, 1.],
                roughness: 0.55,
                metallic: 0.05,
                ..Default::default()
            }],
            images: Vec::new(),
            rig: Default::default(),
            ignored: Vec::new(),
            lights: Default::default(),
            instanced: Vec::new(),
        };
        let cube_asset = Asset {
            meshes: vec![cuboid(Vec3::ZERO, Vec3::splat(1.4), 0)],
            materials: vec![Material {
                name: "actor".into(),
                base: [0.85, 0.28, 0.12, 1.],
                roughness: 0.3,
                metallic: 0.2,
                ..Default::default()
            }],
            images: Vec::new(),
            rig: Default::default(),
            ignored: Vec::new(),
            lights: Default::default(),
            instanced: Vec::new(),
        };

        let mut scene = Scene::new(device, queue);
        let floor_model = scene.add_asset(device, queue, world_asset)?.model;
        scene.add_instance(
            device,
            queue,
            InstanceState::new(floor_model),
            Mobility::Static,
        )?;
        let actor_model = scene.add_asset(device, queue, cube_asset)?.model;
        let mut actor_state = InstanceState::new(actor_model);
        let actor = scene.add_instance(device, queue, actor_state, Mobility::Moving)?;

        let settings = Settings {
            preset: RenderPreset::Low,
            ..Settings::default()
        };
        let output_format = if options.direct {
            wgpu::TextureFormat::Rgba8Unorm
        } else {
            SCENE_FORMAT
        };
        let mut renderer = Renderer::new(device);
        let mut view = View::new(&renderer, device, queue, output_format, size, 1., &settings)?;

        let eye = Vec3::new(0., 3.5, 7.5);
        let mut frame_input = FrameInput::new(Camera {
            view: camera::rh::view::look_at_mat4(eye, Vec3::new(0., 0.7, 0.), Vec3::Y),
            projection: perspective(
                48f32.to_radians(),
                options.width as f32 / options.height as f32,
                0.1,
            ),
            eye,
        });
        frame_input.backdrop = Backdrop::Color([0.08, 0.11, 0.18]);
        frame_input.hemisphere_light = HemisphereLight {
            sky_color: [0.3, 0.4, 0.6],
            ground_color: [0.08, 0.06, 0.05],
            intensity: 0.35,
        };
        frame_input.directional_lights[0] = Some(DirectionalLight {
            direction: Vec3::new(0.45, -1.0, -0.4),
            color: [1.0, 0.92, 0.82],
            illuminance: 3.2,
            shadow: Some(DirectionalShadow {
                distance: 18.,
                cascades: 2,
            }),
            ..Default::default()
        });

        // Compile every pipeline ahead of frame 0 so frame 0 has no compile stall.
        loop {
            let output_ref = direct_view.as_ref().unwrap_or_else(|| canvas.scene_view());
            let compilation = renderer.compile(
                device,
                queue,
                &mut scene,
                &mut [ViewFrame {
                    view: &mut view,
                    input: &frame_input,
                    settings: &settings,
                    output: ViewOutput::Texture(output_ref),
                    timing: None,
                }],
            );
            if let Some(error) = compilation.errors.first() {
                return Err(error.to_string().into());
            }
            if compilation.ready() {
                break;
            }
            for job in compilation.jobs {
                job.run();
            }
        }

        let mut assets = Assets::new();
        let white = canvas.white_texture(&gpu, &mut assets);
        let mut draw_list = DrawList::new();

        let mut video_config =
            VideoConfig::new(options.width, options.height, options.fps, &options.output);
        video_config.quality = options.quality;
        let mut writer = VideoWriter::open(video_config)?;

        let mut clock = FixedClock::with_hz(options.fps as f32);
        let mut sim = DemoSim::new(replayer.header().seed);

        let mut render_ms = Vec::with_capacity(options.frames as usize);
        let mut read_ms = Vec::with_capacity(options.frames as usize);
        let mut encode_ms = Vec::with_capacity(options.frames as usize);

        while !replayer.is_finished() {
            // Deterministic fixed-rate capture: exactly one fixed step per video frame.
            clock.begin_frame(clock.fixed_step());
            let mut current_step = 0u64;
            while clock.step() {
                if let Some((step, &steer)) = replayer.next_step() {
                    current_step = step;
                    sim.step(steer, clock.fixed_dt());
                    replayer.verify_digest(step, sim.digest())?;
                }
            }
            clock.finish();

            let t_render = Instant::now();
            actor_state.pose = Mat4::from_translation(Vec3::new(sim.x, 0.75, 0.0))
                * Mat4::from_rotation_y(sim.yaw);
            scene.set_instance(queue, actor, actor_state)?;
            frame_input.elapsed_seconds = current_step as f64 / f64::from(options.fps);
            frame_input.camera_cut = current_step == 0;

            let mut encoder = device.create_command_encoder(&Default::default());
            let output_ref = direct_view.as_ref().unwrap_or_else(|| canvas.scene_view());
            renderer.render(
                device,
                queue,
                &mut encoder,
                &mut scene,
                &mut [ViewFrame {
                    view: &mut view,
                    input: &frame_input,
                    settings: &settings,
                    output: ViewOutput::Texture(output_ref),
                    timing: None,
                }],
            );
            queue.submit([encoder.finish()]);
            renderer.finish_frame(&mut scene);

            if !options.direct {
                draw_list.clear();
                let progress = (current_step as f32 + 1.0) / options.frames as f32;
                let bar_w = (options.width as f32 * 0.8).max(16.0);
                let bar_h = (options.height as f32 * 0.03).clamp(6.0, 24.0);
                let x = (options.width as f32 - bar_w) * 0.5;
                let y = options.height as f32 - bar_h * 2.0;
                Overlay {
                    color: [0.08, 0.08, 0.12, 0.85],
                    ..Overlay::new(white)
                }
                .fill_rect(&mut draw_list.screen, Rect::new(x, y, bar_w, bar_h));
                Overlay {
                    color: [0.2, 0.9, 0.45, 1.0],
                    ..Overlay::new(white)
                }
                .fill_rect(
                    &mut draw_list.screen,
                    Rect::new(x, y, bar_w * progress, bar_h),
                );
                canvas.render_screen(&gpu, &mut draw_list);
            }
            render_ms.push(t_render.elapsed().as_secs_f64() * 1000.0);

            let t_read = Instant::now();
            let rgba8 = if let Some(texture) = direct_texture.as_ref() {
                sgl_3d::read_output_texture(device, queue, texture)?.rgba8
            } else {
                canvas.read_scene(&gpu)?
            };
            read_ms.push(t_read.elapsed().as_secs_f64() * 1000.0);

            let t_encode = Instant::now();
            writer.write_frame(&rgba8)?;
            encode_ms.push(t_encode.elapsed().as_secs_f64() * 1000.0);
        }

        let t_finish = Instant::now();
        let written = writer.finish()?;
        let finish_ms = t_finish.elapsed().as_secs_f64() * 1000.0;

        let mean = |xs: &[f64]| xs.iter().sum::<f64>() / xs.len() as f64;
        let read_plus_encode: Vec<f64> =
            read_ms.iter().zip(&encode_ms).map(|(r, e)| r + e).collect();
        println!(
            "Captured {written} frames ({}x{} @ {} fps, {:?}, direct={}) -> {}",
            options.width,
            options.height,
            options.fps,
            options.quality,
            options.direct,
            options.output.display()
        );
        println!(
            "  render: median {:.2} ms, mean {:.2} ms | readback: median {:.2} ms, mean {:.2} ms | encode: median {:.2} ms, mean {:.2} ms | read+encode: median {:.2} ms, mean {:.2} ms | finish: {:.2} ms",
            median(&render_ms),
            mean(&render_ms),
            median(&read_ms),
            mean(&read_ms),
            median(&encode_ms),
            mean(&encode_ms),
            median(&read_plus_encode),
            mean(&read_plus_encode),
            finish_ms
        );
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    native::run(native::Options::parse()?)
}
