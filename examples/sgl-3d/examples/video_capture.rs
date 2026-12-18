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
//! - `--samples N` (default 4) integrates a half-frame shutter per output
//! - `--aperture R` samples a circular lens of radius R metres focused on the actor
//! - `--quality low|standard|high|lossless` (default `standard`)
//! - `--audio path.wav` adds a soundtrack at frame zero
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
        Aperture, Backdrop, Camera, CaptureRequest, CaptureSession, DirectionalLight,
        DirectionalShadow, FrameInput, HemisphereLight, InstanceState, Mobility, Scene,
        perspective, timing::GpuTiming,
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
        pub samples: std::num::NonZeroU16,
        pub aperture: Option<f32>,
        pub quality: VideoQuality,
        pub audio: Option<PathBuf>,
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
                samples: 4.try_into().unwrap(),
                aperture: None,
                quality: VideoQuality::Standard,
                audio: None,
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
                    "--samples" => {
                        options.samples =
                            args.next().ok_or("--samples requires a count")?.parse()?
                    }
                    "--aperture" => {
                        let radius: f32 =
                            args.next().ok_or("--aperture requires a radius")?.parse()?;
                        if !(radius.is_finite() && radius > 0.) {
                            return Err("expected a positive lens radius".into());
                        }
                        options.aperture = Some(radius);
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
                    "--audio" => {
                        options.audio = Some(PathBuf::from(
                            args.next().ok_or("--audio requires a WAV path")?,
                        ));
                    }
                    "--output" => {
                        options.output =
                            PathBuf::from(args.next().ok_or("--output requires a path")?);
                    }
                    "--direct" => options.direct = true,
                    "--help" | "-h" => {
                        println!(
                            "video_capture [--size WxH] [--frames N] [--fps N] [--samples N] [--aperture R] [--quality low|standard|high|lossless] [--audio path.wav] [--output path.mp4] [--direct]"
                        );
                        std::process::exit(0);
                    }
                    other => return Err(format!("unknown argument {other}").into()),
                }
            }
            if options.fps == 0 {
                return Err("--fps must be positive".into());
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

    fn p95(values: &[f64]) -> f64 {
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        sorted[(sorted.len() * 95).div_ceil(100) - 1]
    }

    pub fn run(options: Options) -> Result<(), Box<dyn Error>> {
        let replay_bytes = record_demo_session(options.frames, options.fps)?;
        let recording = Recording::<i8>::from_bytes(&replay_bytes)?;
        let mut replayer = Replayer::new(recording, REPLAY_VERSION)?;

        let gpu = Gpu::headless_with(|adapter| {
            let mut descriptor = sgl_3d::graphics_device::device_descriptor(
                adapter,
                wgpu::ExperimentalFeatures::disabled(),
            );
            descriptor.required_features |= adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
            descriptor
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
        let mut capture =
            CaptureSession::new(device, queue, scene, output_format, size, &settings)?;
        let mut timing = GpuTiming::new(device, queue);
        let mut passes = std::collections::BTreeMap::<_, Vec<f64>>::new();
        let mut spans = Vec::new();
        let mut collect = |timing: &mut GpuTiming| {
            for frame in timing.begin_frame(device, queue) {
                spans.push(frame.total_ms);
                for pass in frame.passes {
                    passes.entry(pass.name).or_default().push(pass.ms);
                }
            }
        };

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

        let shot = |frame: u64| CaptureRequest {
            shutter: Some(std::time::Duration::from_secs_f64(
                0.5 / f64::from(options.fps),
            )),
            aperture: options.aperture.map(|radius| Aperture {
                radius,
                focus_distance: eye.distance(Vec3::new(0., 0.75, 0.)),
            }),
            ..CaptureRequest::still(
                frame,
                frame as f64 / f64::from(options.fps),
                options.samples,
            )
        };
        let t_compile = Instant::now();
        // Plan the same scene passes and the final resolve before frame 0.
        loop {
            let output_ref = direct_view.as_ref().unwrap_or_else(|| canvas.scene_view());
            let compilation = capture.compile(shot(0), frame_input, output_ref);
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

        let compile_ms = t_compile.elapsed().as_secs_f64() * 1000.;
        let mut assets = Assets::new();
        let white = canvas.white_texture(&gpu, &mut assets);
        let mut draw_list = DrawList::new();

        let mut video_config =
            VideoConfig::new(options.width, options.height, options.fps, &options.output);
        video_config.quality = options.quality;
        let mut writer = match &options.audio {
            Some(wav) => VideoWriter::open_with_audio(video_config, wav)?,
            None => VideoWriter::open(video_config)?,
        };

        let mut clock = FixedClock::with_hz(options.fps as f32);
        let mut sim = DemoSim::new(replayer.header().seed);

        let mut render_ms = Vec::with_capacity(options.frames as usize);
        let mut read_ms = Vec::with_capacity(options.frames as usize);
        let mut encode_ms = Vec::with_capacity(options.frames as usize);

        while !replayer.is_finished() {
            // Deterministic fixed-rate capture: exactly one fixed step per video frame.
            let (start_x, start_yaw) = (sim.x, sim.yaw);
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
            let request = shot(current_step);
            let output_ref = direct_view.as_ref().unwrap_or_else(|| canvas.scene_view());
            if let Some(timing) = &mut timing {
                collect(timing);
            }
            // Interpolate two fixed states. Neither the simulation nor the
            // video writer advances for a shutter sample.
            pollster::block_on(capture.capture(
                request,
                output_ref,
                timing.as_ref(),
                |scene, sample| {
                    let t = ((sample.seconds - request.seconds) * f64::from(options.fps)) as f32;
                    let x = start_x + (sim.x - start_x) * t;
                    let yaw = start_yaw + (sim.yaw - start_yaw) * t;
                    actor_state.pose =
                        Mat4::from_translation(Vec3::new(x, 0.75, 0.)) * Mat4::from_rotation_y(yaw);
                    scene.set_instance(queue, actor, actor_state)?;
                    Ok::<_, sgl_3d::SceneError>(frame_input)
                },
            ))?;
            if let Some(timing) = &mut timing {
                timing.submitted(queue);
            }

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

        // Drain the last reports even for a single still. One poll completes
        // submissions for query resolution, the next completes mapping.
        if let Some(timing) = &mut timing {
            for _ in 0..2 {
                device.poll(wgpu::PollType::wait_indefinitely())?;
                collect(timing);
            }
        }
        let finished: Vec<_> = render_ms.iter().zip(&read_ms).map(|(a, b)| a + b).collect();
        let first = finished[0];
        println!(
            "  {} samples, render through readback: first {first:.2} ms, median {:.2} ms, p95 {:.2} ms",
            options.samples,
            median(&finished),
            p95(&finished)
        );
        println!(
            "  compilation {compile_ms:.2} ms, render submission including waits median {:.2} ms, p95 {:.2} ms",
            median(&render_ms),
            p95(&render_ms)
        );
        if let Some(resolves) = passes.remove("capture resolve") {
            println!(
                "  GPU span median {:.3} ms, p95 {:.3} ms, resolve median {:.3} ms, p95 {:.3} ms ({} reports)",
                median(&spans),
                p95(&spans),
                median(&resolves),
                p95(&resolves),
                resolves.len()
            );
            for (name, times) in passes {
                println!(
                    "  GPU {name} (final sample) median {:.3} ms, p95 {:.3} ms",
                    median(&times),
                    p95(&times)
                );
            }
        } else {
            println!("  GPU resolve timing unavailable");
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
