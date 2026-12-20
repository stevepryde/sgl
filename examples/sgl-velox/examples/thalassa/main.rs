// SPDX-License-Identifier: MIT OR Apache-2.0
// Scene adaptation from sgl-tech Thalassa, MIT, Copyright (c) 2026 Steve Pryde.
// See ../../LICENSE-Thalassa for terms.
//! Offscreen Thalassa tour, still capture, film encoder and benchmark host
//! driven through `sgl-velox`.

#[cfg(not(target_arch = "wasm32"))]
mod assets;
#[cfg(not(target_arch = "wasm32"))]
mod camera;
#[cfg(not(target_arch = "wasm32"))]
mod math;
#[cfg(not(target_arch = "wasm32"))]
mod spray;
#[cfg(not(target_arch = "wasm32"))]
mod world;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    native::run()
}

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use crate::{
        assets,
        camera::{self, DURATION},
        math::{Quat, Vec3},
        spray, world,
    };
    use sgl_velox::{
        Batch, Camera, Emitter, FrameInput, Reflection, Renderer, Scene, Settings, SpotLight,
        Sprite, Sun, Water,
    };
    use std::{
        error::Error,
        fs::{self, File},
        io::{BufWriter, Write},
        path::{Path, PathBuf},
        process::{Command, Stdio},
        sync::{Arc, Mutex},
        time::{Instant, SystemTime, UNIX_EPOCH},
    };

    const DEFAULT_ASSETS: &str = "target/thalassa/assets/thalassa";
    const FFMPEG: &str = "ffmpeg";
    const TIMES: [f32; 6] = [0.0, 12.0, 19.0, 24.5, 28.5, 43.0];
    const STYLE_WGSL: &str = include_str!("style.wgsl");
    const OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
    const FILM_FRAMES: u32 = 1440;
    const BENCH_SIZES: [(u32, u32); 2] = [(1920, 1080), (1280, 720)];

    struct Options {
        assets: PathBuf,
        out: PathBuf,
        width: u32,
        height: u32,
        still_times: Vec<f32>,
        compare: bool,
        film: bool,
        bench: bool,
    }

    impl Options {
        fn parse() -> Result<Self, Box<dyn Error>> {
            let mut assets_dir = PathBuf::from(DEFAULT_ASSETS);
            let mut out = PathBuf::from(format!(
                "target/runs/thalassa_velox_{}",
                SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis()
            ));
            let (mut width, mut height) = (1920u32, 1080u32);
            let mut still_times = Vec::new();
            let (mut compare, mut film, mut bench) = (false, false, false);
            let mut args = std::env::args().skip(1);
            while let Some(arg) = args.next() {
                let mut next_value = |flag: &str| {
                    args.next()
                        .ok_or_else(|| format!("Missing argument for {flag}"))
                };
                match arg.as_str() {
                    "--assets" => assets_dir = next_value("--assets")?.into(),
                    "--out" => out = next_value("--out")?.into(),
                    "--width" => width = next_value("--width")?.parse()?,
                    "--height" => height = next_value("--height")?.parse()?,
                    "--stills" => {
                        still_times.extend(TIMES);
                        compare = true;
                    }
                    "--still" => still_times.push(next_value("--still")?.parse()?),
                    "--film" => film = true,
                    "--bench" => bench = true,
                    _ => return Err(format!("Unknown argument {arg}").into()),
                }
            }
            if still_times.is_empty() && !film && !bench {
                return Err("Choose --stills, --still SECONDS, --film or --bench".into());
            }
            if width == 0
                || height == 0
                || (film && (!width.is_multiple_of(2) || !height.is_multiple_of(2)))
                || still_times.iter().any(|t| !(0.0..=DURATION).contains(t))
            {
                return Err(
                    "Expected positive sizes, even dimensions for --film, and 0..=48 seconds"
                        .into(),
                );
            }
            Ok(Self {
                assets: assets_dir,
                out,
                width,
                height,
                still_times,
                compare,
                film,
                bench,
            })
        }
    }

    struct TimingQueries {
        query_set: wgpu::QuerySet,
        resolve: wgpu::Buffer,
    }

    struct FrameTiming {
        wall_ms: f64,
        gpu_ms: Option<f64>,
    }

    struct TargetResources {
        texture: wgpu::Texture,
        view: wgpu::TextureView,
        read_buffer: wgpu::Buffer,
        read_size: u64,
        stride: u32,
    }

    impl TargetResources {
        fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("thalassa_output"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: OUTPUT_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let stride = (width * 4).next_multiple_of(256);
            let read_size = 256 + u64::from(stride) * u64::from(height);
            let read_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("thalassa_readback"),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                size: read_size,
                mapped_at_creation: false,
            });
            Self {
                texture,
                view,
                read_buffer,
                read_size,
                stride,
            }
        }
    }

    struct Host {
        device: wgpu::Device,
        queue: wgpu::Queue,
        renderer: Renderer,
        width: u32,
        height: u32,
        target: TargetResources,
        timing: Option<TimingQueries>,
        sprites: Vec<Sprite>,
        pixels: Vec<u8>,
        map_state: Arc<Mutex<Option<Result<(), wgpu::BufferAsyncError>>>>,
    }

    impl Host {
        fn new(
            device: wgpu::Device,
            queue: wgpu::Queue,
            scene: &Scene<'_>,
            width: u32,
            height: u32,
            use_timestamps: bool,
        ) -> Result<Self, Box<dyn Error>> {
            let renderer = Renderer::new(
                &device,
                Settings {
                    width,
                    height,
                    format: OUTPUT_FORMAT,
                },
                scene,
            )?;
            let target = TargetResources::new(&device, width, height);
            let timing = use_timestamps.then(|| TimingQueries {
                query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("thalassa_timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("thalassa_timestamp_resolve"),
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    size: 16,
                    mapped_at_creation: false,
                }),
            });
            let pixel_bytes = (width as usize) * (height as usize) * 4;
            Ok(Self {
                device,
                queue,
                renderer,
                width,
                height,
                target,
                timing,
                sprites: Vec::with_capacity(4800),
                pixels: Vec::with_capacity(pixel_bytes),
                map_state: Arc::new(Mutex::new(None)),
            })
        }

        fn resize(&mut self, width: u32, height: u32) -> Result<(), Box<dyn Error>> {
            if self.width == width && self.height == height {
                return Ok(());
            }
            self.renderer.resize(width, height)?;
            self.width = width;
            self.height = height;
            self.target = TargetResources::new(&self.device, width, height);
            let needed = (width as usize) * (height as usize) * 4;
            if self.pixels.capacity() < needed {
                self.pixels.clear();
                self.pixels.reserve(needed);
            }
            Ok(())
        }

        fn invalidate_shadows(&mut self) {
            self.renderer.invalidate_shadows();
        }

        fn pixels(&self) -> &[u8] {
            &self.pixels
        }

        fn encode_pixel_copy(&self, encoder: &mut wgpu::CommandEncoder) {
            encoder.copy_texture_to_buffer(
                self.target.texture.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.target.read_buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 256,
                        bytes_per_row: Some(self.target.stride),
                        rows_per_image: None,
                    },
                },
                self.target.texture.size(),
            );
        }

        fn map_readback(&self, range: std::ops::Range<u64>) -> Result<(), Box<dyn Error>> {
            *self.map_state.lock().map_err(|_| "map state poisoned")? = None;
            let slot = Arc::clone(&self.map_state);
            self.target
                .read_buffer
                .map_async(wgpu::MapMode::Read, range, move |result| {
                    if let Ok(mut guard) = slot.lock() {
                        *guard = Some(result);
                    }
                });
            self.device.poll(wgpu::PollType::wait_indefinitely())?;
            let result = self
                .map_state
                .lock()
                .map_err(|_| "map state poisoned")?
                .take()
                .ok_or("readback buffer mapping did not complete")?;
            result?;
            Ok(())
        }

        #[allow(clippy::cast_precision_loss)]
        fn tour_camera(&self, seconds: f32) -> (Camera, Reflection, Vec3) {
            let lens = camera::tour(seconds);
            let eye = lens.eye;
            let forward = lens.direction();
            let right = forward
                .cross(Quat::axis(forward, lens.bank) * Vec3::Y)
                .normalize();
            let up = right.cross(forward);
            let aspect = self.width as f32 / self.height as f32;
            let vertical_fov = lens.fov * (1.45 / aspect).clamp(1.0, 1.45);
            let near = 0.048 + 0.54 * (1.0 - eye.y.abs() * 3.0).max(0.0);
            // Follow the rise and fall of tread crowns three metres ahead.
            let puddle = 0.46 + 0.545 * ((-eye.z - 2.4) / 6.6).clamp(0.0, 1.0)
                - 0.22 * (-eye.z - 8.6).clamp(0.0, 3.9);
            let trail = eye.z > -18.0;
            let camera = Camera {
                eye: eye.to_array(),
                right: right.to_array(),
                up: up.to_array(),
                forward: forward.to_array(),
                vertical_fov,
                near,
            };
            (
                camera,
                Reflection {
                    height: puddle,
                    separate_view: trail,
                },
                eye,
            )
        }

        #[allow(clippy::cast_precision_loss)]
        fn render_frame(
            &mut self,
            seconds: f32,
            capture: bool,
        ) -> Result<FrameTiming, Box<dyn Error>> {
            let begin = Instant::now();
            let (camera, reflection, eye) = self.tour_camera(seconds);
            spray::fill_sprites(eye, seconds, &mut self.sprites);
            let timestamps = self
                .timing
                .as_ref()
                .map(|queries| wgpu::RenderPassTimestampWrites {
                    query_set: &queries.query_set,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                });
            let frame = FrameInput {
                camera,
                time: seconds,
                reflection,
                sprites: &self.sprites,
                timestamps,
            };

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            self.renderer
                .encode(&self.queue, &mut encoder, &self.target.view, &frame)?;

            let row_bytes = (self.width as usize) * 4;
            let stride = self.target.stride as usize;
            let gpu_ms = if let Some(queries) = &self.timing {
                // Resolve only after Metal has published the fragment-end timestamp.
                self.queue.submit([encoder.finish()]);
                self.device.poll(wgpu::PollType::wait_indefinitely())?;

                let mut read_encoder = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                read_encoder.resolve_query_set(&queries.query_set, 0..2, &queries.resolve, 0);
                read_encoder.copy_buffer_to_buffer(
                    &queries.resolve,
                    0,
                    &self.target.read_buffer,
                    0,
                    16,
                );
                if capture {
                    self.encode_pixel_copy(&mut read_encoder);
                }
                self.queue.submit([read_encoder.finish()]);

                let map_end = if capture { self.target.read_size } else { 16 };
                self.map_readback(0..map_end)?;
                let ticks = {
                    let mapped = self.target.read_buffer.get_mapped_range(0..map_end)?;
                    let start = u64::from_le_bytes(mapped[0..8].try_into()?);
                    let end = u64::from_le_bytes(mapped[8..16].try_into()?);
                    let delta = end.checked_sub(start).ok_or("unavailable GPU timestamp")?;
                    if capture {
                        copy_rows(&mut self.pixels, &mapped[256..], row_bytes, stride);
                    }
                    delta
                };
                self.target.read_buffer.unmap();
                Some(ticks as f64 * f64::from(self.queue.get_timestamp_period()) / 1e6)
            } else {
                if capture {
                    self.encode_pixel_copy(&mut encoder);
                }
                self.queue.submit([encoder.finish()]);
                if capture {
                    let range = 256..self.target.read_size;
                    self.map_readback(range.clone())?;
                    {
                        let mapped = self.target.read_buffer.get_mapped_range(range)?;
                        copy_rows(&mut self.pixels, &mapped, row_bytes, stride);
                    }
                    self.target.read_buffer.unmap();
                } else {
                    self.device.poll(wgpu::PollType::wait_indefinitely())?;
                }
                None
            };

            Ok(FrameTiming {
                wall_ms: begin.elapsed().as_secs_f64() * 1e3,
                gpu_ms,
            })
        }
    }

    fn copy_rows(dst: &mut Vec<u8>, padded: &[u8], row_bytes: usize, stride: usize) {
        dst.clear();
        for row in padded.chunks_exact(stride) {
            dst.extend_from_slice(&row[..row_bytes]);
        }
    }

    fn build_scene(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        assets_dir: &Path,
    ) -> Result<Scene<'static>, Box<dyn Error>> {
        let loaded_models = assets::models(device, queue, assets_dir)?;
        let sanctum = loaded_models
            .first()
            .ok_or("No Thalassa models were loaded")?;
        let ground = world::Ground::new(&sanctum.meshes);
        let (mut poses, lights) = world::assemble(&loaded_models, &ground);

        let mut emitters = Vec::new();
        for (name, color, power) in [
            ("ice", [0.078, 5.69, 7.82], 0.021),
            ("honey", [8.8, 2.62, 0.115], 0.021),
            ("anemone", [1.07, 0.29, 0.022], 0.026),
            ("fan", [0.083, 0.17, 0.52], 0.084),
        ] {
            if let Some(instances) = poses.get(name) {
                for instance in instances {
                    let origin = instance.transform[3];
                    let scale_y = instance.transform[1][1];
                    let y = origin[1] + scale_y * if name == "fan" { 0.69 } else { 0.21 };
                    emitters.push(Emitter {
                        position: [origin[0], y, origin[2]],
                        power: power * scale_y.powi(2),
                        color,
                        phase: origin[2],
                    });
                }
            }
        }
        let instance_count: usize = poses.values().map(Vec::len).sum();
        println!(
            "{instance_count} instances, {} point lights, {} GI emitters",
            lights.len(),
            emitters.len()
        );

        let coast = assets::tex(
            device,
            queue,
            1024,
            1024,
            wgpu::TextureFormat::R8Unorm,
            1,
            &world::coast(&ground),
        );

        let mut batches = Vec::with_capacity(loaded_models.len());
        for model in loaded_models {
            let instances = poses.remove(model.name).unwrap_or_default();
            let (blend, cast_shadows, reflect, max_distance) = match model.name {
                "falls" => (true, false, true, None),
                "kelp" | "fan" | "anemone" => (false, false, false, Some(26.0)),
                _ => (false, true, true, None),
            };
            // Match the waterfall curl and height-dependent kelp sway in
            // style.wgsl. Distance LOD still uses the standing asset height.
            let max_displacement = match model.name {
                "falls" => 0.12,
                "kelp" => model
                    .meshes
                    .iter()
                    .flat_map(|m| &m.vertices)
                    .map(|v| 0.12 * v.position[1])
                    .fold(0., f32::max),
                _ => 0.,
            };
            batches.push(Batch {
                meshes: model.meshes,
                instances,
                blend,
                cast_shadows,
                reflect,
                max_distance,
                max_displacement,
            });
        }

        Ok(Scene {
            batches,
            lights,
            emitters,
            sun: Sun {
                direction: [-0.56, 0.65, -0.94],
                color: [1.0, 0.77, 0.49],
                intensity: 24.3,
            },
            spot: Some(SpotLight {
                position: [-2.1, 5.7, -7.3],
                direction: [2.5, -5.2, 4.1],
                color: [1.0, 0.82, 0.57],
                intensity: 1450.0,
                range: 13.0,
            }),
            water: Some(Water {
                coast,
                origin: [-48.0, -88.0],
            }),
            style: Some(STYLE_WGSL),
        })
    }

    fn write_still(
        path: &Path,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> Result<(), Box<dyn Error>> {
        let mut encoder = png::Encoder::new(BufWriter::new(File::create(path)?), width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_compression(png::Compression::Fast);
        encoder.write_header()?.write_image_data(pixels)?;
        Ok(())
    }

    fn write_hero_compare(
        assets_dir: &Path,
        out: &Path,
        width: u32,
        height: u32,
    ) -> Result<(), Box<dyn Error>> {
        let hero = assets_dir.join("../../art/thalassa.jpg");
        if !hero.is_file() {
            return Ok(());
        }
        let status = Command::new(FFMPEG)
            .args(["-loglevel", "error", "-y", "-i"])
            .arg(&hero)
            .arg("-i")
            .arg(out.join("t0.png"))
            .args([
                "-filter_complex",
                &format!("[0:v]scale={width}:{height},format=rgb24[a];[a][1:v]hstack"),
                "-frames:v",
                "1",
            ])
            .arg(out.join("t0_compare.png"))
            .status()
            .map_err(|err| format!("Failed to run {FFMPEG} for hero comparison: {err}"))?;
        if !status.success() {
            return Err("Hero comparison failed".into());
        }
        Ok(())
    }

    #[allow(clippy::cast_precision_loss)]
    fn run_film(host: &mut Host, assets_dir: &Path, out: &Path) -> Result<(), Box<dyn Error>> {
        let score = assets_dir.join("score.wav");
        if !score.is_file() {
            return Err(format!("Missing film audio track '{}'", score.display()).into());
        }
        let width = host.width;
        let height = host.height;
        let mut ff = Command::new(FFMPEG)
            .args([
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgba",
                "-s",
                &format!("{width}x{height}"),
                "-r",
                "30",
                "-i",
                "pipe:0",
                "-i",
            ])
            .arg(&score)
            .args([
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "15",
                "-vf",
                "scale=out_color_matrix=bt709:out_range=tv",
                "-pix_fmt",
                "yuv420p",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-color_range",
                "tv",
                "-movflags",
                "+faststart",
                "-c:a",
                "aac",
                "-b:a",
                "384k",
                "-shortest",
            ])
            .arg(out.join("thalassa_velox.mp4"))
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|err| format!("Failed to launch {FFMPEG} for film encoding: {err}"))?;
        let mut stdin = ff.stdin.take().ok_or("ffmpeg stdin unavailable")?;
        let mut csv = BufWriter::new(File::create(out.join("film_timings.csv"))?);
        writeln!(csv, "frame,seconds,wall_ms,gpu_ms,pipe_ms")?;
        for idx in 0..FILM_FRAMES {
            let seconds = idx as f32 / 30.0;
            let timing = host.render_frame(seconds, true)?;
            let pipe_start = Instant::now();
            stdin.write_all(host.pixels())?;
            let pipe_ms = pipe_start.elapsed().as_secs_f64() * 1000.0;
            if let Some(gpu_ms) = timing.gpu_ms {
                writeln!(csv, "{idx},{seconds},{},{gpu_ms},{pipe_ms}", timing.wall_ms)?;
            } else {
                writeln!(csv, "{idx},{seconds},{},,{pipe_ms}", timing.wall_ms)?;
            }
            if idx.is_multiple_of(60) {
                if let Some(gpu_ms) = timing.gpu_ms {
                    println!("frame {idx} {:.2} wall {gpu_ms:.2} GPU ms", timing.wall_ms);
                } else {
                    println!("frame {idx} {:.2} wall ms", timing.wall_ms);
                }
            }
        }
        drop(stdin);
        csv.flush()?;
        if !ff.wait()?.success() {
            return Err("Film encoding failed".into());
        }
        Ok(())
    }

    fn run_bench(host: &mut Host, out: &Path) -> Result<(), Box<dyn Error>> {
        let mut csv = BufWriter::new(File::create(out.join("bench.csv"))?);
        writeln!(csv, "width,height,seconds,sample,wall_ms,gpu_ms")?;
        for (bench_w, bench_h) in BENCH_SIZES {
            host.resize(bench_w, bench_h)?;
            host.invalidate_shadows();
            for seconds in TIMES {
                host.render_frame(seconds, false)?;
                for sample in 0..12u32 {
                    let timing = host.render_frame(seconds, false)?;
                    let gpu_ms = timing
                        .gpu_ms
                        .ok_or("GPU timestamp missing during --bench")?;
                    writeln!(
                        csv,
                        "{bench_w},{bench_h},{seconds},{sample},{},{gpu_ms}",
                        timing.wall_ms
                    )?;
                }
            }
        }
        csv.flush()?;
        Ok(())
    }

    pub fn run() -> Result<(), Box<dyn Error>> {
        let options = Options::parse()?;
        fs::create_dir_all(&options.out)?;
        println!("{}", options.out.canonicalize()?.display());
        let start = Instant::now();

        let adapter = pollster::block_on(
            wgpu::Instance::default().request_adapter(&wgpu::RequestAdapterOptions::default()),
        )?;
        let has_timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        if options.bench && !has_timestamps {
            return Err(
                "Adapter does not support TIMESTAMP_QUERY; --bench requires GPU timestamps".into(),
            );
        }
        let required_features = if has_timestamps {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                required_features,
                ..wgpu::DeviceDescriptor::default()
            }))?;
        if has_timestamps {
            println!(
                "{:?}, {} ns/tick",
                adapter.get_info(),
                queue.get_timestamp_period()
            );
        } else {
            println!("{:?}, GPU timestamps unavailable", adapter.get_info());
        }

        let scene = build_scene(&device, &queue, &options.assets)?;
        let (init_w, init_h) = if options.film || !options.still_times.is_empty() {
            (options.width, options.height)
        } else {
            BENCH_SIZES[0]
        };
        let mut host = Host::new(device, queue, &scene, init_w, init_h, has_timestamps)?;
        println!("Setup {:.2}s", start.elapsed().as_secs_f64());

        if options.film || !options.still_times.is_empty() {
            for &seconds in &options.still_times {
                let timing = host.render_frame(seconds, true)?;
                if let Some(gpu_ms) = timing.gpu_ms {
                    println!("{seconds}s {:.2} wall {gpu_ms:.2} GPU ms", timing.wall_ms);
                } else {
                    println!("{seconds}s {:.2} wall ms", timing.wall_ms);
                }
                write_still(
                    &options.out.join(format!("t{seconds}.png")),
                    options.width,
                    options.height,
                    host.pixels(),
                )?;
            }
            if options.compare {
                write_hero_compare(&options.assets, &options.out, options.width, options.height)?;
            }
            if options.film {
                run_film(&mut host, &options.assets, &options.out)?;
            }
        }
        if options.bench {
            run_bench(&mut host, &options.out)?;
        }
        Ok(())
    }
}
