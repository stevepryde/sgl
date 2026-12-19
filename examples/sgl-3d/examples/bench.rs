//! Short, self-contained headless performance benchmark suite for `sgl-3d`
//! and `sgl-post-fx` (issue #1068).
//! Use `--case scatter` alone for JSON lines comparing immutable and editable placements.
//!
//! Creates one headless `wgpu::Device` and runs seven deterministic procedural
//! scenes at `1920x1080` by default (`--warmup 24`, `--frames 96`), with up to
//! two frames in flight and zero PNG readbacks or disk writes inside timed
//! loops.
//!
//! Run with:
//! `cargo run --release -p sgl-3d-examples --example bench [-- --case <substr>] [--frames N] [--warmup N] [--size WxH] [--hardware-ray-tracing] [--json]`

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    bench::main()
}

#[cfg(not(target_arch = "wasm32"))]
mod bench {
    use serde_json::{Map, Value, json};
    use sgl_3d::animation::{Pose, Wrap};
    use sgl_3d::asset::{self, Asset, CpuMesh, Image, Material, MaterialTexture, Vertex};
    use sgl_3d::deformation::JointMatrices;
    use sgl_3d::effects::{Glow, GlowKind, GlowProfile};
    use sgl_3d::environment::{EnvironmentMap, PmremAtlas};
    use sgl_3d::glam::{Mat4, Quat, Vec2, Vec3, camera};
    use sgl_3d::heat_distortion::HeatDistortion;
    use sgl_3d::settings::{
        AmbientOcclusionQuality, Antialiasing, Bloom, ContactShadows, DepthOfField,
        DynamicGiQuality, FogQuality, MotionBlur, PlanarReflections, ReflectionMethod,
        RenderPreset, SceneResolution, ScreenSpaceReflections, Settings, ShadowQuality,
        SoftShadows, WorldSpaceReflections,
    };
    use sgl_3d::sprite::{Sprite, SpriteBatch, SpriteBlend, SpriteFacing, SpriteSizing};
    use sgl_3d::timing::{FrameTime, GpuTiming};
    use sgl_3d::{
        AlphaMode, Backdrop, Camera, Decal, DepthOfFieldParameters, DirectionalLight,
        DirectionalShadow, DynamicGiVolume, Fog, FogVolume, FrameEnvironment, FrameInput,
        HemisphereLight, InstanceId, InstanceState, Light, LightShape, MaterialShader, Mist,
        Mobility, ModelMesh, MotionBlurParameters, NormalLayer, PlanarReflector, PreparedModel,
        Renderer, Scene, ShaderSource, Sky, SurfaceMaterial, View, ViewFrame, ViewOutput,
    };
    use std::collections::{BTreeMap, VecDeque};
    use std::error::Error;
    use std::time::Instant;

    const DEFAULT_SIZE: [u32; 2] = [1920, 1080];
    const DEFAULT_WARMUP: usize = 24;
    const DEFAULT_FRAMES: usize = 96;
    const MAX_IN_FLIGHT: usize = 2;

    struct Options {
        cases: Vec<String>,
        frames: usize,
        warmup: usize,
        size: [u32; 2],
        json: bool,
        hardware_ray_tracing: bool,
    }

    impl Options {
        fn parse() -> Result<Self, Box<dyn Error>> {
            let mut opts = Self {
                cases: Vec::new(),
                frames: DEFAULT_FRAMES,
                warmup: DEFAULT_WARMUP,
                size: DEFAULT_SIZE,
                json: false,
                hardware_ray_tracing: false,
            };
            let mut args = std::env::args().skip(1);
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--case" => {
                        let pat = args.next().ok_or("--case requires a substring")?;
                        opts.cases.push(pat);
                    }
                    "--frames" => {
                        opts.frames = args.next().ok_or("--frames requires a count")?.parse()?;
                    }
                    "--warmup" => {
                        opts.warmup = args.next().ok_or("--warmup requires a count")?.parse()?;
                    }
                    "--size" => {
                        let raw = args.next().ok_or("--size requires WxH")?;
                        let parts: Vec<&str> = raw.split('x').collect();
                        if parts.len() != 2 {
                            return Err("--size must be WxH (e.g. 1920x1080)".into());
                        }
                        let w: u32 = parts[0].parse()?;
                        let h: u32 = parts[1].parse()?;
                        if w == 0 || h == 0 || w > 4096 || h > 4096 {
                            return Err("--size dimensions must be in 1..=4096".into());
                        }
                        opts.size = [w, h];
                    }
                    "--json" => opts.json = true,
                    "--hardware-ray-tracing" => opts.hardware_ray_tracing = true,
                    "--help" | "-h" => {
                        println!(
                            "sgl-3d bench [--case <substr>] [--frames N] [--warmup N] [--size WxH] [--hardware-ray-tracing] [--json]"
                        );
                        std::process::exit(0);
                    }
                    other => return Err(format!("unknown option: {other}").into()),
                }
            }
            if opts.frames == 0 {
                return Err("--frames must be at least 1".into());
            }
            Ok(opts)
        }

        fn matches(&self, name: &str) -> bool {
            self.cases.is_empty() || self.cases.iter().any(|c| name.contains(c.as_str()))
        }
    }

    struct Context {
        device: wgpu::Device,
        queue: wgpu::Queue,
        renderer: Renderer,
        output_view: wgpu::TextureView,
        output_format: wgpu::TextureFormat,
        size: [u32; 2],
        timestamps: bool,
        hardware_rt: bool,
        adapter_name: String,
        adapter_backend: String,
        adapter_device_type: String,
    }

    struct CaseResult {
        name: &'static str,
        timed: bool,
        frames: usize,
        warmup: usize,
        wall_ms: f64,
        gpu_supported: bool,
        gpu_measured_frames: usize,
        gpu_median_ms: Option<f64>,
        gpu_p95_ms: Option<f64>,
        passes_ms: BTreeMap<String, f64>,
        first_frame_wall_ms: f64,
        frame_wall_median_ms: f64,
        frame_wall_p95_ms: f64,
        cpu_scene_median_ms: f64,
        cpu_render_median_ms: f64,
        cpu_finish_median_ms: f64,
        cpu_total_p95_ms: f64,
        cpu_total_median_ms: f64,
        ray_bvh_builds_per_frame: f64,
        ray_bvh_cpu_median_ms: f64,
        ray_bytes: u64,
        live_ray_bytes: u64,
        draws: usize,
        camera_draws: usize,
        blended_draws: usize,
        cascade_draws: usize,
        local_shadow_draws: usize,
        gpu_writes_per_frame: f64,
        upload_bytes_per_frame: f64,
        buffers_created: u64,
        steady_non_churn_buffers_created: u64,
        deformed_blas_builds_per_frame: f64,
        tlas_builds_per_frame: f64,
        rt_hardware_instances: u32,
    }

    impl CaseResult {
        fn to_json(&self) -> Value {
            let mut passes = Map::new();
            for (k, v) in &self.passes_ms {
                passes.insert(k.clone(), json!(round4(*v)));
            }
            json!({
                "name": self.name,
                "suite": "3d",
                "timed": self.timed,
                "frames": self.frames,
                "warmup": self.warmup,
                "wall_ms": round2(self.wall_ms),
                "gpu_supported": self.gpu_supported,
                "gpu_measured_frames": self.gpu_measured_frames,
                "gpu_median_ms": self.gpu_median_ms.map(round4),
                "gpu_p95_ms": self.gpu_p95_ms.map(round4),
                "passes_ms": passes,
                "first_frame_wall_ms": round4(self.first_frame_wall_ms),
                "frame_wall_median_ms": round4(self.frame_wall_median_ms),
                "frame_wall_p95_ms": round4(self.frame_wall_p95_ms),
                "cpu_scene_median_ms": round4(self.cpu_scene_median_ms),
                "cpu_render_median_ms": round4(self.cpu_render_median_ms),
                "cpu_finish_median_ms": round4(self.cpu_finish_median_ms),
                "cpu_total_median_ms": round4(self.cpu_total_median_ms),
                "ray_bvh_builds_per_frame": round2(self.ray_bvh_builds_per_frame),
                "ray_bvh_cpu_median_ms": round4(self.ray_bvh_cpu_median_ms),
                "ray_bytes": self.ray_bytes,
                "live_ray_bytes": self.live_ray_bytes,
                "cpu_total_p95_ms": round4(self.cpu_total_p95_ms),
                "draws": self.draws,
                "camera_draws": self.camera_draws,
                "blended_draws": self.blended_draws,
                "cascade_draws": self.cascade_draws,
                "local_shadow_draws": self.local_shadow_draws,
                "gpu_writes_per_frame": round2(self.gpu_writes_per_frame),
                "upload_bytes_per_frame": round2(self.upload_bytes_per_frame),
                "buffers_created": self.buffers_created,
                "steady_non_churn_buffers_created": self.steady_non_churn_buffers_created,
                "deformed_blas_builds_per_frame": round2(self.deformed_blas_builds_per_frame),
                "tlas_builds_per_frame": round2(self.tlas_builds_per_frame),
                "rt_hardware_instances": self.rt_hardware_instances,
            })
        }
    }

    fn round2(v: f64) -> f64 {
        (v * 100.0).round() / 100.0
    }

    fn round4(v: f64) -> f64 {
        (v * 10_000.0).round() / 10_000.0
    }

    fn percentile(sorted: &[f64], share: f64) -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        let idx = ((sorted.len() - 1) as f64 * share).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    fn median_and_p95(values: &mut [f64]) -> (f64, f64) {
        values.sort_by(f64::total_cmp);
        (percentile(values, 0.5), percentile(values, 0.95))
    }

    // -------------------------------------------------------------------------
    // Procedural geometry & texture helpers

    fn vertex(pos: Vec3, normal: Vec3, uv: [f32; 2], tangent: Vec3) -> Vertex {
        Vertex {
            uv1: [0.0; 2],
            position: pos.to_array(),
            normal: normal.to_array(),
            uv,
            color: [1.0; 4],
            tangent: [tangent.x, tangent.y, tangent.z, 1.0],
        }
    }

    fn cuboid(center: Vec3, size: Vec3, material: usize) -> CpuMesh {
        cuboid_subdiv(center, size, 1, material)
    }

    fn cuboid_subdiv(center: Vec3, size: Vec3, subdiv: u32, material: usize) -> CpuMesh {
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
            for iy in 0..subdiv {
                for ix in 0..subdiv {
                    let start = mesh.vertices.len() as u32;
                    for [dx, dy] in [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] {
                        let s = (ix as f32 + dx) / subdiv as f32 * 2.0 - 1.0;
                        let t = (iy as f32 + dy) / subdiv as f32 * 2.0 - 1.0;
                        mesh.vertices.push(vertex(
                            center + (normal + u * s + v * t) * half,
                            normal,
                            [(s + 1.0) * 0.5, (t + 1.0) * 0.5],
                            u,
                        ));
                    }
                    mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| start + i));
                }
            }
        }
        mesh
    }

    fn rectangle(
        center: Vec3,
        normal: Vec3,
        right: Vec3,
        size: [f32; 2],
        tile: f32,
        material: usize,
    ) -> CpuMesh {
        let up = normal.cross(right);
        let corner = |s: f32, t: f32| {
            vertex(
                center + right * s * size[0] * 0.5 + up * t * size[1] * 0.5,
                normal,
                [s * size[0] * 0.5 / tile, t * size[1] * 0.5 / tile],
                right,
            )
        };
        CpuMesh {
            vertices: vec![
                corner(-1.0, -1.0),
                corner(1.0, -1.0),
                corner(1.0, 1.0),
                corner(-1.0, 1.0),
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
            material,
            deformation: Default::default(),
        }
    }

    fn simple_material(base: [f32; 3], metallic: f32, roughness: f32) -> Material {
        Material {
            name: "bench material".into(),
            base: [base[0], base[1], base[2], 1.0],
            metallic,
            roughness,
            ..Default::default()
        }
    }

    fn empty_asset(meshes: Vec<CpuMesh>, materials: Vec<Material>, images: Vec<Image>) -> Asset {
        Asset {
            meshes,
            materials,
            images,
            rig: Default::default(),
            ignored: Vec::new(),
            lights: Default::default(),
            instanced: Vec::new(),
        }
    }

    fn procedural_stone_albedo(size: u32) -> Image {
        Image::Rgba8(image::RgbaImage::from_fn(size, size, |x, y| {
            let brick_y = y / 16;
            let shift = (brick_y % 2) * 16;
            let bx = (x + shift) % 32;
            let by = y % 16;
            let mortar = bx < 2 || by < 2;
            let grain = ((x.wrapping_mul(37) ^ y.wrapping_mul(17)) & 31) as u8;
            if mortar {
                image::Rgba([92 + grain / 4, 90 + grain / 4, 86 + grain / 4, 255])
            } else {
                image::Rgba([148 + grain / 2, 142 + grain / 2, 132 + grain / 2, 255])
            }
        }))
    }

    fn procedural_normal_map(size: u32) -> Image {
        Image::Rgba8(image::RgbaImage::from_fn(size, size, |x, y| {
            let u = x as f32 / size as f32 * std::f32::consts::TAU;
            let v = y as f32 / size as f32 * std::f32::consts::TAU;
            let nx = 0.25 * (u * 4.0).cos() + 0.12 * (v * 6.0).sin();
            let ny = 0.25 * (v * 4.0).cos() + 0.12 * (u * 6.0).sin();
            let n = Vec3::new(nx, ny, 1.0).normalize();
            let b = |val: f32| ((val * 0.5 + 0.5) * 255.0).round() as u8;
            image::Rgba([b(n.x), b(n.y), b(n.z), 255])
        }))
    }

    fn procedural_mr_map(size: u32, base_roughness: f32) -> Image {
        Image::Rgba8(image::RgbaImage::from_fn(size, size, |x, y| {
            let wave = ((x as f32 * 0.18).sin() * (y as f32 * 0.18).cos()) * 0.15;
            let rough = (base_roughness + wave).clamp(0.08, 0.95);
            let r_u8 = (rough * 255.0).round() as u8;
            // glTF metallicRoughness: G = roughness, B = metallic
            image::Rgba([255, r_u8, 12, 255])
        }))
    }

    fn procedural_decal_image(size: u32) -> Image {
        Image::Rgba8(image::RgbaImage::from_fn(size, size, |x, y| {
            let cx = (x as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let cy = (y as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let d = (cx * cx + cy * cy).sqrt();
            let alpha = ((1.0 - d).clamp(0.0, 1.0) * 255.0).round() as u8;
            let ring = if (d - 0.55).abs() < 0.12 { 210 } else { 115 };
            image::Rgba([ring, 100, 75, alpha])
        }))
    }

    fn procedural_sprite_image(size: u32) -> Image {
        Image::Rgba8(image::RgbaImage::from_fn(size, size, |x, y| {
            let cx = (x as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let cy = (y as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let d = (cx * cx + cy * cy).sqrt();
            let leaf = (cx * 3.0).sin() * 0.12;
            let alpha = if d + leaf < 0.85 { 240 } else { 0 };
            image::Rgba([95, 165, 85, alpha])
        }))
    }

    fn constant_sky_env() -> EnvironmentMap {
        EnvironmentMap {
            panorama: image::RgbaImage::from_pixel(4, 2, image::Rgba([64, 96, 128, 255])),
            filtered: PmremAtlas {
                width: 336,
                height: 64,
                rgba16: [0x3400u16, 0x3600, 0x3800, 0x3c00]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .cycle()
                    .take(336 * 64 * 8)
                    .collect(),
            },
        }
    }

    fn look_camera(eye: Vec3, target: Vec3, size: [u32; 2], fov_deg: f32) -> Camera {
        Camera {
            view: camera::rh::view::look_at_mat4(eye, target, Vec3::Y),
            projection: sgl_3d::perspective(
                fov_deg.to_radians(),
                size[0] as f32 / size[1] as f32,
                0.1,
            ),
            eye,
        }
    }

    // -------------------------------------------------------------------------
    // Shared measurement runner (up to 2 frames in flight, zero disk I/O)

    #[allow(clippy::too_many_arguments)]
    fn measure_case<F>(
        ctx: &mut Context,
        name: &'static str,
        scene: &mut Scene,
        view: &mut View,
        settings: &Settings,
        warmup: usize,
        frames: usize,
        use_timing: bool,
        mut step_frame: F,
    ) -> Result<CaseResult, Box<dyn Error>>
    where
        F: FnMut(
            usize,
            &mut Scene,
            &wgpu::Device,
            &wgpu::Queue,
        ) -> Result<(FrameInput, bool), Box<dyn Error>>,
    {
        let mut timing = if use_timing && ctx.timestamps {
            GpuTiming::new(&ctx.device, &ctx.queue)
        } else {
            None
        };

        let mut in_flight: VecDeque<wgpu::SubmissionIndex> =
            VecDeque::with_capacity(MAX_IN_FLIGHT + 1);
        let mut gpu_frames: Vec<FrameTime> = Vec::with_capacity(frames);
        let mut cpu_scene = Vec::with_capacity(frames);
        let mut cpu_render = Vec::with_capacity(frames);
        let mut cpu_finish = Vec::with_capacity(frames);
        let mut cpu_total = Vec::with_capacity(frames);
        let mut first_frame_wall_ms = 0.;
        let mut frame_walls = Vec::with_capacity(frames);

        let mut total_writes: u64 = 0;
        let mut total_bytes: u64 = 0;
        let mut total_buffers: u64 = 0;
        let mut non_churn_buffers: u64 = 0;
        let mut bvh_cpu = Vec::with_capacity(frames);
        let mut bvh_builds = 0;
        let mut total_deformed_blas_builds: u64 = 0;
        let mut total_tlas_builds: u64 = 0;
        let mut last_rt_hardware: u32 = 0;
        let mut last_draws = (0usize, 0usize, 0usize, 0usize);

        let total_frames = warmup + frames;
        let mut measured_start = Instant::now();

        for frame_index in 0..total_frames {
            if frame_index == warmup {
                // Drain warmup GPU work before starting measured timing and counters.
                let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
                in_flight.clear();
                measured_start = Instant::now();
            }
            let measured = frame_index >= warmup;

            let counters_before = if measured {
                Some(sgl_3d::diagnostics::counters())
            } else {
                None
            };

            let frame_wall_start = Instant::now();
            let scene_start = Instant::now();
            let (input, is_churn_frame) = step_frame(frame_index, scene, &ctx.device, &ctx.queue)?;
            let scene_ms = scene_start.elapsed().as_secs_f64() * 1000.0;

            if let Some(t) = &mut timing {
                for done in t.begin_frame(&ctx.device, &ctx.queue) {
                    if done.frame > warmup as u64 && done.frame <= total_frames as u64 {
                        gpu_frames.push(done);
                    }
                }
            }

            view.resize(&ctx.device, ctx.size, 1.0, settings);
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            let render_start = Instant::now();
            ctx.renderer.render(
                &ctx.device,
                &ctx.queue,
                &mut encoder,
                scene,
                &mut [ViewFrame {
                    view,
                    input: &input,
                    settings,
                    output: ViewOutput::Texture(&ctx.output_view),
                    timing: timing.as_ref(),
                }],
            );
            let render_ms = render_start.elapsed().as_secs_f64() * 1000.0;

            let finish_start = Instant::now();
            let commands = encoder.finish();
            let finish_ms = finish_start.elapsed().as_secs_f64() * 1000.0;

            let submission = ctx.queue.submit([commands]);
            if let Some(t) = &mut timing {
                t.submitted(&ctx.queue);
            }
            in_flight.push_back(submission);
            if in_flight.len() >= MAX_IN_FLIGHT
                && let Some(oldest) = in_flight.pop_front()
            {
                let _ = ctx.device.poll(wgpu::PollType::Wait {
                    submission_index: Some(oldest),
                    timeout: None,
                });
            }

            ctx.renderer.finish_frame(scene);
            let wall_ms = frame_wall_start.elapsed().as_secs_f64() * 1000.0;

            if frame_index == 0 {
                first_frame_wall_ms = wall_ms;
            }
            if let Some(before) = counters_before {
                let delta = sgl_3d::diagnostics::counters().since(&before);
                let writes: u64 = delta.uploads.iter().map(|u| u.writes).sum();
                total_writes += writes;
                total_bytes += delta.uploaded_bytes();
                total_buffers += delta.buffers_created;
                let bvh = delta.step(sgl_3d::diagnostics::BuildStep::RayBvh);
                bvh_builds += bvh.calls;
                bvh_cpu.push(bvh.nanoseconds as f64 * 1e-6);
                total_deformed_blas_builds += delta.deformed_blas_builds;
                total_tlas_builds += delta.tlas_builds;
                last_rt_hardware = ctx.renderer.ray_tracing_stats().hardware;
                if !is_churn_frame {
                    non_churn_buffers += delta.buffers_created;
                }
                cpu_scene.push(scene_ms);
                cpu_render.push(render_ms);
                cpu_finish.push(finish_ms);
                cpu_total.push(scene_ms + render_ms + finish_ms);
                frame_walls.push(wall_ms);

                let vd = view.diagnostic_draws();
                let local = view.local_shadow_stats();
                let cascades_sum: usize = vd.cascades.iter().sum();
                last_draws = (vd.camera, vd.blended, cascades_sum, local.draws);
            }
        }

        // Drain all remaining GPU submissions and delayed GpuTiming query resolves.
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        let measured_wall_ms = measured_start.elapsed().as_secs_f64() * 1000.0;

        if let Some(t) = &mut timing {
            for _ in 0..6 {
                let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
                for done in t.begin_frame(&ctx.device, &ctx.queue) {
                    if done.frame > warmup as u64 && done.frame <= total_frames as u64 {
                        gpu_frames.push(done);
                    }
                }
            }
        }

        let (gpu_median_ms, gpu_p95_ms, passes_ms) = if !gpu_frames.is_empty() {
            let mut totals: Vec<f64> = gpu_frames.iter().map(|f| f.total_ms).collect();
            let (med, p95) = median_and_p95(&mut totals);
            let mut by_group: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
            for frame in &gpu_frames {
                for pass in &frame.passes {
                    by_group.entry(pass.name).or_default().push(pass.ms);
                }
            }
            let mut passes = BTreeMap::new();
            for (group, mut vals) in by_group {
                let (gm, p95) = median_and_p95(&mut vals);
                if matches!(name, "ordinary" | "scatter") {
                    passes.insert(format!("{group} p95"), p95);
                }
                passes.insert(group.to_string(), gm);
            }
            (Some(med), Some(p95), passes)
        } else {
            (None, None, BTreeMap::new())
        };

        let (cpu_scene_median_ms, _) = median_and_p95(&mut cpu_scene);
        let (cpu_render_median_ms, _) = median_and_p95(&mut cpu_render);
        let (cpu_finish_median_ms, _) = median_and_p95(&mut cpu_finish);
        let resources = scene.diagnostic_resources();
        let (ray_bvh_cpu_median_ms, _) = median_and_p95(&mut bvh_cpu);
        let (cpu_total_median_ms, cpu_total_p95_ms) = median_and_p95(&mut cpu_total);
        let (frame_wall_median_ms, frame_wall_p95_ms) = median_and_p95(&mut frame_walls);

        let (camera_draws, blended_draws, cascade_draws, local_shadow_draws) = last_draws;
        let draws = camera_draws + blended_draws + cascade_draws + local_shadow_draws;

        Ok(CaseResult {
            name,
            timed: use_timing && ctx.timestamps,
            frames,
            warmup,
            wall_ms: measured_wall_ms,
            gpu_supported: ctx.timestamps,
            gpu_measured_frames: gpu_frames.len(),
            gpu_median_ms,
            gpu_p95_ms,
            passes_ms,
            first_frame_wall_ms,
            frame_wall_median_ms,
            frame_wall_p95_ms,
            cpu_scene_median_ms,
            cpu_render_median_ms,
            cpu_finish_median_ms,
            cpu_total_p95_ms,
            cpu_total_median_ms,
            ray_bvh_cpu_median_ms,
            ray_bvh_builds_per_frame: bvh_builds as f64 / frames as f64,
            ray_bytes: resources.ray_source + resources.instance_entries,
            live_ray_bytes: resources.ray_source_live + resources.instance_entries,
            draws,
            camera_draws,
            blended_draws,
            cascade_draws,
            local_shadow_draws,
            gpu_writes_per_frame: total_writes as f64 / frames as f64,
            upload_bytes_per_frame: total_bytes as f64 / frames as f64,
            buffers_created: total_buffers,
            steady_non_churn_buffers_created: non_churn_buffers,
            deformed_blas_builds_per_frame: total_deformed_blas_builds as f64 / frames as f64,
            tlas_builds_per_frame: total_tlas_builds as f64 / frames as f64,
            rt_hardware_instances: last_rt_hardware,
        })
    }

    // -------------------------------------------------------------------------
    // Cases 1 & 2: opaque-overdraw & opaque-occlusion

    fn opaque_hall_settings(occlusion: bool, hardware_rt: bool) -> Settings {
        Settings {
            preset: RenderPreset::High,
            scene_resolution: SceneResolution::Full,
            antialiasing: Antialiasing::Taa,
            ambient_occlusion: AmbientOcclusionQuality::High,
            screen_space_reflections: ScreenSpaceReflections::Full,
            reflection_method: ReflectionMethod::Crystal,
            contact_shadows: ContactShadows::Medium,
            occlusion_culling: occlusion,
            shadow_quality: ShadowQuality::High,
            soft_shadows: SoftShadows::On,
            atmosphere: false,
            hardware_ray_tracing: hardware_rt,
            ..Settings::default()
        }
    }

    fn run_opaque_hall(
        ctx: &mut Context,
        name: &'static str,
        settings: Settings,
        warmup: usize,
        frames: usize,
    ) -> Result<CaseResult, Box<dyn Error>> {
        let mut scene = Scene::new(&ctx.device, &ctx.queue);
        let env = scene.add_environment(&ctx.device, &ctx.queue, &constant_sky_env())?;

        // Build textured architectural hall materials (normal + roughness/metallic).
        let images = vec![
            procedural_stone_albedo(128),
            procedural_normal_map(128),
            procedural_mr_map(128, 0.42),
            procedural_mr_map(128, 0.14),
        ];
        let stone_mat = Material {
            name: "hall stone".into(),
            base: [0.78, 0.76, 0.72, 1.0],
            base_texture: Some(MaterialTexture::new(0)),
            normal_texture: Some(MaterialTexture::new(1)),
            mr_texture: Some(MaterialTexture::new(2)),
            metallic: 0.1,
            roughness: 1.0,
            ..Default::default()
        };
        let glossy_mat = Material {
            name: "polished marble".into(),
            base: [0.32, 0.36, 0.42, 1.0],
            normal_texture: Some(MaterialTexture::new(1)),
            mr_texture: Some(MaterialTexture::new(3)),
            metallic: 0.25,
            roughness: 1.0,
            ..Default::default()
        };
        let bronze_mat = simple_material([0.75, 0.56, 0.34], 0.9, 0.18);

        // Floor, ceiling ribs, and side walls of the main hall.
        let mut hall_meshes = vec![
            cuboid(Vec3::new(0.0, -0.25, -24.0), Vec3::new(18.0, 0.5, 64.0), 1),
            cuboid(Vec3::new(-9.0, 4.0, -24.0), Vec3::new(0.8, 8.0, 64.0), 0),
            cuboid(Vec3::new(9.0, 4.0, -24.0), Vec3::new(0.8, 8.0, 64.0), 0),
            cuboid(Vec3::new(0.0, 4.0, -56.0), Vec3::new(18.8, 8.0, 0.8), 0),
        ];
        for i in 0..10 {
            let z = -4.0 - i as f32 * 5.0;
            hall_meshes.push(cuboid(Vec3::new(0.0, 7.6, z), Vec3::new(18.0, 0.7, 0.9), 0));
        }
        let hall_asset = empty_asset(hall_meshes, vec![stone_mat, glossy_mat, bronze_mat], images);
        let hall_ids = scene.add_asset(&ctx.device, &ctx.queue, hall_asset)?;
        scene.add_instance(
            &ctx.device,
            &ctx.queue,
            InstanceState::new(hall_ids.model),
            Mobility::Static,
        )?;

        // Heavy depth-overdraw pillar colonnade + decorative rings layered down the hall.
        let pillar_asset = empty_asset(
            vec![
                cuboid_subdiv(Vec3::new(0.0, 3.6, 0.0), Vec3::new(1.1, 7.2, 1.1), 2, 0),
                cuboid(Vec3::new(0.0, 0.35, 0.0), Vec3::new(1.5, 0.7, 1.5), 1),
                cuboid(Vec3::new(0.0, 6.9, 0.0), Vec3::new(1.5, 0.6, 1.5), 1),
                cuboid(Vec3::new(0.0, 2.2, 0.0), Vec3::new(1.3, 0.25, 1.3), 2),
            ],
            vec![
                simple_material([0.65, 0.62, 0.58], 0.05, 0.45),
                simple_material([0.28, 0.30, 0.35], 0.2, 0.15),
                simple_material([0.82, 0.64, 0.32], 0.85, 0.16),
            ],
            Vec::new(),
        );
        let pillar = scene
            .add_asset(&ctx.device, &ctx.queue, pillar_asset)?
            .model;

        for row in 0..14 {
            let z = -3.0 - row as f32 * 3.6;
            for &x in &[-6.2f32, -3.2, -1.1, 1.1, 3.2, 6.2] {
                let state = InstanceState {
                    pose: Mat4::from_translation(Vec3::new(x, 0.0, z)),
                    ..InstanceState::new(pillar)
                };
                scene.add_instance(&ctx.device, &ctx.queue, state, Mobility::Static)?;
            }
        }

        // Cross-hall low walls and arches that create strong multi-layer overdraw.
        let arch_asset = empty_asset(
            vec![
                cuboid(Vec3::new(0.0, 5.2, 0.0), Vec3::new(16.0, 1.4, 0.7), 0),
                cuboid(Vec3::new(-4.5, 1.5, 0.0), Vec3::new(4.2, 3.0, 0.6), 0),
                cuboid(Vec3::new(4.5, 1.5, 0.0), Vec3::new(4.2, 3.0, 0.6), 0),
            ],
            vec![simple_material([0.55, 0.52, 0.48], 0.0, 0.55)],
            Vec::new(),
        );
        let arch = scene.add_asset(&ctx.device, &ctx.queue, arch_asset)?.model;
        for i in 0..9 {
            let z = -6.0 - i as f32 * 5.2;
            scene.add_instance(
                &ctx.device,
                &ctx.queue,
                InstanceState {
                    pose: Mat4::from_translation(Vec3::new(0.0, 0.0, z)),
                    ..InstanceState::new(arch)
                },
                Mobility::Static,
            )?;
        }

        // For opaque-occlusion, add dense hidden rooms sealed behind the opaque hall walls.
        if settings.occlusion_culling {
            let prop_asset = empty_asset(
                vec![
                    cuboid_subdiv(Vec3::new(0.0, 1.0, 0.0), Vec3::new(1.4, 2.0, 1.4), 3, 0),
                    cuboid_subdiv(Vec3::new(0.0, 2.4, 0.0), Vec3::new(0.9, 0.8, 0.9), 2, 1),
                ],
                vec![
                    simple_material([0.52, 0.44, 0.36], 0.1, 0.6),
                    simple_material([0.35, 0.55, 0.68], 0.6, 0.25),
                ],
                Vec::new(),
            );
            let prop = scene.add_asset(&ctx.device, &ctx.queue, prop_asset)?.model;
            // Hidden rooms behind left wall (x < -10), right wall (x > 10), and far wall (z < -58).
            for room_side in [-1.0f32, 1.0] {
                for iz in 0..16 {
                    for ix in 0..8 {
                        let pos = Vec3::new(
                            room_side * (12.0 + ix as f32 * 2.2),
                            0.0,
                            -4.0 - iz as f32 * 3.0,
                        );
                        scene.add_instance(
                            &ctx.device,
                            &ctx.queue,
                            InstanceState {
                                pose: Mat4::from_translation(pos),
                                ..InstanceState::new(prop)
                            },
                            Mobility::Static,
                        )?;
                    }
                }
            }
            for iz in 0..8 {
                for ix in -8..=8 {
                    let pos = Vec3::new(ix as f32 * 2.0, 0.0, -59.0 - iz as f32 * 2.2);
                    scene.add_instance(
                        &ctx.device,
                        &ctx.queue,
                        InstanceState {
                            pose: Mat4::from_translation(pos),
                            ..InstanceState::new(prop)
                        },
                        Mobility::Static,
                    )?;
                }
            }
        }

        let mut view = View::new(
            &ctx.renderer,
            &ctx.device,
            &ctx.queue,
            ctx.output_format,
            ctx.size,
            1.0,
            &settings,
        )?;

        let size = ctx.size;
        measure_case(
            ctx,
            name,
            &mut scene,
            &mut view,
            &settings,
            warmup,
            frames,
            true,
            |frame_index, _scene, _device, _queue| {
                let t = frame_index as f32 / 60.0;
                let eye = Vec3::new(
                    1.8 * (t * 0.6).sin(),
                    2.3 + 0.15 * (t * 1.1).cos(),
                    2.5 - t * 0.8,
                );
                let target = Vec3::new(0.4 * (t * 0.4).cos(), 2.1, eye.z - 20.0);
                let mut input = FrameInput::new(look_camera(eye, target, size, 58.0));
                input.camera_cut = frame_index == 0;
                input.elapsed_seconds = f64::from(t);
                input.environment = FrameEnvironment::Map(env);
                input.directional_lights[0] = Some(DirectionalLight {
                    direction: Vec3::new(0.35, -0.85, -0.4).normalize(),
                    color: [1.0, 0.94, 0.86],
                    illuminance: 3.2,
                    shadow: Some(DirectionalShadow {
                        distance: 65.0,
                        cascades: 3,
                    }),
                    ..Default::default()
                });
                input.hemisphere_light = HemisphereLight {
                    sky_color: [0.28, 0.36, 0.52],
                    ground_color: [0.10, 0.08, 0.07],
                    intensity: 0.4,
                };
                Ok((input, false))
            },
        )
    }

    // -------------------------------------------------------------------------
    // Case 3: many-lights-pcss (256 local lights: 24 shadowed PCSS + 232 unshadowed, 128 OBB decals)

    fn run_many_lights_pcss(
        ctx: &mut Context,
        warmup: usize,
        frames: usize,
    ) -> Result<CaseResult, Box<dyn Error>> {
        let mut scene = Scene::new(&ctx.device, &ctx.queue);

        let courtyard_asset = empty_asset(
            vec![
                cuboid(Vec3::new(0.0, -0.25, 0.0), Vec3::new(48.0, 0.5, 48.0), 0),
                cuboid(Vec3::new(-24.0, 3.0, 0.0), Vec3::new(0.8, 6.0, 48.0), 1),
                cuboid(Vec3::new(24.0, 3.0, 0.0), Vec3::new(0.8, 6.0, 48.0), 1),
                cuboid(Vec3::new(0.0, 3.0, -24.0), Vec3::new(48.0, 6.0, 0.8), 1),
                cuboid(Vec3::new(0.0, 3.0, 24.0), Vec3::new(48.0, 6.0, 0.8), 1),
            ],
            vec![
                simple_material([0.38, 0.40, 0.42], 0.05, 0.55),
                simple_material([0.52, 0.48, 0.44], 0.0, 0.72),
            ],
            Vec::new(),
        );
        let courtyard = scene
            .add_asset(&ctx.device, &ctx.queue, courtyard_asset)?
            .model;
        scene.add_instance(
            &ctx.device,
            &ctx.queue,
            InstanceState::new(courtyard),
            Mobility::Static,
        )?;

        // Interior partition walls and pillars so lights/decals are partially occluded.
        let wall_asset = empty_asset(
            vec![cuboid(
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::new(4.5, 4.0, 0.6),
                0,
            )],
            vec![simple_material([0.56, 0.52, 0.46], 0.0, 0.68)],
            Vec::new(),
        );
        let wall = scene.add_asset(&ctx.device, &ctx.queue, wall_asset)?.model;
        for row in -2..=2 {
            for col in -2..=2 {
                let pos = Vec3::new(col as f32 * 8.0, 0.0, row as f32 * 8.0);
                let rot = if (row + col) % 2 == 0 {
                    0.0
                } else {
                    std::f32::consts::FRAC_PI_2
                };
                scene.add_instance(
                    &ctx.device,
                    &ctx.queue,
                    InstanceState {
                        pose: Mat4::from_translation(pos) * Mat4::from_rotation_y(rot),
                        ..InstanceState::new(wall)
                    },
                    Mobility::Static,
                )?;
            }
        }

        // 256 local lights: 24 shadowed (point & spot at varying distances/radii), 232 unshadowed (point/spot/rect).
        for i in 0..256usize {
            let gx = (i % 16) as f32;
            let gz = (i / 16) as f32;
            let x = -21.0 + gx * 2.8;
            let z = -21.0 + gz * 2.8;
            let y = 1.6 + ((i * 7) % 5) as f32 * 0.55;
            let casts_shadow = i < 24;
            let hue = (i as f32 * 0.37).rem_euclid(3.0);
            let color = [
                (1.0 - (hue - 0.5).abs()).clamp(0.25, 1.0),
                (1.0 - (hue - 1.5).abs()).clamp(0.25, 1.0),
                (1.0 - (hue - 2.5).abs()).clamp(0.25, 1.0),
            ];
            let shape = if casts_shadow {
                if i % 2 == 0 {
                    LightShape::Point {
                        radius: 0.06 + (i % 4) as f32 * 0.05,
                    }
                } else {
                    LightShape::Spot {
                        direction: Vec3::new(
                            ((i as f32) * 0.7).sin() * 0.3,
                            -1.0,
                            ((i as f32) * 0.5).cos() * 0.3,
                        )
                        .normalize(),
                        inner_angle: 0.32,
                        outer_angle: 0.68,
                        radius: 0.08 + (i % 3) as f32 * 0.04,
                    }
                }
            } else {
                match i % 3 {
                    0 => LightShape::Point {
                        radius: LightShape::DEFAULT_RADIUS,
                    },
                    1 => LightShape::Spot {
                        direction: Vec3::new(0.15, -1.0, -0.15).normalize(),
                        inner_angle: 0.35,
                        outer_angle: 0.75,
                        radius: LightShape::DEFAULT_RADIUS,
                    },
                    _ => LightShape::Rect {
                        direction: Vec3::NEG_Y,
                        width_axis: Vec3::X,
                        width: 1.2,
                        height: 0.6,
                    },
                }
            };
            // Place the 24 shadowed lights across near, mid, and far distances in front of the camera.
            let pos = if casts_shadow {
                let col = (i % 6) as f32 - 2.5;
                let row = (i / 6) as f32;
                Vec3::new(col * 5.2, 2.8 + (i % 3) as f32 * 0.6, 12.0 - row * 9.0)
            } else {
                Vec3::new(x, y, z)
            };
            scene.add_light(
                &ctx.device,
                &ctx.queue,
                Light {
                    position: pos,
                    shape,
                    color,
                    intensity: if casts_shadow { 18.0 } else { 7.5 },
                    range: if casts_shadow { 12.0 } else { 6.5 },
                    casts_shadow,
                    ..Default::default()
                },
            )?;
        }

        // 128 OBB decals on floor and walls.
        let decal_base = scene.add_decal_image(procedural_decal_image(64))?;
        let decal_normal = scene.add_decal_image(procedural_normal_map(64))?;
        let decal_mr = scene.add_decal_image(procedural_mr_map(64, 0.3))?;
        for i in 0..128usize {
            let gx = (i % 16) as f32;
            let gz = (i / 16) as f32;
            let on_wall = i % 4 == 3;
            let (position, rotation, size) = if on_wall {
                let side = if i % 8 == 3 { -1.0 } else { 1.0 };
                (
                    Vec3::new(side * 23.4, 1.8 + (i % 3) as f32 * 0.8, -20.0 + gx * 2.5),
                    Quat::from_rotation_z(side * std::f32::consts::FRAC_PI_2),
                    Vec3::new(1.8, 0.6, 1.8),
                )
            } else {
                (
                    Vec3::new(-20.0 + gx * 2.6, 0.02, -18.0 + gz * 4.8),
                    Quat::from_rotation_y(i as f32 * 0.45),
                    Vec3::new(2.0, 0.5, 2.0),
                )
            };
            scene.add_decal(
                &ctx.device,
                &ctx.queue,
                Decal {
                    position,
                    rotation,
                    size,
                    normal: Some(decal_normal),
                    metallic_roughness: Some(decal_mr),
                    ..Decal::new(decal_base)
                },
            )?;
        }

        let settings = Settings {
            preset: RenderPreset::High,
            scene_resolution: SceneResolution::Full,
            antialiasing: Antialiasing::Taa,
            shadow_quality: ShadowQuality::High,
            soft_shadows: SoftShadows::On,
            ambient_occlusion: AmbientOcclusionQuality::Medium,
            screen_space_reflections: ScreenSpaceReflections::Off,
            atmosphere: false,
            hardware_ray_tracing: ctx.hardware_rt,
            ..Settings::default()
        };

        let mut view = View::new(
            &ctx.renderer,
            &ctx.device,
            &ctx.queue,
            ctx.output_format,
            ctx.size,
            1.0,
            &settings,
        )?;

        let size = ctx.size;
        measure_case(
            ctx,
            "many-lights-pcss",
            &mut scene,
            &mut view,
            &settings,
            warmup,
            frames,
            true,
            |frame_index, _scene, _device, _queue| {
                let t = frame_index as f32 / 60.0;
                let eye = Vec3::new(4.0 * (t * 0.5).sin(), 4.2, 21.0 - t * 1.2);
                let target = Vec3::new(0.0, 1.5, -8.0);
                let mut input = FrameInput::new(look_camera(eye, target, size, 60.0));
                input.camera_cut = frame_index == 0;
                input.elapsed_seconds = f64::from(t);
                input.hemisphere_light = HemisphereLight {
                    sky_color: [0.06, 0.08, 0.14],
                    ground_color: [0.02, 0.02, 0.03],
                    intensity: 0.25,
                };
                input.backdrop = Backdrop::Color([0.02, 0.03, 0.06]);
                Ok((input, false))
            },
        )
    }

    // -------------------------------------------------------------------------
    // Case 4: shadow-cascades-instanced
    // 3,000 static multi-section (>128 tris/section) props + 200 moving + 32 churned every other frame

    fn run_shadow_cascades_instanced(
        ctx: &mut Context,
        name: &'static str,
        static_only: bool,
        soft_shadows: SoftShadows,
        warmup: usize,
        frames: usize,
    ) -> Result<CaseResult, Box<dyn Error>> {
        let mut scene = Scene::new(&ctx.device, &ctx.queue);

        // Ground plane (140m x 140m).
        let ground = empty_asset(
            vec![cuboid(
                Vec3::new(0.0, -0.25, 0.0),
                Vec3::new(140.0, 0.5, 140.0),
                0,
            )],
            vec![simple_material([0.24, 0.28, 0.22], 0.0, 0.85)],
            Vec::new(),
        );
        let ground_id = scene.add_asset(&ctx.device, &ctx.queue, ground)?.model;
        scene.add_instance(
            &ctx.device,
            &ctx.queue,
            InstanceState::new(ground_id),
            Mobility::Static,
        )?;

        // Two multi-section procedural props: each section has 6 faces * 4*4 quads * 2 tris = 192 triangles (>128).
        let prop_models = [
            empty_asset(
                vec![
                    cuboid_subdiv(Vec3::new(0.0, 0.75, 0.0), Vec3::new(0.9, 1.5, 0.9), 4, 0),
                    cuboid_subdiv(Vec3::new(0.0, 1.85, 0.0), Vec3::new(0.55, 0.7, 0.55), 4, 1),
                ],
                vec![
                    simple_material([0.52, 0.48, 0.44], 0.05, 0.65),
                    simple_material([0.25, 0.55, 0.72], 0.7, 0.28),
                ],
                Vec::new(),
            ),
            empty_asset(
                vec![
                    cuboid_subdiv(Vec3::new(0.0, 1.1, 0.0), Vec3::new(0.5, 2.2, 0.5), 4, 0),
                    cuboid_subdiv(Vec3::new(0.0, 2.4, 0.0), Vec3::new(1.1, 0.4, 1.1), 4, 1),
                ],
                vec![
                    simple_material([0.36, 0.34, 0.38], 0.85, 0.32),
                    simple_material([0.82, 0.52, 0.26], 0.1, 0.5),
                ],
                Vec::new(),
            ),
        ]
        .into_iter()
        .map(|a| Ok(scene.add_asset(&ctx.device, &ctx.queue, a)?.model))
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;

        let mut still_props: VecDeque<(InstanceId, InstanceState)> = VecDeque::with_capacity(3000);
        for i in 0..3000usize {
            let col = i % 60;
            let row = i / 60;
            let x = -58.0 + col as f32 * 1.96;
            let z = -58.0 + row as f32 * 2.35;
            let state = InstanceState {
                pose: Mat4::from_translation(Vec3::new(x, 0.0, z))
                    * Mat4::from_rotation_y((i as f32) * 0.31),
                ..InstanceState::new(prop_models[i % prop_models.len()])
            };
            let id = scene.add_instance(&ctx.device, &ctx.queue, state, Mobility::Static)?;
            still_props.push_back((id, state));
        }

        let mut moving_props: Vec<(InstanceId, Vec3, InstanceState)> = Vec::with_capacity(200);
        for i in 0..200usize {
            let col = i % 20;
            let row = i / 20;
            let base_pos = Vec3::new(-38.0 + col as f32 * 4.0, 0.0, -30.0 + row as f32 * 4.5);
            let state = InstanceState {
                pose: Mat4::from_translation(base_pos),
                ..InstanceState::new(prop_models[i % prop_models.len()])
            };
            let id = scene.add_instance(
                &ctx.device,
                &ctx.queue,
                state,
                if static_only {
                    Mobility::Static
                } else {
                    Mobility::Moving
                },
            )?;
            moving_props.push((id, base_pos, state));
        }

        let settings = Settings {
            preset: RenderPreset::High,
            scene_resolution: SceneResolution::Full,
            antialiasing: Antialiasing::Taa,
            shadow_quality: ShadowQuality::High,
            soft_shadows,
            ambient_occlusion: AmbientOcclusionQuality::Off,
            screen_space_reflections: ScreenSpaceReflections::Off,
            atmosphere: false,
            hardware_ray_tracing: ctx.hardware_rt,
            ..Settings::default()
        };

        let mut view = View::new(
            &ctx.renderer,
            &ctx.device,
            &ctx.queue,
            ctx.output_format,
            ctx.size,
            1.0,
            &settings,
        )?;

        let size = ctx.size;
        measure_case(
            ctx,
            name,
            &mut scene,
            &mut view,
            &settings,
            warmup,
            frames,
            true,
            |frame_index, scene, device, queue| {
                let t = frame_index as f32 / 60.0;
                if !static_only {
                    for (idx, (id, base_pos, state)) in moving_props.iter_mut().enumerate() {
                        let angle = t * 1.6 + idx as f32 * 0.25;
                        state.pose = Mat4::from_translation(
                            *base_pos + Vec3::new(0.4 * angle.cos(), 0.0, 0.4 * angle.sin()),
                        ) * Mat4::from_rotation_y(angle);
                        scene.set_instance(queue, *id, *state)?;
                    }
                }
                let churn = !static_only && frame_index >= 2 && frame_index % 2 == 0;
                if churn {
                    for _ in 0..32 {
                        if let Some((id, state)) = still_props.pop_front() {
                            scene.remove_instance(id)?;
                            let new_id =
                                scene.add_instance(device, queue, state, Mobility::Static)?;
                            still_props.push_back((new_id, state));
                        }
                    }
                }
                let eye = Vec3::new(28.0 * (t * 0.2).sin(), 18.0, 48.0 - t * 2.0);
                let target = Vec3::new(0.0, 1.5, -10.0);
                let mut input = FrameInput::new(look_camera(eye, target, size, 55.0));
                input.camera_cut = frame_index == 0;
                input.elapsed_seconds = f64::from(t);
                input.directional_lights[0] = Some(DirectionalLight {
                    direction: Vec3::new(0.45, -0.82, -0.35).normalize(),
                    color: [1.0, 0.93, 0.84],
                    illuminance: 3.4,
                    shadow: Some(DirectionalShadow {
                        distance: 130.0,
                        cascades: 4,
                    }),
                    ..Default::default()
                });
                input.hemisphere_light = HemisphereLight {
                    sky_color: [0.3, 0.42, 0.62],
                    ground_color: [0.12, 0.1, 0.08],
                    intensity: 0.45,
                };
                input.backdrop = Backdrop::Color([0.22, 0.38, 0.65]);
                Ok((input, churn))
            },
        )
    }

    // -------------------------------------------------------------------------
    // Case 5: dynamic-gi-interior
    // Two-cascade DDGI (12x6x12 fine + 16x8x16 coarse, DynamicGiQuality::High)

    fn run_dynamic_gi_interior(
        ctx: &mut Context,
        warmup: usize,
        frames: usize,
    ) -> Result<CaseResult, Box<dyn Error>> {
        let mut scene = Scene::new(&ctx.device, &ctx.queue);
        let env = scene.add_environment(&ctx.device, &ctx.queue, &constant_sky_env())?;

        // Coloured interior room (16m x 5m x 16m) with sunlit window and bounce dividers.
        let half = 8.0f32;
        let height = 5.0f32;
        let wall = 0.3f32;
        let room_asset = empty_asset(
            vec![
                cuboid(
                    Vec3::new(0.0, -wall * 0.5, 0.0),
                    Vec3::new(half * 2.0 + wall * 2.0, wall, half * 2.0 + wall * 2.0),
                    0,
                ),
                cuboid(
                    Vec3::new(0.0, height + wall * 0.5, 0.0),
                    Vec3::new(half * 2.0 + wall * 2.0, wall, half * 2.0 + wall * 2.0),
                    0,
                ),
                cuboid(
                    Vec3::new(0.0, height * 0.5, -half - wall * 0.5),
                    Vec3::new(half * 2.0, height, wall),
                    1,
                ),
                cuboid(
                    Vec3::new(0.0, height * 0.5, half + wall * 0.5),
                    Vec3::new(half * 2.0, height, wall),
                    1,
                ),
                // Green right wall.
                cuboid(
                    Vec3::new(half + wall * 0.5, height * 0.5, 0.0),
                    Vec3::new(wall, height, half * 2.0 + wall * 2.0),
                    2,
                ),
                // Red left wall with sunlit window.
                cuboid(
                    Vec3::new(-half - wall * 0.5, 0.6, 0.0),
                    Vec3::new(wall, 1.2, half * 2.0 + wall * 2.0),
                    3,
                ),
                cuboid(
                    Vec3::new(-half - wall * 0.5, 4.3, 0.0),
                    Vec3::new(wall, 1.4, half * 2.0 + wall * 2.0),
                    3,
                ),
                cuboid(
                    Vec3::new(-half - wall * 0.5, 2.4, -5.2),
                    Vec3::new(wall, 2.4, 5.8),
                    3,
                ),
                cuboid(
                    Vec3::new(-half - wall * 0.5, 2.4, 5.2),
                    Vec3::new(wall, 2.4, 5.8),
                    3,
                ),
                // Interior bounce baffles / pillars.
                cuboid(Vec3::new(-2.4, 1.8, -2.5), Vec3::new(0.5, 3.6, 3.2), 4),
                cuboid(Vec3::new(2.8, 1.8, -1.0), Vec3::new(0.5, 3.6, 3.4), 1),
                cuboid(Vec3::new(0.0, 0.6, -4.5), Vec3::new(2.6, 1.2, 1.6), 4),
            ],
            vec![
                simple_material([0.62, 0.62, 0.60], 0.0, 0.85),
                simple_material([0.78, 0.78, 0.76], 0.0, 0.88),
                simple_material([0.12, 0.62, 0.18], 0.0, 0.88),
                simple_material([0.76, 0.12, 0.10], 0.0, 0.88),
                simple_material([0.15, 0.34, 0.78], 0.0, 0.82),
            ],
            Vec::new(),
        );
        let room_id = scene.add_asset(&ctx.device, &ctx.queue, room_asset)?.model;
        scene.add_instance(
            &ctx.device,
            &ctx.queue,
            InstanceState::new(room_id),
            Mobility::Static,
        )?;

        // Moving boxes oscillating through the interior.
        let box_colors = [
            [0.85, 0.82, 0.75],
            [0.20, 0.45, 0.85],
            [0.85, 0.55, 0.18],
            [0.25, 0.78, 0.42],
        ];
        let mut moving_boxes = Vec::new();
        for (i, color) in box_colors.into_iter().enumerate() {
            let model = scene
                .add_asset(
                    &ctx.device,
                    &ctx.queue,
                    empty_asset(
                        vec![cuboid(Vec3::ZERO, Vec3::splat(0.95), 0)],
                        vec![simple_material(color, 0.05, 0.5)],
                        Vec::new(),
                    ),
                )?
                .model;
            let state = InstanceState::new(model);
            let id = scene.add_instance(&ctx.device, &ctx.queue, state, Mobility::Moving)?;
            moving_boxes.push((id, state, i));
        }

        // Local lights & decals inside the interior.
        for i in 0..8usize {
            let angle = i as f32 * std::f32::consts::TAU / 8.0;
            scene.add_light(
                &ctx.device,
                &ctx.queue,
                Light {
                    position: Vec3::new(angle.cos() * 4.8, 3.9, angle.sin() * 4.8),
                    shape: LightShape::Point { radius: 0.08 },
                    color: if i % 2 == 0 {
                        [1.0, 0.78, 0.52]
                    } else {
                        [0.62, 0.82, 1.0]
                    },
                    intensity: 16.0,
                    range: 9.0,
                    casts_shadow: i < 2,
                    ..Default::default()
                },
            )?;
        }
        let decal_img = scene.add_decal_image(procedural_decal_image(64))?;
        for i in 0..16usize {
            let gx = (i % 4) as f32 - 1.5;
            let gz = (i / 4) as f32 - 1.5;
            scene.add_decal(
                &ctx.device,
                &ctx.queue,
                Decal {
                    position: Vec3::new(gx * 3.0, 0.02, gz * 3.0),
                    size: Vec3::new(1.5, 0.4, 1.5),
                    ..Decal::new(decal_img)
                },
            )?;
        }

        // Two-cascade DDGI: 12x6x12 fine + 16x8x16 coarse (finest first).
        let coarse_probes = [16u32, 8, 16];
        let coarse_span = Vec3::new(half * 2.0 + wall, height + wall, half * 2.0 + wall);
        let coarse_spacing = coarse_span / (Vec3::new(15.0, 7.0, 15.0));
        let coarse = DynamicGiVolume {
            origin: Vec3::new(-half - wall * 0.5, -wall * 0.5, -half - wall * 0.5),
            spacing: coarse_spacing,
            probes: coarse_probes,
        };
        let fine_probes = [12u32, 6, 12];
        let fine_spacing = coarse_spacing * 0.5;
        let fine_extent = fine_spacing * Vec3::new(11.0, 5.0, 11.0);
        let fine = DynamicGiVolume {
            origin: Vec3::new(-fine_extent.x * 0.5, 0.3, -fine_extent.z * 0.5 - 1.0),
            spacing: fine_spacing,
            probes: fine_probes,
        };
        scene.set_dynamic_gi_volumes(&ctx.device, &[fine, coarse])?;

        let settings = Settings {
            preset: RenderPreset::High,
            scene_resolution: SceneResolution::Full,
            antialiasing: Antialiasing::Taa,
            dynamic_gi: DynamicGiQuality::High,
            ambient_occlusion: AmbientOcclusionQuality::High,
            shadow_quality: ShadowQuality::High,
            soft_shadows: SoftShadows::On,
            screen_space_reflections: ScreenSpaceReflections::Off,
            atmosphere: false,
            hardware_ray_tracing: ctx.hardware_rt,
            ..Settings::default()
        };

        let mut view = View::new(
            &ctx.renderer,
            &ctx.device,
            &ctx.queue,
            ctx.output_format,
            ctx.size,
            1.0,
            &settings,
        )?;

        let size = ctx.size;
        measure_case(
            ctx,
            "dynamic-gi-interior",
            &mut scene,
            &mut view,
            &settings,
            warmup,
            frames,
            true,
            |frame_index, scene, _device, queue| {
                let t = frame_index as f32 / 60.0;
                for (id, state, i) in &mut moving_boxes {
                    let phase = t * 1.1 + *i as f32 * 1.57;
                    state.pose = Mat4::from_translation(Vec3::new(
                        phase.cos() * 3.2,
                        1.0 + 0.35 * (phase * 1.7).sin(),
                        phase.sin() * 3.0 - 1.0,
                    )) * Mat4::from_rotation_y(phase * 0.8);
                    scene.set_instance(queue, *id, *state)?;
                }
                let eye = Vec3::new(1.5 * (t * 0.4).sin(), 2.1, 6.2);
                let target = Vec3::new(0.0, 1.8, -2.5);
                let mut input = FrameInput::new(look_camera(eye, target, size, 60.0));
                input.camera_cut = frame_index == 0;
                input.elapsed_seconds = f64::from(t);
                input.environment = FrameEnvironment::Map(env);
                input.directional_lights[0] = Some(DirectionalLight {
                    direction: Vec3::new(0.85, -0.45, -0.25).normalize(),
                    color: [1.0, 0.94, 0.86],
                    illuminance: 6.0,
                    shadow: Some(DirectionalShadow {
                        distance: 32.0,
                        cascades: 2,
                    }),
                    ..Default::default()
                });
                input.hemisphere_light = HemisphereLight {
                    sky_color: [0.18, 0.24, 0.35],
                    ground_color: [0.06, 0.05, 0.04],
                    intensity: 0.2,
                };
                Ok((input, false))
            },
        )
    }

    // -------------------------------------------------------------------------
    // Case 6: reflections-transparent-fog
    // Programmable transmissive water (SSR receiver), planar mirror (Half),
    // glossy/rough WSR surfaces, FogQuality::High volumetric fog, mist,
    // masked sprites, glow, and localized heat distortion under Velvet.

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct WaterParams {
        waves: [[f32; 4]; 6],
        shape: [f32; 4],
        deep: [f32; 4],
        shallow: [f32; 4],
        absorption: [f32; 4],
    }

    fn bench_water_params() -> WaterParams {
        const CYCLES: [[f32; 2]; 6] = [
            [3.0, 1.0],
            [-2.0, 5.0],
            [6.0, -3.0],
            [1.0, 8.0],
            [-9.0, 4.0],
            [11.0, 7.0],
        ];
        const PERIOD: f32 = 64.0;
        let waves = CYCLES.map(|[m, n]| {
            let cycles = (m * m + n * n).sqrt();
            let wavelength = PERIOD / cycles;
            let k = std::f32::consts::TAU / wavelength;
            let speed = (9.81 / k).sqrt() / 3.0;
            [
                m / cycles,
                n / cycles,
                wavelength,
                (speed * 3600.0 / wavelength).round(),
            ]
        });
        let absorption = [0.45f32, 0.8, 0.75].map(|c| -c.ln() / 3.0);
        WaterParams {
            waves,
            shape: [0.45, 0.004, 3.0, 0.0],
            deep: [0.55, 0.8, 0.85, 1.5],
            shallow: [0.95, 1.0, 0.97, 0.4],
            absorption: [absorption[0], absorption[1], absorption[2], 0.0],
        }
    }

    fn run_reflections_transparent_fog(
        ctx: &mut Context,
        warmup: usize,
        frames: usize,
    ) -> Result<CaseResult, Box<dyn Error>> {
        let mut scene = Scene::new(&ctx.device, &ctx.queue);

        // Shoreline, seabed, glossy & rough WSR pillars/blocks.
        let world_asset = empty_asset(
            vec![
                // Seabed beneath water.
                cuboid(Vec3::new(0.0, -2.0, -16.0), Vec3::new(60.0, 0.4, 48.0), 0),
                // Near shore & far shore.
                cuboid(Vec3::new(0.0, 0.0, 6.0), Vec3::new(60.0, 1.2, 12.0), 0),
                cuboid(Vec3::new(0.0, 1.5, -36.0), Vec3::new(60.0, 5.0, 14.0), 0),
                // Glossy metallic WSR pillars (low roughness) + satin/rough WSR panels.
                cuboid(Vec3::new(-7.5, 2.2, -10.0), Vec3::new(1.8, 4.4, 1.8), 1),
                cuboid(Vec3::new(7.5, 2.2, -10.0), Vec3::new(1.8, 4.4, 1.8), 2),
                cuboid(Vec3::new(-4.5, 1.6, -20.0), Vec3::new(2.2, 3.2, 2.2), 1),
                cuboid(Vec3::new(4.5, 1.6, -20.0), Vec3::new(2.2, 3.2, 2.2), 2),
                // Mirror backing wall.
                cuboid(Vec3::new(-5.2, 2.2, -8.3), Vec3::new(4.4, 3.2, 0.3), 0),
            ],
            vec![
                simple_material([0.36, 0.38, 0.40], 0.0, 0.78),
                simple_material([0.82, 0.85, 0.90], 0.95, 0.12),
                simple_material([0.75, 0.55, 0.42], 0.65, 0.38),
            ],
            Vec::new(),
        );
        let world_id = scene.add_asset(&ctx.device, &ctx.queue, world_asset)?.model;
        scene.add_instance(
            &ctx.device,
            &ctx.queue,
            InstanceState::new(world_id),
            Mobility::Static,
        )?;

        // Planar mirror (PlanarReflections::Half).
        let mirror_pos = Vec3::new(-5.2, 2.2, -8.0);
        let mirror_asset = empty_asset(
            vec![rectangle(mirror_pos, Vec3::Z, Vec3::X, [3.8, 2.6], 1.0, 0)],
            vec![simple_material([0.96, 0.96, 0.98], 1.0, 0.02)],
            Vec::new(),
        );
        let mirror_ids = scene.add_asset(&ctx.device, &ctx.queue, mirror_asset)?;
        scene.add_instance(
            &ctx.device,
            &ctx.queue,
            InstanceState::new(mirror_ids.model),
            Mobility::Static,
        )?;
        let reflector = scene.add_planar_reflector(PlanarReflector::new(mirror_pos, Vec3::Z))?;
        let mirror_mat = scene.material(mirror_ids.materials[0])?;
        scene.set_material(
            &ctx.queue,
            mirror_ids.materials[0],
            SurfaceMaterial {
                planar_reflector: Some(reflector),
                ..mirror_mat
            },
        )?;

        // Moving colourful buoy/beacon reflected in WSR, SSR, and the planar mirror.
        let buoy_asset = empty_asset(
            vec![cuboid(
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.4, 2.0, 1.4),
                0,
            )],
            vec![Material {
                name: "buoy".into(),
                base: [0.95, 0.35, 0.15, 1.0],
                emissive: [1.6, 0.45, 0.12],
                metallic: 0.2,
                roughness: 0.25,
                ..Default::default()
            }],
            Vec::new(),
        );
        let buoy_model = scene.add_asset(&ctx.device, &ctx.queue, buoy_asset)?.model;
        let mut buoy_state = InstanceState::new(buoy_model);
        let buoy_id = scene.add_instance(&ctx.device, &ctx.queue, buoy_state, Mobility::Moving)?;

        // Programmable transmissive Gerstner water surface (SSR receiver).
        let water_shader = scene.add_shader(ShaderSource {
            wgsl: include_str!("support/gerstner.wgsl").into(),
            label: "bench gerstner water".into(),
        })?;
        let water_mat_id = scene.add_materials(
            &ctx.device,
            &ctx.queue,
            &[Material {
                name: "bench water".into(),
                base: [1.0; 4],
                alpha: AlphaMode::Blend {
                    receives_screen_space_reflections: true,
                    keeps_specular: true,
                },
                casts_directional_shadow: false,
                ior: 1.33,
                transmission: 1.0,
                thickness: 1.0,
                attenuation_distance: 3.0,
                attenuation_color: [0.45, 0.8, 0.75],
                roughness: 0.05,
                metallic: 0.0,
                normal_texture: Some(MaterialTexture::new(0)),
                normal_layers: Some([
                    NormalLayer {
                        velocity: [0.05, 0.02],
                        scale: 1.0,
                        strength: 0.9,
                    },
                    NormalLayer {
                        velocity: [-0.03, 0.06],
                        scale: 2.3,
                        strength: 0.55,
                    },
                ]),
                ..Default::default()
            }],
            &[procedural_normal_map(128)],
        )?[0];
        let water_surface = SurfaceMaterial {
            shader: Some(MaterialShader {
                shader: water_shader,
                displacement_bound: 0.35,
            }),
            ..scene.material(water_mat_id)?
        };
        scene.set_material(&ctx.queue, water_mat_id, water_surface)?;
        let params = bench_water_params();
        scene.set_shader_parameters(&ctx.queue, water_mat_id, bytemuck::bytes_of(&params))?;

        let grid_n = 36u32;
        let mut water_verts = Vec::with_capacity(((grid_n + 1) * (grid_n + 1)) as usize);
        let mut water_data = Vec::with_capacity(water_verts.capacity());
        for j in 0..=grid_n {
            for i in 0..=grid_n {
                let x = -24.0 + (i as f32 / grid_n as f32) * 48.0;
                let z = 1.0 - (j as f32 / grid_n as f32) * 32.0;
                water_verts.push(vertex(
                    Vec3::new(x, 0.0, z),
                    Vec3::Y,
                    [x / 12.0, -z / 12.0],
                    Vec3::X,
                ));
                water_data.push([1.0, 0.0, 0.0, 0.0]);
            }
        }
        let mut water_indices = Vec::with_capacity((grid_n * grid_n * 6) as usize);
        let stride = grid_n + 1;
        for j in 0..grid_n {
            for i in 0..grid_n {
                let a = j * stride + i;
                water_indices.extend([a, a + stride, a + 1, a + 1, a + stride, a + stride + 1]);
            }
        }
        let water_prepared = PreparedModel::with_shader_data(
            vec![ModelMesh {
                vertices: water_verts,
                indices: water_indices,
                material: water_mat_id,
                deformation: Default::default(),
            }],
            vec![water_data],
        )?;
        let water_model = scene.add_model(&ctx.device, &ctx.queue, water_prepared)?;
        scene.add_instance(
            &ctx.device,
            &ctx.queue,
            InstanceState::new(water_model),
            Mobility::Static,
        )?;

        // Volumetric fog volumes, mist billboards, masked sprites, glow, and localized heat distortion.
        scene.update_fog_volumes(
            &ctx.device,
            &ctx.queue,
            &[
                FogVolume {
                    center: Vec3::new(0.0, 1.5, -14.0),
                    size: Vec3::new(22.0, 3.5, 16.0),
                    density: 0.035,
                    albedo: [0.85, 0.9, 0.95],
                    edge_fade: 0.35,
                    ..Default::default()
                },
                FogVolume {
                    center: Vec3::new(6.0, 2.0, -22.0),
                    size: Vec3::new(10.0, 4.0, 10.0),
                    density: 0.045,
                    albedo: [0.95, 0.88, 0.78],
                    edge_fade: 0.3,
                    ..Default::default()
                },
            ],
        )?;

        let mist_positions: Vec<[f32; 3]> = (0..48)
            .map(|i| {
                let gx = (i % 8) as f32 - 3.5;
                let gz = (i / 8) as f32;
                [gx * 4.2, 0.7 + (i % 3) as f32 * 0.4, -3.0 - gz * 4.5]
            })
            .collect();
        scene.update_mist(&ctx.device, &mist_positions)?;

        let sprite_img =
            scene.add_sprite_image(&ctx.device, &ctx.queue, &procedural_sprite_image(64))?;
        let masked_batch = scene.add_sprite_batch(&SpriteBatch {
            facing: SpriteFacing::Axis(Vec3::Y),
            blend: SpriteBlend::Masked { cutoff: 0.5 },
            sizing: SpriteSizing::World,
            ..SpriteBatch::new(sprite_img)
        })?;
        let sprites: Vec<Sprite> = (0..64)
            .map(|i| {
                let side = if i % 2 == 0 { -1.0 } else { 1.0 };
                let x = side * (9.5 + (i % 5) as f32 * 1.4);
                let z = -2.0 - (i / 2) as f32 * 0.95;
                Sprite::new(Vec3::new(x, 1.1, z), Vec2::new(1.4, 2.0))
            })
            .collect();
        scene.set_sprites(&ctx.device, &ctx.queue, masked_batch, &sprites)?;

        // Additive glow ribbons over the shoreline.
        let mut glow_verts = Vec::new();
        for i in 0..8 {
            let x = -7.0 + i as f32 * 2.0;
            let z = -12.0 - (i % 3) as f32 * 3.0;
            let p0 = [x - 0.5, 0.3, z];
            let p1 = [x + 0.5, 0.3, z];
            let p2 = [x + 0.4, 2.6, z];
            let p3 = [x - 0.4, 2.6, z];
            let make = |position, uv| Glow {
                position,
                color: [1.4, 0.65, 0.25, 0.7],
                uv,
                kind: GlowKind::Tapered {
                    profile: GlowProfile::default(),
                },
                soft_distance: 0.6,
            };
            glow_verts.extend([
                make(p0, [0.0, 0.0]),
                make(p1, [1.0, 0.0]),
                make(p2, [1.0, 1.0]),
                make(p0, [0.0, 0.0]),
                make(p2, [1.0, 1.0]),
                make(p3, [0.0, 1.0]),
            ]);
        }
        scene.update_effects(
            &ctx.device,
            &ctx.queue,
            &[sgl_3d::effects::GlowBatch::new(&glow_verts)],
        )?;

        // Localized heat distortion plume near the shoreline beacon.
        let heat_verts = [
            HeatDistortion {
                position: [2.2, 0.4, -7.5],
                displacement: [8.0, -6.0],
                weight: 0.0,
            },
            HeatDistortion {
                position: [4.2, 0.4, -7.5],
                displacement: [-8.0, -6.0],
                weight: 0.0,
            },
            HeatDistortion {
                position: [3.2, 2.8, -7.5],
                displacement: [4.0, -10.0],
                weight: 0.85,
            },
            HeatDistortion {
                position: [2.4, 0.8, -7.2],
                displacement: [-6.0, -8.0],
                weight: 0.75,
            },
            HeatDistortion {
                position: [4.0, 0.8, -7.2],
                displacement: [6.0, -8.0],
                weight: 0.75,
            },
            HeatDistortion {
                position: [3.2, 3.2, -7.2],
                displacement: [0.0, -4.0],
                weight: 0.0,
            },
        ];
        scene.update_heat_distortion(&ctx.queue, &heat_verts)?;

        // Local lights that scatter in the volumetric fog.
        for i in 0..6usize {
            let x = -10.0 + i as f32 * 4.0;
            scene.add_light(
                &ctx.device,
                &ctx.queue,
                Light {
                    position: Vec3::new(x, 2.8, -11.0 - (i % 2) as f32 * 6.0),
                    shape: LightShape::Point { radius: 0.1 },
                    color: [1.0, 0.75, 0.45],
                    intensity: 28.0,
                    range: 14.0,
                    fog_energy: 1.5,
                    casts_shadow: i < 2,
                    ..Default::default()
                },
            )?;
        }

        let settings = Settings {
            preset: RenderPreset::High,
            scene_resolution: SceneResolution::Full,
            antialiasing: Antialiasing::Taa,
            screen_space_reflections: ScreenSpaceReflections::Full,
            reflection_method: ReflectionMethod::Velvet,
            world_space_reflections: WorldSpaceReflections::Moving,
            planar_reflections: PlanarReflections::Half,
            atmosphere: true,
            fog_quality: FogQuality::High,
            fog_filter: true,
            heat_distortion: true,
            ambient_occlusion: AmbientOcclusionQuality::Medium,
            shadow_quality: ShadowQuality::High,
            soft_shadows: SoftShadows::On,
            hardware_ray_tracing: ctx.hardware_rt,
            ..Settings::default()
        };

        let mut view = View::new(
            &ctx.renderer,
            &ctx.device,
            &ctx.queue,
            ctx.output_format,
            ctx.size,
            1.0,
            &settings,
        )?;

        let size = ctx.size;
        measure_case(
            ctx,
            "reflections-transparent-fog",
            &mut scene,
            &mut view,
            &settings,
            warmup,
            frames,
            true,
            |frame_index, scene, _device, queue| {
                let t = frame_index as f32 / 60.0;
                buoy_state.pose = Mat4::from_translation(Vec3::new(
                    2.5 * (t * 0.8).sin(),
                    0.4 + 0.2 * (t * 2.0).cos(),
                    -4.5 + 1.2 * (t * 0.6).cos(),
                )) * Mat4::from_rotation_y(t * 0.7);
                scene.set_instance(queue, buoy_id, buoy_state)?;

                let eye = Vec3::new(1.5 * (t * 0.45).sin(), 2.8, 5.2);
                let target = Vec3::new(-0.8, 1.3, -14.0);
                let mut input = FrameInput::new(look_camera(eye, target, size, 58.0));
                input.camera_cut = frame_index == 0;
                input.elapsed_seconds = f64::from(t);
                input.environment = FrameEnvironment::Sky(Sky::default());
                input.atmosphere = true;
                input.fog = Fog {
                    density: 0.014,
                    albedo: [0.82, 0.88, 0.94],
                    anisotropy: 0.45,
                    ambient: 0.25,
                    height: 6.0,
                    height_falloff: 0.25,
                    length: 48.0,
                    start: 1.0,
                    sky_affect: 0.65,
                };
                input.mist = Mist {
                    thin_color: [0.55, 0.68, 0.78],
                    dense_color: [0.80, 0.88, 0.94],
                    opacity: 0.35,
                    width: 4.5,
                    height: 2.2,
                    ..Mist::default()
                };
                input.directional_lights[0] = Some(DirectionalLight {
                    direction: Vec3::new(0.42, -0.55, -0.72).normalize(),
                    color: [1.0, 0.90, 0.78],
                    illuminance: 3.8,
                    fog_energy: 1.2,
                    shadow: Some(DirectionalShadow {
                        distance: 64.0,
                        cascades: 3,
                    }),
                    ..Default::default()
                });
                input.hemisphere_light = HemisphereLight {
                    sky_color: [0.28, 0.40, 0.60],
                    ground_color: [0.08, 0.10, 0.12],
                    intensity: 0.4,
                };
                Ok((input, false))
            },
        )
    }

    // -------------------------------------------------------------------------
    // Case 7: skinned-post-fx (timed + untimed)
    // 32 skinned + morphing procedural characters with bloom, DoF High, MotionBlur Full, SMAA

    fn procedural_character_glb() -> Vec<u8> {
        procedural_character_glb_sized(20, 14)
    }

    fn procedural_character_glb_sized(rings: u32, segments: u32) -> Vec<u8> {
        const BONES: u32 = 6;
        const HEIGHT: f32 = 2.1;

        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut joints: Vec<[u16; 4]> = Vec::new();
        let mut weights = Vec::new();
        let mut bulge = Vec::new();

        for ring in 0..=rings {
            let h = ring as f32 / rings as f32;
            let bone = h * (BONES - 1) as f32;
            let lower = (bone.floor() as u16).min(BONES as u16 - 2);
            let blend = bone - f32::from(lower);
            let radius = 0.28 * (1.0 - 0.55 * h);
            for seg in 0..segments {
                let angle = seg as f32 / segments as f32 * std::f32::consts::TAU;
                let normal = Vec3::new(angle.cos(), 0.0, angle.sin());
                positions.push((normal * radius + Vec3::Y * h * HEIGHT).to_array());
                normals.push(normal.to_array());
                joints.push([lower, lower + 1, 0, 0]);
                weights.push([1.0 - blend, blend, 0.0, 0.0]);
                let swell = (h * std::f32::consts::PI).sin().powi(2);
                bulge.push((normal * 0.14 * swell).to_array());
            }
        }
        let mut indices: Vec<u32> = Vec::new();
        for ring in 0..rings {
            for seg in 0..segments {
                let a = ring * segments + seg;
                let b = ring * segments + (seg + 1) % segments;
                indices.extend([a, a + segments, b, b, a + segments, b + segments]);
            }
        }
        let inverse_binds: Vec<[f32; 16]> = (0..BONES)
            .map(|bone| {
                Mat4::from_translation(Vec3::Y * -(bone as f32) * HEIGHT / (BONES - 1) as f32)
                    .to_cols_array()
            })
            .collect();
        let times = [0.0f32, 1.0, 2.0];
        let bend = |angle: f32| Quat::from_rotation_z(angle).to_array();
        let rotations = [bend(-0.22), bend(0.28), bend(-0.22)];
        let swells = [0.0f32, 1.0, 0.0];

        let mut bin: Vec<u8> = Vec::new();
        let mut views = Vec::new();
        let mut accessors = Vec::new();
        let mut add =
            |bytes: &[u8], component: u32, kind: &str, count: usize, bounds: Option<[Vec3; 2]>| {
                views.push(json!({
                    "buffer": 0,
                    "byteOffset": bin.len(),
                    "byteLength": bytes.len()
                }));
                bin.extend_from_slice(bytes);
                let mut accessor = json!({
                    "bufferView": views.len() - 1,
                    "componentType": component,
                    "count": count,
                    "type": kind
                });
                if let Some([min, max]) = bounds {
                    accessor["min"] = json!(min.to_array());
                    accessor["max"] = json!(max.to_array());
                }
                accessors.push(accessor);
                accessors.len() - 1
            };
        let bounds = |pts: &[[f32; 3]]| {
            let min = pts
                .iter()
                .fold(Vec3::INFINITY, |m, p| m.min(Vec3::from(*p)));
            let max = pts
                .iter()
                .fold(Vec3::NEG_INFINITY, |m, p| m.max(Vec3::from(*p)));
            Some([min, max])
        };

        let count = positions.len();
        let pos_acc = add(
            bytemuck::cast_slice(&positions),
            5126,
            "VEC3",
            count,
            bounds(&positions),
        );
        let norm_acc = add(bytemuck::cast_slice(&normals), 5126, "VEC3", count, None);
        let joint_acc = add(bytemuck::cast_slice(&joints), 5123, "VEC4", count, None);
        let weight_acc = add(bytemuck::cast_slice(&weights), 5126, "VEC4", count, None);
        let swell_acc = add(
            bytemuck::cast_slice(&bulge),
            5126,
            "VEC3",
            count,
            bounds(&bulge),
        );
        let idx_acc = add(
            bytemuck::cast_slice(&indices),
            5125,
            "SCALAR",
            indices.len(),
            None,
        );
        let inv_acc = add(
            bytemuck::cast_slice(&inverse_binds),
            5126,
            "MAT4",
            inverse_binds.len(),
            None,
        );
        let time_acc = add(
            bytemuck::cast_slice(&times),
            5126,
            "SCALAR",
            times.len(),
            None,
        );
        let rot_acc = add(
            bytemuck::cast_slice(&rotations),
            5126,
            "VEC4",
            rotations.len(),
            None,
        );
        let morph_acc = add(
            bytemuck::cast_slice(&swells),
            5126,
            "SCALAR",
            swells.len(),
            None,
        );

        let mut nodes = vec![json!({"name": "character", "mesh": 0, "skin": 0})];
        for bone in 0..BONES {
            let mut node = json!({"name": format!("bone_{bone}")});
            if bone > 0 {
                node["translation"] = json!([0.0, HEIGHT / (BONES - 1) as f32, 0.0]);
            }
            if bone + 1 < BONES {
                node["children"] = json!([bone + 2]);
            }
            nodes.push(node);
        }
        let bones: Vec<u32> = (1..=BONES).collect();
        let mut channels: Vec<_> = (0..BONES - 1)
            .map(|bone| json!({"sampler": 0, "target": {"node": bone + 1, "path": "rotation"}}))
            .collect();
        channels.push(json!({"sampler": 1, "target": {"node": 0, "path": "weights"}}));

        let doc = json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": views,
            "accessors": accessors,
            "materials": [{
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.82, 0.34, 0.48, 1.0],
                    "metallicFactor": 0.15,
                    "roughnessFactor": 0.42
                },
                "emissiveFactor": [0.35, 0.12, 0.18]
            }],
            "meshes": [{
                "primitives": [{
                    "attributes": {
                        "POSITION": pos_acc,
                        "NORMAL": norm_acc,
                        "JOINTS_0": joint_acc,
                        "WEIGHTS_0": weight_acc
                    },
                    "indices": idx_acc,
                    "material": 0,
                    "targets": [{"POSITION": swell_acc}]
                }],
                "weights": [0.0]
            }],
            "skins": [{"joints": bones, "inverseBindMatrices": inv_acc}],
            "nodes": nodes,
            "animations": [{
                "name": "sway",
                "samplers": [
                    {"input": time_acc, "output": rot_acc},
                    {"input": time_acc, "output": morph_acc}
                ],
                "channels": channels
            }],
            "scenes": [{"nodes": [0, 1]}],
            "scene": 0
        });

        let mut json_bytes = serde_json::to_vec(&doc).expect("character glb json");
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let mut bytes = Vec::with_capacity(28 + json_bytes.len() + bin.len());
        for word in [
            0x4654_6c67u32,
            2,
            (28 + json_bytes.len() + bin.len()) as u32,
            json_bytes.len() as u32,
            0x4e4f_534a,
        ] {
            bytes.extend(word.to_le_bytes());
        }
        bytes.extend(json_bytes);
        bytes.extend((bin.len() as u32).to_le_bytes());
        bytes.extend(0x004e_4942u32.to_le_bytes());
        bytes.extend(bin);
        bytes
    }

    fn run_skinned_post_fx(
        ctx: &mut Context,
        warmup: usize,
        frames: usize,
        run_timed: bool,
        run_untimed: bool,
    ) -> Result<Vec<CaseResult>, Box<dyn Error>> {
        let mut scene = Scene::new(&ctx.device, &ctx.queue);

        let ground = empty_asset(
            vec![
                cuboid(Vec3::new(0.0, -0.25, 0.0), Vec3::new(36.0, 0.5, 36.0), 0),
                // Bright emissive background beacons to engage bloom & DoF bokeh.
                cuboid(Vec3::new(-6.0, 2.5, -14.0), Vec3::new(1.2, 5.0, 0.8), 1),
                cuboid(Vec3::new(0.0, 2.5, -14.0), Vec3::new(1.2, 5.0, 0.8), 1),
                cuboid(Vec3::new(6.0, 2.5, -14.0), Vec3::new(1.2, 5.0, 0.8), 1),
            ],
            vec![
                simple_material([0.28, 0.30, 0.34], 0.1, 0.65),
                Material {
                    name: "beacon".into(),
                    base: [1.0, 0.9, 0.7, 1.0],
                    emissive: [4.5, 3.2, 1.8],
                    metallic: 0.0,
                    roughness: 0.3,
                    ..Default::default()
                },
            ],
            Vec::new(),
        );
        let ground_id = scene.add_asset(&ctx.device, &ctx.queue, ground)?.model;
        scene.add_instance(
            &ctx.device,
            &ctx.queue,
            InstanceState::new(ground_id),
            Mobility::Static,
        )?;

        let character = asset::load_slice(&procedural_character_glb())?;
        let rig = character.rig.clone();
        let char_model = scene.add_asset(&ctx.device, &ctx.queue, character)?.model;

        let mut characters: Vec<(InstanceId, Vec3, InstanceState)> = Vec::with_capacity(32);
        for i in 0..32usize {
            let col = (i % 8) as f32 - 3.5;
            let row = (i / 8) as f32;
            let base = Vec3::new(col * 1.9, 0.0, 2.5 - row * 2.8);
            let state = InstanceState {
                pose: Mat4::from_translation(base),
                ..InstanceState::new(char_model)
            };
            let id = scene.add_instance(&ctx.device, &ctx.queue, state, Mobility::Moving)?;
            characters.push((id, base, state));
        }

        scene.add_light(
            &ctx.device,
            &ctx.queue,
            Light {
                position: Vec3::new(0.0, 4.5, 2.0),
                shape: LightShape::Point { radius: 0.15 },
                color: [1.0, 0.86, 0.72],
                intensity: 32.0,
                range: 18.0,
                casts_shadow: true,
                ..Default::default()
            },
        )?;

        let settings = Settings {
            preset: RenderPreset::High,
            scene_resolution: SceneResolution::Full,
            antialiasing: Antialiasing::Smaa,
            bloom: Bloom::On,
            depth_of_field: DepthOfField::High,
            motion_blur: MotionBlur::Full,
            ambient_occlusion: AmbientOcclusionQuality::Medium,
            screen_space_reflections: ScreenSpaceReflections::Off,
            shadow_quality: ShadowQuality::High,
            atmosphere: false,
            hardware_ray_tracing: ctx.hardware_rt,
            ..Settings::default()
        };

        let mut view = View::new(
            &ctx.renderer,
            &ctx.device,
            &ctx.queue,
            ctx.output_format,
            ctx.size,
            1.0,
            &settings,
        )?;

        let clip = &rig.clips[0];
        let mut pose = Pose::rest(&rig);
        let mut locals = Vec::new();
        let mut joints = JointMatrices::new();
        let size = ctx.size;

        let mut results = Vec::new();
        let variants: [(&'static str, bool, bool); 2] = [
            ("skinned-post-fx", true, run_timed),
            ("skinned-post-fx-untimed", false, run_untimed),
        ];

        for (label, use_timing, enabled) in variants {
            if !enabled {
                continue;
            }
            let res = measure_case(
                ctx,
                label,
                &mut scene,
                &mut view,
                &settings,
                warmup,
                frames,
                use_timing,
                |frame_index, scene, _device, queue| {
                    let t = frame_index as f32 / 60.0;
                    for (idx, (id, base, state)) in characters.iter_mut().enumerate() {
                        let phase = t * 1.4 + idx as f32 * 0.27;
                        pose.sample(&rig, clip, phase, Wrap::Loop);
                        pose.local_matrices(&mut locals);
                        rig.joint_matrices(&locals, &mut joints)?;
                        scene.set_instance_deformation(
                            queue,
                            *id,
                            joints.matrices(),
                            &pose.morph_weights,
                        )?;
                        let stride = 0.85 * (t * 2.2 + idx as f32 * 0.4).sin();
                        state.pose = Mat4::from_translation(*base + Vec3::new(stride, 0.0, 0.0))
                            * Mat4::from_rotation_y(0.35 * phase.cos());
                        scene.set_instance(queue, *id, *state)?;
                    }
                    let eye = Vec3::new(2.4 * (t * 0.7).sin(), 2.8, 10.2);
                    let target = Vec3::new(0.0, 1.2, -2.0);
                    let mut input = FrameInput::new(look_camera(eye, target, size, 52.0));
                    input.camera_cut = frame_index == 0;
                    input.elapsed_seconds = f64::from(t);
                    input.depth_of_field = DepthOfFieldParameters {
                        focus_distance: 9.0,
                        f_number: 1.4,
                        sensor_height: 0.036,
                    };
                    input.motion_blur = MotionBlurParameters::default();
                    input.directional_lights[0] = Some(DirectionalLight {
                        direction: Vec3::new(0.35, -0.85, -0.4).normalize(),
                        color: [1.0, 0.94, 0.88],
                        illuminance: 3.2,
                        shadow: Some(DirectionalShadow {
                            distance: 36.0,
                            cascades: 3,
                        }),
                        ..Default::default()
                    });
                    input.hemisphere_light = HemisphereLight {
                        sky_color: [0.24, 0.34, 0.54],
                        ground_color: [0.08, 0.06, 0.06],
                        intensity: 0.35,
                    };
                    input.backdrop = Backdrop::Color([0.08, 0.12, 0.22]);
                    Ok((input, false))
                },
            )?;
            results.push(res);
        }
        Ok(results)
    }

    // Case 8: skinned-rt-crowd
    // Deterministic hardware-RT skinned crowds with fixed world transforms and ray-traced shadows.
    #[derive(Clone, Copy)]
    enum CrowdMotion {
        Continuous,
        DistantOnly,
        Replayed,
    }

    #[allow(clippy::too_many_arguments)]
    fn run_skinned_rt_crowd(
        ctx: &mut Context,
        name: &'static str,
        count: usize,
        rings: u32,
        segments: u32,
        motion: CrowdMotion,
        warmup: usize,
        frames: usize,
    ) -> Result<CaseResult, Box<dyn Error>> {
        let mut scene = Scene::new(&ctx.device, &ctx.queue);
        let ground = empty_asset(
            vec![cuboid(
                Vec3::new(0.0, -0.25, -20.0),
                Vec3::new(90.0, 0.5, 110.0),
                0,
            )],
            vec![simple_material([0.32, 0.34, 0.38], 0.05, 0.72)],
            Vec::new(),
        );
        let ground_id = scene.add_asset(&ctx.device, &ctx.queue, ground)?.model;
        scene.add_instance(
            &ctx.device,
            &ctx.queue,
            InstanceState::new(ground_id),
            Mobility::Static,
        )?;

        let character = asset::load_slice(&procedural_character_glb_sized(rings, segments))?;
        let rig = character.rig.clone();
        let char_model = scene.add_asset(&ctx.device, &ctx.queue, character)?.model;

        let cols = (count as f32).sqrt().ceil().max(1.0) as usize;
        let z_offset = match motion {
            CrowdMotion::DistantOnly => -45.0,
            CrowdMotion::Continuous | CrowdMotion::Replayed => 0.0,
        };
        let mut characters: Vec<InstanceId> = Vec::with_capacity(count);
        for i in 0..count {
            let col = (i % cols) as f32 - (cols as f32 - 1.0) * 0.5;
            let row = (i / cols) as f32;
            let base = Vec3::new(col * 2.2, 0.0, z_offset - row * 3.0);
            let state = InstanceState {
                pose: Mat4::from_translation(base),
                ..InstanceState::new(char_model)
            };
            let id = scene.add_instance(&ctx.device, &ctx.queue, state, Mobility::Moving)?;
            characters.push(id);
        }

        let settings = Settings {
            preset: RenderPreset::High,
            scene_resolution: SceneResolution::Full,
            antialiasing: Antialiasing::Off,
            bloom: Bloom::Off,
            depth_of_field: DepthOfField::Off,
            motion_blur: MotionBlur::Off,
            ambient_occlusion: AmbientOcclusionQuality::Off,
            screen_space_reflections: ScreenSpaceReflections::Off,
            shadow_quality: ShadowQuality::High,
            ray_traced_shadows: true,
            atmosphere: false,
            hardware_ray_tracing: ctx.hardware_rt,
            ..Settings::default()
        };

        let mut view = View::new(
            &ctx.renderer,
            &ctx.device,
            &ctx.queue,
            ctx.output_format,
            ctx.size,
            1.0,
            &settings,
        )?;

        let clip = &rig.clips[0];
        let mut pose = Pose::rest(&rig);
        let mut locals = Vec::new();
        let mut joints = JointMatrices::new();
        let size = ctx.size;

        measure_case(
            ctx,
            name,
            &mut scene,
            &mut view,
            &settings,
            warmup,
            frames,
            true,
            |frame_index, scene, _device, queue| {
                let t = match motion {
                    CrowdMotion::Replayed => 0.5,
                    CrowdMotion::Continuous | CrowdMotion::DistantOnly => frame_index as f32 / 60.0,
                };
                for (idx, &id) in characters.iter().enumerate() {
                    let phase = t * 1.4 + idx as f32 * 0.27;
                    pose.sample(&rig, clip, phase, Wrap::Loop);
                    pose.local_matrices(&mut locals);
                    rig.joint_matrices(&locals, &mut joints)?;
                    scene.set_instance_deformation(
                        queue,
                        id,
                        joints.matrices(),
                        &pose.morph_weights,
                    )?;
                }
                let eye = Vec3::new(0.0, 4.0, 12.0);
                let target = Vec3::new(0.0, 1.0, z_offset - 4.0);
                let mut input = FrameInput::new(look_camera(eye, target, size, 52.0));
                input.camera_cut = frame_index == 0;
                input.elapsed_seconds = frame_index as f64 / 60.0;
                input.directional_lights[0] = Some(DirectionalLight {
                    direction: Vec3::new(0.35, -0.85, -0.4).normalize(),
                    color: [1.0, 0.94, 0.88],
                    illuminance: 3.2,
                    shadow: Some(DirectionalShadow {
                        distance: 90.0,
                        cascades: 3,
                    }),
                    ..Default::default()
                });
                input.hemisphere_light = HemisphereLight {
                    sky_color: [0.24, 0.34, 0.54],
                    ground_color: [0.08, 0.06, 0.06],
                    intensity: 0.35,
                };
                input.backdrop = Backdrop::Color([0.08, 0.12, 0.22]);
                Ok((input, false))
            },
        )
    }

    // -------------------------------------------------------------------------
    // Sixteen panels behind the eye, visible in the mirror and to the sun.
    // The two position arrays are shared by all instances. Keep the raster
    // scene fixed so the measurements isolate the cost of ray geometry.
    fn displaced(
        ctx: &mut Context,
        opts: &Options,
        name: &'static str,
        strips: u32,
        edits: usize,
        trace: bool,
    ) -> Result<CaseResult, Box<dyn Error>> {
        use std::sync::Arc;
        let mut scene = Scene::new(&ctx.device, &ctx.queue);
        let mirror = empty_asset(
            vec![rectangle(
                -4. * Vec3::Z,
                Vec3::Z,
                Vec3::X,
                [20., 12.],
                1.,
                0,
            )],
            vec![simple_material([1.; 3], 0.8, 0.045)],
            vec![],
        );
        let mirror = scene.add_asset(&ctx.device, &ctx.queue, mirror)?.model;
        scene.add_instance(
            &ctx.device,
            &ctx.queue,
            InstanceState::new(mirror),
            Mobility::Static,
        )?;
        let material = scene.add_materials(
            &ctx.device,
            &ctx.queue,
            &[Material {
                double_sided: true,
                casts_directional_shadow: true,
                ..Default::default()
            }],
            &[],
        )?[0];
        let surface = |slope: f32| -> Arc<[[f32; 3]]> {
            (0..=strips)
                .flat_map(|i| {
                    let x = 2. * i as f32 / strips as f32 - 1.;
                    let y = x * slope;
                    [[x, y - 0.8, 2.], [x, y + 0.8, 2.]]
                })
                .collect()
        };
        let poses = [surface(-0.2), surface(0.2)];
        let model = PreparedModel::new(vec![ModelMesh {
            material,
            vertices: surface(0.)
                .iter()
                .map(|&p| vertex(p.into(), Vec3::Z, [0.; 2], Vec3::X))
                .collect(),
            indices: (0..strips)
                .flat_map(|i| [0, 2, 3, 0, 3, 1].map(|v| v + 2 * i))
                .collect(),
            deformation: Default::default(),
        }])?
        .with_ray_displacement()?;
        let model = scene.add_model(&ctx.device, &ctx.queue, model)?;
        let mut ids = Vec::new();
        for i in 0..16 {
            let pose = Mat4::from_translation(Vec3::new(
                2. * (i % 4) as f32 - 3.,
                2. * (i / 4) as f32 - 3.,
                0.,
            ));
            let id = scene.add_instance(
                &ctx.device,
                &ctx.queue,
                InstanceState {
                    pose,
                    ..InstanceState::new(model)
                },
                Mobility::Static,
            )?;
            scene.set_instance_ray_positions(id, Some(poses[0].clone()))?;
            ids.push(id);
        }
        let settings = Settings {
            hardware_ray_tracing: ctx.hardware_rt,
            ray_traced_shadows: trace,
            dynamic_gi: DynamicGiQuality::Off,
            antialiasing: Antialiasing::Off,
            screen_space_reflections: ScreenSpaceReflections::Full,
            world_space_reflections: if trace {
                WorldSpaceReflections::All
            } else {
                WorldSpaceReflections::Off
            },
            ambient_occlusion: AmbientOcclusionQuality::Off,
            atmosphere: false,
            ..Default::default()
        };
        let mut view = View::new(
            &ctx.renderer,
            &ctx.device,
            &ctx.queue,
            ctx.output_format,
            ctx.size,
            1.,
            &settings,
        )?;
        let size = ctx.size;
        measure_case(
            ctx,
            name,
            &mut scene,
            &mut view,
            &settings,
            opts.warmup,
            opts.frames,
            true,
            |frame, scene, _, _| {
                for &id in &ids[..edits] {
                    scene.set_instance_ray_positions(id, Some(poses[frame % 2].clone()))?;
                }
                let mut input = FrameInput::new(look_camera(Vec3::ZERO, -Vec3::Z, size, 55.));
                input.directional_lights[0] = Some(DirectionalLight {
                    direction: -Vec3::Z,
                    color: [1.; 3],
                    illuminance: 6.,
                    angular_diameter: 0.,
                    shadow: Some(DirectionalShadow::DEFAULT),
                    ..Default::default()
                });
                Ok((input, false))
            },
        )
    }

    // Entry point & formatting

    // Opt-in comparison. Each route uses identical camera motion and mesh
    // content. One card is two triangles, so submitted counts expose overdraw.
    fn scatter_comparison(ctx: &mut Context, opts: &Options) -> Result<(), Box<dyn Error>> {
        use sgl_3d::{ScatterBatch, ScatterInstance};
        for count in [1200usize, 10_000, 50_000] {
            for route in ["dense", "sparse", "occluded", "offscreen", "fade"] {
                for compact in [false, true] {
                    if !compact && route == "fade" {
                        continue;
                    }
                    let mut scene = Scene::new(&ctx.device, &ctx.queue);
                    let card = rectangle(Vec3::ZERO, Vec3::Z, Vec3::X, [0.08, 0.12], 1., 0);
                    let asset = empty_asset(
                        vec![card],
                        vec![simple_material([0.3, 0.6, 0.25], 0., 0.8)],
                        Vec::new(),
                    );
                    let model = scene.add_asset(&ctx.device, &ctx.queue, asset)?.model;
                    if route == "occluded" {
                        let wall = InstanceState {
                            pose: Mat4::from_translation(Vec3::new(-4., 0., -6.))
                                * Mat4::from_scale(Vec3::splat(100.)),
                            ..InstanceState::new(model)
                        };
                        scene.add_instance(&ctx.device, &ctx.queue, wall, Mobility::Static)?;
                    }
                    let settings = Settings {
                        preset: RenderPreset::Low,
                        scene_resolution: SceneResolution::Full,
                        occlusion_culling: true,
                        antialiasing: Antialiasing::Taa,
                        shadow_quality: ShadowQuality::Low,
                        atmosphere: false,
                        ambient_occlusion: AmbientOcclusionQuality::Off,
                        screen_space_reflections: ScreenSpaceReflections::Off,
                        ..Settings::default()
                    };
                    let mut view = View::new(
                        &ctx.renderer,
                        &ctx.device,
                        &ctx.queue,
                        ctx.output_format,
                        ctx.size,
                        1.,
                        &settings,
                    )?;
                    let side = (count as f32).sqrt().ceil() as usize;
                    let poses: Vec<_> = (0..count)
                        .map(|i| {
                            let axis = |v| v as f32 / side as f32 - 0.5;
                            let x = axis(i % side) * if route == "sparse" { 120. } else { 16. };
                            Mat4::from_translation(Vec3::new(
                                x,
                                axis(i / side) * 10.,
                                // Coplanar cards keep the dense comparison at
                                // identical geometry even with Hi-Z enabled.
                                if route == "dense" {
                                    -18.
                                } else {
                                    -12. - (i % 13) as f32
                                },
                            ))
                        })
                        .collect();
                    let before = sgl_3d::diagnostics::counters();
                    let start = Instant::now();
                    let prepared = if compact {
                        let data: Vec<_> =
                            poses.iter().copied().map(ScatterInstance::new).collect();
                        let mut batch = ScatterBatch::new(model, &data)?;
                        batch.casts_shadows = true;
                        if route == "fade" {
                            batch.distance_fade = Some(14.0..20.0)
                        }
                        Some(batch)
                    } else {
                        None
                    };
                    let prepare = start.elapsed().as_secs_f64() * 1000.;
                    let start = Instant::now();
                    let mut ids = Vec::new();
                    let batch = if let Some(b) = prepared {
                        Some(scene.add_scatter(&ctx.device, &ctx.queue, b)?)
                    } else {
                        ids.reserve(count);
                        for &pose in &poses {
                            ids.push(scene.add_instance(
                                &ctx.device,
                                &ctx.queue,
                                InstanceState {
                                    pose,
                                    ..InstanceState::new(model)
                                },
                                Mobility::Static,
                            )?);
                        }
                        None
                    };
                    let install = start.elapsed().as_secs_f64() * 1000.;
                    let uploads = sgl_3d::diagnostics::counters()
                        .since(&before)
                        .uploaded_bytes();
                    let size = ctx.size;
                    let result = measure_case(
                        ctx,
                        if compact { "scatter" } else { "ordinary" },
                        &mut scene,
                        &mut view,
                        &settings,
                        opts.warmup,
                        opts.frames,
                        true,
                        |frame, _, _, _| {
                            let eye = Vec3::new(0.2 * (frame as f32 * 0.1).sin(), 0., 0.);
                            let direction = if route == "offscreen" {
                                Vec3::Z
                            } else {
                                Vec3::NEG_Z
                            };
                            let mut input =
                                FrameInput::new(look_camera(eye, eye + direction, size, 60.));
                            input.directional_lights[0] = Some(DirectionalLight {
                                direction: Vec3::new(0.2, -0.3, -1.).normalize(),
                                illuminance: 2.,
                                shadow: Some(DirectionalShadow {
                                    distance: 35.,
                                    cascades: 2,
                                }),
                                ..Default::default()
                            });
                            Ok((input, false))
                        },
                    )?;
                    let submitted = view.geometry_stats(&ctx.device).map(|s| s.total());
                    let triangles = submitted.map(|s| s.1);
                    // Each card fits one section. The occluding wall uses the same mesh.
                    let visible =
                        submitted.map(|s| s.0.saturating_sub(usize::from(route == "occluded")));
                    let before = sgl_3d::diagnostics::counters();
                    scene.move_origin(&ctx.device, &ctx.queue, Vec3::X)?;
                    let origin = sgl_3d::diagnostics::counters()
                        .since(&before)
                        .uploaded_bytes();
                    let start = Instant::now();
                    if let Some(id) = batch {
                        scene.remove_scatter(id)?
                    } else {
                        for id in ids.into_iter().rev() {
                            scene.remove_instance(id)?
                        }
                    }
                    let remove = start.elapsed().as_secs_f64() * 1000.;
                    println!(
                        "{}",
                        json!({"placements":count,"route":route,"prepare_ms":prepare,"install_ms":install,"install_writes_bytes":uploads,"origin_writes_bytes":origin,"remove_ms":remove,"triangles":triangles,"visible_placements":visible,"frame":result.to_json()})
                    );
                }
            }
        }
        Ok(())
    }

    async fn run(opts: Options) -> Result<(), Box<dyn Error>> {
        let suite_start = Instant::now();
        let adapter = wgpu::Instance::default()
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await?;
        let info = adapter.get_info();
        let timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let rt_features = if opts.hardware_ray_tracing {
            sgl_3d::graphics_device::ray_tracing_features(&adapter)
        } else {
            wgpu::Features::empty()
        };
        let hardware_rt = opts.hardware_ray_tracing && !rt_features.is_empty();
        let required_features = sgl_3d::graphics_device::features(&adapter)
            | (adapter.features() & wgpu::Features::SHADER_F16)
            | (adapter.features() & wgpu::Features::TIMESTAMP_QUERY)
            | rt_features;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("sgl-3d bench device"),
                required_features,
                required_limits: sgl_3d::graphics_device::limits(&adapter),
                experimental_features: if hardware_rt {
                    // Safety: opted in explicitly via `--hardware-ray-tracing` for wgpu ray queries.
                    unsafe { wgpu::ExperimentalFeatures::enabled() }
                } else {
                    wgpu::ExperimentalFeatures::disabled()
                },
                ..Default::default()
            })
            .await?;

        let output_format = wgpu::TextureFormat::Rgba8Unorm;
        let output = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sgl-3d bench output"),
            size: wgpu::Extent3d {
                width: opts.size[0],
                height: opts.size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: output_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let output_view = output.create_view(&Default::default());
        let renderer = Renderer::new(&device);

        let mut ctx = Context {
            device,
            queue,
            renderer,
            output_view,
            output_format,
            size: opts.size,
            timestamps,
            hardware_rt,
            adapter_name: info.name,
            adapter_backend: format!("{:?}", info.backend),
            adapter_device_type: format!("{:?}", info.device_type),
        };

        if opts.cases == ["scatter"] {
            return scatter_comparison(&mut ctx, &opts);
        }
        let mut results = Vec::new();
        if opts.matches("opaque-overdraw") {
            let settings = opaque_hall_settings(false, ctx.hardware_rt);
            results.push(run_opaque_hall(
                &mut ctx,
                "opaque-overdraw",
                settings,
                opts.warmup,
                opts.frames,
            )?);
        }
        if opts.matches("opaque-occlusion") {
            let settings = opaque_hall_settings(true, ctx.hardware_rt);
            results.push(run_opaque_hall(
                &mut ctx,
                "opaque-occlusion",
                settings,
                opts.warmup,
                opts.frames,
            )?);
        }
        if opts.matches("many-lights-pcss") {
            results.push(run_many_lights_pcss(&mut ctx, opts.warmup, opts.frames)?);
        }
        if opts.matches("shadow-cascades-instanced") {
            results.push(run_shadow_cascades_instanced(
                &mut ctx,
                "shadow-cascades-instanced",
                false,
                SoftShadows::On,
                opts.warmup,
                opts.frames,
            )?);
        }
        if opts.matches("dynamic-gi-interior") {
            results.push(run_dynamic_gi_interior(&mut ctx, opts.warmup, opts.frames)?);
        }
        if opts.matches("reflections-transparent-fog") {
            results.push(run_reflections_transparent_fog(
                &mut ctx,
                opts.warmup,
                opts.frames,
            )?);
        }
        let run_skinned_timed = opts.matches("skinned-post-fx");
        let run_skinned_untimed = opts.matches("skinned-post-fx-untimed");
        if run_skinned_timed || run_skinned_untimed {
            results.extend(run_skinned_post_fx(
                &mut ctx,
                opts.warmup,
                opts.frames,
                run_skinned_timed,
                run_skinned_untimed,
            )?);
        }
        let crowd_cases: [(&'static str, usize, u32, u32, CrowdMotion); 6] = [
            ("skinned-rt-crowd-5x15k", 5, 96, 80, CrowdMotion::Continuous),
            (
                "skinned-rt-crowd-19x15k",
                19,
                96,
                80,
                CrowdMotion::Continuous,
            ),
            (
                "skinned-rt-crowd-19x150k",
                19,
                300,
                250,
                CrowdMotion::Continuous,
            ),
            (
                "skinned-rt-crowd-64x15k",
                64,
                96,
                80,
                CrowdMotion::Continuous,
            ),
            (
                "skinned-rt-crowd-19x15k-distant",
                19,
                96,
                80,
                CrowdMotion::DistantOnly,
            ),
            (
                "skinned-rt-crowd-19x15k-replayed",
                19,
                96,
                80,
                CrowdMotion::Replayed,
            ),
        ];
        for (name, count, rings, segments, motion) in crowd_cases {
            if !opts.cases.is_empty() && opts.matches(name) {
                results.push(run_skinned_rt_crowd(
                    &mut ctx,
                    name,
                    count,
                    rings,
                    segments,
                    motion,
                    opts.warmup,
                    opts.frames,
                )?);
            }
        }

        for (name, strips, edits, trace) in [
            ("displaced-small-raster", 8, 16, false),
            ("displaced-small-unchanged", 8, 0, true),
            ("displaced-small-sparse", 8, 1, true),
            ("displaced-small-moving", 8, 16, true),
            ("displaced-large-raster", 128, 16, false),
            ("displaced-large-unchanged", 128, 0, true),
            ("displaced-large-sparse", 128, 1, true),
            ("displaced-large-moving", 128, 16, true),
        ] {
            if !opts.cases.is_empty() && opts.matches(name) {
                results.push(displaced(&mut ctx, &opts, name, strips, edits, trace)?);
            }
        }
        // Opt-in Phase 3 measurement cases (AO tiers, 3-tier presets, static outer cascades).
        for (name, quality) in [
            ("ao-low", AmbientOcclusionQuality::Low),
            ("ao-medium", AmbientOcclusionQuality::Medium),
            ("ao-high", AmbientOcclusionQuality::High),
        ] {
            if !opts.cases.is_empty() && opts.matches(name) {
                let mut settings = opaque_hall_settings(true, ctx.hardware_rt);
                settings.ambient_occlusion = quality;
                results.push(run_opaque_hall(
                    &mut ctx,
                    name,
                    settings,
                    opts.warmup,
                    opts.frames,
                )?);
            }
        }
        for (name, preset) in [
            ("preset-low", RenderPreset::Low),
            ("preset-medium", RenderPreset::Medium),
            ("preset-high", RenderPreset::High),
        ] {
            if !opts.cases.is_empty() && opts.matches(name) {
                let settings = Settings {
                    preset,
                    ambient_occlusion: AmbientOcclusionQuality::Preset,
                    screen_space_reflections: ScreenSpaceReflections::Preset,
                    atmosphere: false,
                    hardware_ray_tracing: ctx.hardware_rt,
                    ..Settings::default()
                };
                results.push(run_opaque_hall(
                    &mut ctx,
                    name,
                    settings,
                    opts.warmup,
                    opts.frames,
                )?);
            }
        }
        for (name, soft) in [
            ("shadow-cascades-static", SoftShadows::Off),
            ("shadow-cascades-static-soft", SoftShadows::On),
        ] {
            if !opts.cases.is_empty() && opts.matches(name) {
                results.push(run_shadow_cascades_instanced(
                    &mut ctx,
                    name,
                    true,
                    soft,
                    opts.warmup,
                    opts.frames,
                )?);
            }
        }
        let wall_ms = suite_start.elapsed().as_secs_f64() * 1000.0;
        if opts.json {
            let payload = json!({
                "suite": "3d",
                "adapter": {
                    "name": ctx.adapter_name,
                    "backend": ctx.adapter_backend,
                    "device_type": ctx.adapter_device_type,
                    "timestamps": ctx.timestamps,
                    "hardware_ray_tracing": ctx.hardware_rt,
                },
                "size": ctx.size,
                "warmup": opts.warmup,
                "frames": opts.frames,
                "wall_ms": round2(wall_ms),
                "cases": results.iter().map(CaseResult::to_json).collect::<Vec<_>>(),
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
        } else {
            println!(
                "sgl-3d bench ({}x{}, warmup={}, frames={}) on {} ({}, timestamps={})",
                ctx.size[0],
                ctx.size[1],
                opts.warmup,
                opts.frames,
                ctx.adapter_name,
                ctx.adapter_backend,
                ctx.timestamps
            );
            println!(
                "{:<30} {:>9} {:>9} {:>9} {:>9} {:>7} {:>8} {:>10} {:>6}",
                "case",
                "gpu_med",
                "gpu_p95",
                "cpu_rnd",
                "cpu_fin",
                "draws",
                "writes",
                "upload_B",
                "bufs"
            );
            for r in &results {
                let gmed = r
                    .gpu_median_ms
                    .map_or_else(|| "-".into(), |v| format!("{v:.3}ms"));
                let gp95 = r
                    .gpu_p95_ms
                    .map_or_else(|| "-".into(), |v| format!("{v:.3}ms"));
                println!(
                    "{:<30} {:>9} {:>9} {:>8.3}ms {:>8.3}ms {:>7} {:>8.1} {:>10.0} {:>6}",
                    r.name,
                    gmed,
                    gp95,
                    r.cpu_render_median_ms,
                    r.cpu_finish_median_ms,
                    r.draws,
                    r.gpu_writes_per_frame,
                    r.upload_bytes_per_frame,
                    r.buffers_created
                );
            }
            println!("Total 3D wall time: {:.2}s", wall_ms / 1000.0);
        }

        Ok(())
    }

    pub fn main() -> Result<(), Box<dyn Error>> {
        pollster::block_on(run(Options::parse()?))
    }
}
