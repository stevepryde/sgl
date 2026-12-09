//! Short, self-contained headless performance benchmark suite for `sgl-2d`
//! (issue #1068).
//!
//! Runs two deterministic `1920x1080` headless WebGPU cases (`--warmup 24`,
//! `--frames 120`, zero PNG readbacks inside timed loops):
//! - `2d-ui-panel-text`: unlit `LightingSpace::Gamma` editor/HUD layout with
//!   splitters, 40 interactive widget rows/buttons/borders, 60 outlined
//!   (`<= 4 px`) text labels, and 2 per-frame changing counter strings.
//! - `2d-lit-shadows`: `LightingSpace::Linear` world scene with 4,000
//!   textured/normal-mapped sprites, 64 shadow occluders, and 16 shadow-casting
//!   2D point lights.
//!
//! Run with:
//! `cargo run --release -p sgl-2d-examples --example bench [-- --case <substr>] [--frames N] [--warmup N] [--size WxH] [--json]`

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    bench::main()
}

#[cfg(not(target_arch = "wasm32"))]
mod bench {
    use std::error::Error;
    use std::fmt::Write as _;
    use std::path::PathBuf;
    use std::time::Instant;

    use serde_json::{Value, json};
    use sgl_2d::assets::{Assets, Texture};
    use sgl_2d::canvas::text::{HAlign, TextRenderer, TextStyle, VAlign};
    use sgl_2d::canvas::{
        Camera, DrawList, Gpu, LightFrame, LightingSpace, PointLight, Rect, Renderer,
        SpriteInstance,
    };
    use sgl_2d::ui::{Splitter, SplitterAxis, Ui, UiInput, UiTheme};
    use sgl_core::math::Vec2;

    const DEFAULT_SIZE: [u32; 2] = [1920, 1080];
    const DEFAULT_WARMUP: usize = 24;
    const DEFAULT_FRAMES: usize = 120;
    const FONT_BYTES: &[u8] =
        include_bytes!("../../../crates/sgl-2d/tests/fixtures/IBMPlexSans-Regular.ttf");

    struct Options {
        cases: Vec<String>,
        frames: usize,
        warmup: usize,
        size: [u32; 2],
        json: bool,
    }

    impl Options {
        fn parse() -> Result<Self, Box<dyn Error>> {
            let mut opts = Self {
                cases: Vec::new(),
                frames: DEFAULT_FRAMES,
                warmup: DEFAULT_WARMUP,
                size: DEFAULT_SIZE,
                json: false,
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
                    "--help" | "-h" => {
                        println!(
                            "sgl-2d bench [--case <substr>] [--frames N] [--warmup N] [--size WxH] [--json]"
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

    struct CaseResult {
        name: &'static str,
        frames: usize,
        warmup: usize,
        wall_ms: f64,
        cpu_encode_median_ms: f64,
        cpu_encode_p95_ms: f64,
        frame_median_ms: f64,
        frame_p95_ms: f64,
        sprites_per_frame: usize,
    }

    impl CaseResult {
        fn to_json(&self) -> Value {
            json!({
                "name": self.name,
                "suite": "2d",
                "frames": self.frames,
                "warmup": self.warmup,
                "wall_ms": round2(self.wall_ms),
                "cpu_encode_median_ms": round4(self.cpu_encode_median_ms),
                "cpu_encode_p95_ms": round4(self.cpu_encode_p95_ms),
                "frame_median_ms": round4(self.frame_median_ms),
                "frame_p95_ms": round4(self.frame_p95_ms),
                "sprites_per_frame": self.sprites_per_frame,
            })
        }
    }

    fn round2(v: f64) -> f64 {
        (v * 100.0).round() / 100.0
    }

    fn round4(v: f64) -> f64 {
        (v * 10_000.0).round() / 10_000.0
    }

    fn median_and_p95(values: &mut [f64]) -> (f64, f64) {
        values.sort_by(f64::total_cmp);
        let at = |share: f64| {
            if values.is_empty() {
                0.0
            } else {
                let idx = ((values.len() - 1) as f64 * share).round() as usize;
                values[idx.min(values.len() - 1)]
            }
        };
        (at(0.5), at(0.95))
    }

    fn procedural_sprite_texture(size: u32) -> Texture {
        let mut rgba = Vec::with_capacity((size * size * 4) as usize);
        let half = size as f32 * 0.5;
        for y in 0..size {
            for x in 0..size {
                let dx = (x as f32 + 0.5 - half) / half;
                let dy = (y as f32 + 0.5 - half) / half;
                let r = dx.hypot(dy);
                let alpha = if r <= 0.92 { 255 } else { 0 };
                let stripe = u8::from(((x / 8) + (y / 8)).is_multiple_of(2)) * 45;
                let red = 110 + stripe;
                let green = 145 + stripe / 2;
                let blue = (180_u8).saturating_sub(stripe / 3);
                rgba.extend_from_slice(&[red, green, blue, alpha]);
            }
        }
        Texture {
            width: size,
            height: size,
            rgba,
        }
    }

    fn procedural_normal_texture(size: u32) -> Texture {
        let mut rgba = Vec::with_capacity((size * size * 4) as usize);
        let half = size as f32 * 0.5;
        for y in 0..size {
            for x in 0..size {
                let dx = ((x as f32 + 0.5 - half) / half).clamp(-0.9, 0.9);
                let dy = ((y as f32 + 0.5 - half) / half).clamp(-0.9, 0.9);
                let nz = (1.0 - (dx * dx + dy * dy).min(0.95)).sqrt();
                let to_u8 = |v: f32| ((v * 0.5 + 0.5) * 255.0).round() as u8;
                rgba.extend_from_slice(&[to_u8(dx), to_u8(-dy), to_u8(nz), 255]);
            }
        }
        Texture {
            width: size,
            height: size,
            rgba,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn run_ui_panel_text(
        gpu: &Gpu,
        size: [u32; 2],
        warmup: usize,
        frames: usize,
    ) -> Result<CaseResult, Box<dyn Error>> {
        let (w, h) = (size[0], size[1]);
        let mut renderer = Renderer::headless(gpu, w, h, [0.04, 0.05, 0.07], LightingSpace::Gamma);
        let mut assets = Assets::<Texture>::default();
        let mut ui = Ui::new(&mut assets);
        ui.set_theme(UiTheme::tools_dark());
        renderer.upload_texture(
            gpu,
            ui.white_texture(),
            assets
                .get(ui.white_texture())
                .ok_or("white texture missing")?,
        )?;
        let mut text = TextRenderer::new(FONT_BYTES)?;
        text.set_pixel_scale(renderer.ui_pixel_scale());
        let mut list = DrawList::default();
        let camera = Camera::new(w, h);
        let lighting = LightFrame::default();
        let mut input = UiInput {
            dt: 1.0 / 60.0,
            mouse_pos: Vec2::new(420.0, 260.0),
            ..UiInput::default()
        };

        let mut pane_left = 360.0f32;
        let mut pane_right = 340.0f32;
        let mut checked = [true; 40];
        let mut selected = 0usize;

        let row_ids: Vec<String> = (0..40).map(|i| format!("row-{i}")).collect();
        let btn_ids: Vec<String> = (0..40).map(|i| format!("btn-{i}")).collect();
        let row_labels: Vec<String> = (0..40)
            .map(|i| format!("Entity Layer {:02} [Active]", i + 1))
            .collect();
        let status_labels: Vec<String> = (0..60)
            .map(|i| {
                format!(
                    "Metric {:02}: {:03} entities / 60Hz OK",
                    i + 1,
                    (i * 17) % 512
                )
            })
            .collect();
        let mut counter_a = String::with_capacity(64);
        let mut counter_b = String::with_capacity(64);

        let view = renderer.ui_size();
        let theme = *ui.theme();
        let border_color = [0.24, 0.28, 0.34, 1.0];
        let outlined_style = TextStyle::new(15.0, theme.text).with_outline(2.0);
        let counter_style = TextStyle::new(18.0, [0.95, 0.88, 0.45, 1.0]).with_outline(3.0);

        let mut encode_times = Vec::with_capacity(frames);
        let mut frame_times = Vec::with_capacity(frames);
        let mut sprites_per_frame = 0usize;
        let total_frames = warmup + frames;
        let mut measured_start = Instant::now();

        for frame_idx in 0..total_frames {
            if frame_idx == warmup {
                let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
                measured_start = Instant::now();
            }
            input.mouse_pos = Vec2::new(
                180.0 + ((frame_idx as f32) * 0.09).sin() * 140.0,
                160.0 + ((frame_idx as f32) * 0.07).cos() * 120.0,
            );

            let frame_start = Instant::now();
            list.clear();
            {
                let mut frame = ui.begin(&mut text, &mut list, &input);
                // Top toolbar panel + borders.
                frame.panel(Rect::new(0.0, 0.0, view.x, 48.0));
                frame.border(Rect::new(0.0, 0.0, view.x, 48.0), 1.0, border_color);
                for (i, label) in ["Scene", "Assets", "Lighting", "Physics", "Profile"]
                    .iter()
                    .enumerate()
                {
                    let bx = 12.0 + i as f32 * 116.0;
                    let _ = frame.button(label, Rect::new(bx, 9.0, 108.0, 30.0), label, 15.0);
                }

                // Two dynamic counter strings changing every frame (dirty-rect glyph path).
                counter_a.clear();
                let _ = write!(
                    &mut counter_a,
                    "Frame #{:05} | Tick {:04} | Batch {:03}",
                    frame_idx,
                    frame_idx * 16,
                    (frame_idx * 37) % 997
                );
                counter_b.clear();
                let _ = write!(
                    &mut counter_b,
                    "Delta {:.2} ms | Mem {:04} KiB",
                    16.66 + (frame_idx % 9) as f64 * 0.07,
                    1024 + (frame_idx * 13) % 512
                );
                frame.label(
                    Rect::new(view.x - 640.0, 8.0, 320.0, 32.0),
                    &counter_a,
                    &counter_style,
                    HAlign::Right,
                    VAlign::Center,
                );
                frame.label(
                    Rect::new(view.x - 310.0, 8.0, 298.0, 32.0),
                    &counter_b,
                    &counter_style,
                    HAlign::Right,
                    VAlign::Center,
                );

                // Left & right dockable panes with splitters.
                let body_y = 52.0;
                let body_h = view.y - body_y;
                let _ = frame.splitter(
                    "left-split",
                    Rect::new(pane_left, body_y, 8.0, body_h),
                    &mut pane_left,
                    Splitter {
                        axis: SplitterAxis::Horizontal,
                        min: 240.0,
                        max: 520.0,
                    },
                );
                let right_x = view.x - pane_right;
                let _ = frame.splitter(
                    "right-split",
                    Rect::new(right_x - 8.0, body_y, 8.0, body_h),
                    &mut pane_right,
                    Splitter {
                        axis: SplitterAxis::Horizontal,
                        min: 240.0,
                        max: 520.0,
                    },
                );

                frame.panel(Rect::new(0.0, body_y, pane_left, body_h));
                frame.border(Rect::new(0.0, body_y, pane_left, body_h), 1.0, border_color);
                frame.panel(Rect::new(right_x, body_y, pane_right, body_h));
                frame.border(
                    Rect::new(right_x, body_y, pane_right, body_h),
                    1.0,
                    border_color,
                );

                // 40 interactive widget rows with buttons, checkboxes, and borders.
                for i in 0..40 {
                    let row_y = body_y + 10.0 + i as f32 * 25.0;
                    if row_y + 22.0 > view.y - 6.0 {
                        break;
                    }
                    let row_rect = Rect::new(10.0, row_y, pane_left - 20.0, 22.0);
                    frame.border(row_rect, 1.0, [0.22, 0.25, 0.30, 0.85]);
                    if frame.button(
                        &btn_ids[i],
                        Rect::new(12.0, row_y + 1.0, pane_left - 60.0, 20.0),
                        &row_labels[i],
                        13.0,
                    ) {
                        selected = i;
                    }
                    let _ = frame.checkbox(
                        &row_ids[i],
                        Rect::new(pane_left - 42.0, row_y + 1.0, 26.0, 20.0),
                        "",
                        13.0,
                        &mut checked[i],
                    );
                }

                // 60 outlined (<= 4 px) text labels across center HUD and right inspector.
                let center_x = pane_left + 16.0;
                let center_w = (right_x - 24.0 - center_x).max(200.0);
                frame.panel(Rect::new(center_x, body_y + 8.0, center_w, body_h - 16.0));
                frame.border(
                    Rect::new(center_x, body_y + 8.0, center_w, body_h - 16.0),
                    1.0,
                    border_color,
                );
                for (i, label) in status_labels.iter().enumerate() {
                    let col = i % 3;
                    let row = i / 3;
                    let lx = if col < 2 {
                        center_x + 14.0 + col as f32 * (center_w * 0.48)
                    } else {
                        right_x + 12.0
                    };
                    let lw = if col < 2 {
                        center_w * 0.46
                    } else {
                        pane_right - 24.0
                    };
                    let ly = body_y + 20.0 + row as f32 * 48.0;
                    frame.label(
                        Rect::new(lx, ly, lw, 24.0),
                        label,
                        &outlined_style,
                        HAlign::Left,
                        VAlign::Center,
                    );
                }
                let _ = selected;
                frame.end();
            }

            let dirty_pages = text.end_frame(&mut assets, &mut list);
            for &handle in dirty_pages {
                if let Some(tex) = assets.get(handle) {
                    renderer.upload_texture(gpu, handle, tex)?;
                }
            }

            sprites_per_frame = list.world.len() + list.screen.len();
            renderer.render_scene(gpu, &mut list, &camera, &lighting);
            let encode_ms = frame_start.elapsed().as_secs_f64() * 1000.0;

            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
            let frame_ms = frame_start.elapsed().as_secs_f64() * 1000.0;

            if frame_idx >= warmup {
                encode_times.push(encode_ms);
                frame_times.push(frame_ms);
            }
        }

        let wall_ms = measured_start.elapsed().as_secs_f64() * 1000.0;
        let (cpu_encode_median_ms, cpu_encode_p95_ms) = median_and_p95(&mut encode_times);
        let (frame_median_ms, frame_p95_ms) = median_and_p95(&mut frame_times);

        Ok(CaseResult {
            name: "2d-ui-panel-text",
            frames,
            warmup,
            wall_ms,
            cpu_encode_median_ms,
            cpu_encode_p95_ms,
            frame_median_ms,
            frame_p95_ms,
            sprites_per_frame,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn run_lit_shadows(
        gpu: &Gpu,
        size: [u32; 2],
        warmup: usize,
        frames: usize,
    ) -> Result<CaseResult, Box<dyn Error>> {
        let (width, height) = (size[0], size[1]);
        let mut renderer = Renderer::headless(
            gpu,
            width,
            height,
            [0.02, 0.03, 0.05],
            LightingSpace::Linear,
        );
        let mut assets = Assets::<Texture>::default();

        let diffuse_handle = assets.insert(
            PathBuf::from("bench://sprite"),
            procedural_sprite_texture(64),
        );
        let normal_handle = assets.insert(
            PathBuf::from("bench://sprite_n"),
            procedural_normal_texture(64),
        );
        renderer.upload_texture(
            gpu,
            diffuse_handle,
            assets.get(diffuse_handle).ok_or("diffuse missing")?,
        )?;
        renderer.upload_normal_map(
            gpu,
            diffuse_handle,
            normal_handle,
            assets.get(normal_handle).ok_or("normal missing")?,
        )?;

        let camera = Camera::new(width, height);
        let mut list = DrawList::default();
        list.world.reserve(4000);

        // 64 static shadow occluders distributed across the 1920x1080 arena.
        let mut occluders = Vec::with_capacity(64);
        for i in 0..64usize {
            let gx = (i % 8) as f32;
            let gy = (i / 8) as f32;
            let cx = 140.0 + gx * ((width as f32 - 280.0) / 7.0);
            let cy = 100.0 + gy * ((height as f32 - 200.0) / 7.0);
            let hw = 26.0 + (i % 3) as f32 * 8.0;
            let hh = 18.0 + (i % 4) as f32 * 6.0;
            occluders.push(vec![
                Vec2::new(cx - hw, cy - hh),
                Vec2::new(cx + hw, cy - hh),
                Vec2::new(cx + hw, cy + hh),
                Vec2::new(cx - hw, cy + hh),
            ]);
        }

        let mut lighting = LightFrame {
            canvas_modulate: [0.04, 0.05, 0.07, 1.0],
            lights: Vec::with_capacity(16),
            occluders,
        };

        let mut encode_times = Vec::with_capacity(frames);
        let mut frame_times = Vec::with_capacity(frames);
        let total_frames = warmup + frames;
        let mut measured_start = Instant::now();

        for frame_idx in 0..total_frames {
            if frame_idx == warmup {
                let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
                measured_start = Instant::now();
            }
            let time_s = frame_idx as f32 / 60.0;

            let frame_start = Instant::now();
            list.clear();
            // 4,000 textured + normal-mapped sprites across the view.
            for i in 0..4000usize {
                let col = (i % 80) as f32;
                let row = (i / 80) as f32;
                let pos_x =
                    24.0 + col * ((width as f32 - 48.0) / 79.0) + (time_s + row * 0.2).sin() * 4.0;
                let pos_y =
                    24.0 + row * ((height as f32 - 48.0) / 49.0) + (time_s + col * 0.2).cos() * 4.0;
                let mut sprite = SpriteInstance::new(diffuse_handle, Vec2::new(pos_x, pos_y));
                sprite.scale = Vec2::splat(0.5);
                sprite.rot = time_s * 0.6 + (i as f32) * 0.05;
                sprite.normal = Some(normal_handle);
                sprite.z = (i % 16) as f32;
                list.world.push(sprite);
            }

            // 16 shadow-casting analytic 2D lights orbiting smoothly.
            lighting.lights.clear();
            for i in 0..16usize {
                let angle = time_s * 0.8 + i as f32 * std::f32::consts::TAU / 16.0;
                let ring = if i % 2 == 0 { 0.28 } else { 0.42 };
                let lx = width as f32 * (0.5 + ring * angle.cos());
                let ly = height as f32 * (0.5 + ring * angle.sin());
                let mut light = PointLight::analytic(Vec2::new(lx, ly), 440.0, 2.0);
                light.color = match i % 3 {
                    0 => [1.0, 0.72, 0.42],
                    1 => [0.45, 0.78, 1.0],
                    _ => [0.65, 1.0, 0.58],
                };
                light.energy = 1.4;
                light.height = 96.0;
                light.shadows = true;
                lighting.lights.push(light);
            }

            renderer.render_scene(gpu, &mut list, &camera, &lighting);
            let encode_ms = frame_start.elapsed().as_secs_f64() * 1000.0;

            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
            let frame_ms = frame_start.elapsed().as_secs_f64() * 1000.0;

            if frame_idx >= warmup {
                encode_times.push(encode_ms);
                frame_times.push(frame_ms);
            }
        }

        let wall_ms = measured_start.elapsed().as_secs_f64() * 1000.0;
        let (cpu_encode_median_ms, cpu_encode_p95_ms) = median_and_p95(&mut encode_times);
        let (frame_median_ms, frame_p95_ms) = median_and_p95(&mut frame_times);

        Ok(CaseResult {
            name: "2d-lit-shadows",
            frames,
            warmup,
            wall_ms,
            cpu_encode_median_ms,
            cpu_encode_p95_ms,
            frame_median_ms,
            frame_p95_ms,
            sprites_per_frame: 4000,
        })
    }

    pub fn main() -> Result<(), Box<dyn Error>> {
        let opts = Options::parse()?;
        let suite_start = Instant::now();
        let mut adapter_info = None;
        let gpu = Gpu::headless_with(|adapter| {
            adapter_info = Some(adapter.get_info());
            wgpu::DeviceDescriptor {
                label: Some("sgl-2d bench device"),
                ..wgpu::DeviceDescriptor::default()
            }
        })?;
        let (adapter_name, adapter_backend, adapter_device_type) = if let Some(info) = adapter_info
        {
            (
                info.name,
                format!("{:?}", info.backend),
                format!("{:?}", info.device_type),
            )
        } else {
            ("unknown".into(), "Unknown".into(), "Unknown".into())
        };

        let mut results = Vec::new();
        if opts.matches("2d-ui-panel-text") {
            results.push(run_ui_panel_text(
                &gpu,
                opts.size,
                opts.warmup,
                opts.frames,
            )?);
        }
        if opts.matches("2d-lit-shadows") {
            results.push(run_lit_shadows(&gpu, opts.size, opts.warmup, opts.frames)?);
        }

        let wall_ms = suite_start.elapsed().as_secs_f64() * 1000.0;
        if opts.json {
            let payload = json!({
                "suite": "2d",
                "adapter": {
                    "name": adapter_name,
                    "backend": adapter_backend,
                    "device_type": adapter_device_type,
                },
                "size": opts.size,
                "warmup": opts.warmup,
                "frames": opts.frames,
                "wall_ms": round2(wall_ms),
                "cases": results.iter().map(CaseResult::to_json).collect::<Vec<_>>(),
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
        } else {
            println!(
                "sgl-2d bench ({}x{}, warmup={}, frames={}) on {} ({})",
                opts.size[0], opts.size[1], opts.warmup, opts.frames, adapter_name, adapter_backend
            );
            println!(
                "{:<24} {:>10} {:>10} {:>10} {:>10} {:>9}",
                "case", "encode_med", "frame_med", "frame_p95", "wall_ms", "sprites"
            );
            for r in &results {
                println!(
                    "{:<24} {:>8.3}ms {:>8.3}ms {:>8.3}ms {:>8.1}ms {:>9}",
                    r.name,
                    r.cpu_encode_median_ms,
                    r.frame_median_ms,
                    r.frame_p95_ms,
                    r.wall_ms,
                    r.sprites_per_frame
                );
            }
            println!("Total 2D wall time: {:.2}s", wall_ms / 1000.0);
        }

        Ok(())
    }
}
