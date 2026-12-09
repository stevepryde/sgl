//! Integration tests for #899:
//! 1. `sgl_3d::read_output_texture` across `Rgba8Unorm`, `Bgra8Unorm`,
//!    `Rgba16Float`, and error paths (`MissingCopySrc`, `UnsupportedFormat`),
//!    plus `capture_output_texture` PNG output.
//! 2. `sgl_capture::VideoWriter` fixed-rate output verified via `ffprobe` and
//!    independent `ffmpeg` decode: frame count, frame rate, dimensions, moving
//!    marker X coordinates, and wall-clock stall independence.
//! 3. `sgl-2d` UI over an `sgl-3d` view (`scene_view` -> `render_screen` ->
//!    `read_scene`) matching a still PNG of the same frame within H.264
//!    `High`/`Lossless` tolerance.
//!
//! Runs sequentially:
//! `cargo test -p sgl-3d-tests --test video_capture -- --test-threads=1`

#![cfg(not(target_arch = "wasm32"))]

use sgl_2d::assets::Assets;
use sgl_2d::canvas::{DrawList, Gpu, LightingSpace, Overlay, Rect, blit::SCENE_FORMAT};
use sgl_3d::glam::{Mat4, Vec3};
use sgl_3d::settings::{RenderPreset, Settings};
use sgl_3d::{
    Backdrop, Camera, FrameInput, ReadbackError, Scene, View, ViewFrame, ViewOutput,
    capture_output_texture, perspective, read_output_texture,
};
use sgl_capture::{VideoConfig, VideoError, VideoQuality, VideoWriter};
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

fn shared_gpu() -> Option<Gpu> {
    let required = std::env::var("SGL_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0");
    match Gpu::headless_with(|adapter| wgpu::DeviceDescriptor {
        required_features: sgl_3d::graphics_device::features(adapter),
        required_limits: sgl_3d::graphics_device::limits(adapter),
        ..Default::default()
    }) {
        Ok(gpu) => Some(gpu),
        Err(error) => {
            assert!(
                !required,
                "GPU test cannot run but SGL_REQUIRE_GPU is set: {error}"
            );
            eprintln!("skipping GPU test: {error}");
            None
        }
    }
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("sgl-3d-video-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn clear_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    color: wgpu::Color,
) {
    let view = texture.create_view(&Default::default());
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("readback format clear"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(color),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    queue.submit([encoder.finish()]);
}

#[test]
fn read_output_texture_handles_formats_swizzle_linear_transfer_and_errors() {
    let Some(gpu) = shared_gpu() else { return };
    let (device, queue) = (&gpu.device, &gpu.queue);

    let make = |format, usage| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("readback format test"),
            size: wgpu::Extent3d {
                width: 8,
                height: 6,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };

    let rw = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;

    // 1. Rgba8Unorm preserves channels and forces opaque alpha.
    let rgba8 = make(wgpu::TextureFormat::Rgba8Unorm, rw);
    clear_texture(
        device,
        queue,
        &rgba8,
        wgpu::Color {
            r: 200.0 / 255.0,
            g: 100.0 / 255.0,
            b: 40.0 / 255.0,
            a: 0.25,
        },
    );
    let frame_rgba = read_output_texture(device, queue, &rgba8).expect("rgba8 readback");
    assert_eq!((frame_rgba.width, frame_rgba.height), (8, 6));
    assert_eq!(frame_rgba.rgba8.len(), 8 * 6 * 4);
    for px in frame_rgba.rgba8.chunks_exact(4) {
        assert!((i16::from(px[0]) - 200).abs() <= 1, "r={}", px[0]);
        assert!((i16::from(px[1]) - 100).abs() <= 1, "g={}", px[1]);
        assert!((i16::from(px[2]) - 40).abs() <= 1, "b={}", px[2]);
        assert_eq!(px[3], 255);
    }

    // 2. Bgra8Unorm swizzles B and R back to RGBA8 (red stays red, blue stays blue).
    let bgra8 = make(wgpu::TextureFormat::Bgra8Unorm, rw);
    clear_texture(
        device,
        queue,
        &bgra8,
        wgpu::Color {
            r: 230.0 / 255.0,
            g: 64.0 / 255.0,
            b: 20.0 / 255.0,
            a: 0.0,
        },
    );
    let frame_bgra = read_output_texture(device, queue, &bgra8).expect("bgra8 readback");
    for px in frame_bgra.rgba8.chunks_exact(4) {
        assert!((i16::from(px[0]) - 230).abs() <= 1, "swizzled r={}", px[0]);
        assert!((i16::from(px[1]) - 64).abs() <= 1, "swizzled g={}", px[1]);
        assert!((i16::from(px[2]) - 20).abs() <= 1, "swizzled b={}", px[2]);
        assert_eq!(px[3], 255);
    }

    // 3. Rgba16Float converts display-referred linear 0.21404 -> sRGB ~128.
    let rgba16f = make(wgpu::TextureFormat::Rgba16Float, rw);
    clear_texture(
        device,
        queue,
        &rgba16f,
        wgpu::Color {
            r: 0.21404,
            g: 0.0,
            b: 1.0,
            a: 0.1,
        },
    );
    let frame_f16 = read_output_texture(device, queue, &rgba16f).expect("rgba16f readback");
    for px in frame_f16.rgba8.chunks_exact(4) {
        assert!(
            (127..=128).contains(&px[0]),
            "linear 0.21404 -> sRGB ~128, got {}",
            px[0]
        );
        assert_eq!(px[1], 0);
        assert_eq!(px[2], 255);
        assert_eq!(px[3], 255);
    }

    // 4. capture_output_texture writes a decodable PNG matching the readback frame.
    let dir = temp_dir("png");
    let png_path = dir.join("out.png");
    capture_output_texture(device, queue, &bgra8, &png_path).expect("capture png");
    let loaded = image::open(&png_path).expect("open png").to_rgba8();
    assert_eq!(loaded.dimensions(), (8, 6));
    assert_eq!(loaded.into_raw(), frame_bgra.rgba8);
    let _ = std::fs::remove_dir_all(&dir);

    // 5. MissingCopySrc and UnsupportedFormat return typed errors without panicking.
    let no_copy = make(
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    assert_eq!(
        read_output_texture(device, queue, &no_copy),
        Err(ReadbackError::MissingCopySrc)
    );

    let unsupported = make(wgpu::TextureFormat::R32Float, wgpu::TextureUsages::COPY_SRC);
    assert_eq!(
        read_output_texture(device, queue, &unsupported),
        Err(ReadbackError::UnsupportedFormat(
            wgpu::TextureFormat::R32Float
        ))
    );
}

#[test]
fn view_read_output_follows_surface_color_space_transfer_and_format() {
    let Some(gpu) = shared_gpu() else { return };
    let (device, queue) = (&gpu.device, &gpu.queue);
    let rw = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
    let make = |format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("surface transfer readback test"),
            size: wgpu::Extent3d {
                width: 8,
                height: 6,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: rw,
            view_formats: &[],
        })
    };
    let rgba16f = make(wgpu::TextureFormat::Rgba16Float);
    let rgba8 = make(wgpu::TextureFormat::Rgba8Unorm);

    // View::read_output follows View::new_surface transfer (sRGB-encoded Rgba16Float
    // and linear ExtendedSrgbLinear Rgba8Unorm) and rejects format mismatches.
    let renderer = sgl_3d::Renderer::new(device);
    let settings = Settings {
        preset: RenderPreset::Low,
        ..Settings::default()
    };
    let srgb_f16_surface = View::new_surface(
        &renderer,
        device,
        queue,
        &wgpu::SurfaceConfiguration {
            usage: rw,
            format: wgpu::TextureFormat::Rgba16Float,
            width: 8,
            height: 6,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: vec![],
            color_space: wgpu::SurfaceColorSpace::Srgb,
        },
        &wgpu::SurfaceCapabilities::default(),
        1.0,
        &settings,
    )
    .expect("sRGB Rgba16Float surface view");
    assert!(srgb_f16_surface.output_encodes_srgb());
    clear_texture(
        device,
        queue,
        &rgba16f,
        wgpu::Color {
            r: 0.5,
            g: 0.0,
            b: 1.0,
            a: 0.2,
        },
    );
    let srgb_f16_frame = srgb_f16_surface
        .read_output(device, queue, &rgba16f)
        .expect("sRGB f16 surface readback");
    for px in srgb_f16_frame.rgba8.chunks_exact(4) {
        assert_eq!(px, &[128, 0, 255, 255]);
    }
    assert_eq!(
        srgb_f16_surface.read_output(device, queue, &rgba8),
        Err(ReadbackError::FormatMismatch {
            expected: wgpu::TextureFormat::Rgba16Float,
            actual: wgpu::TextureFormat::Rgba8Unorm,
        })
    );

    let linear_rgba8_surface = View::new_surface(
        &renderer,
        device,
        queue,
        &wgpu::SurfaceConfiguration {
            usage: rw,
            format: wgpu::TextureFormat::Rgba8Unorm,
            width: 8,
            height: 6,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: vec![],
            color_space: wgpu::SurfaceColorSpace::ExtendedSrgbLinear,
        },
        &wgpu::SurfaceCapabilities::default(),
        1.0,
        &settings,
    )
    .expect("linear Rgba8Unorm surface view");
    assert!(!linear_rgba8_surface.output_encodes_srgb());
    clear_texture(
        device,
        queue,
        &rgba8,
        wgpu::Color {
            r: 55.0 / 255.0,
            g: 0.0,
            b: 1.0,
            a: 0.5,
        },
    );
    let linear_rgba8_frame = linear_rgba8_surface
        .read_output(device, queue, &rgba8)
        .expect("linear rgba8 surface readback");
    for px in linear_rgba8_frame.rgba8.chunks_exact(4) {
        assert!(
            (127..=128).contains(&px[0]),
            "linear 55/255 -> ~128, got {}",
            px[0]
        );
        assert_eq!(&px[1..4], &[0, 255, 255]);
    }
}

fn render_marker_video(
    path: &std::path::Path,
    frames: u32,
    delay_per_frame: Duration,
) -> Vec<usize> {
    let (w, h) = (128u32, 64u32);
    let mut config = VideoConfig::new(w, h, 30, path);
    config.quality = VideoQuality::Lossless;
    let mut writer = VideoWriter::open(config).expect("open video writer");

    // Verify wrong-size rejection before writing valid frames.
    assert_eq!(
        writer.write_frame(&[0u8; 16]),
        Err(VideoError::FrameSizeMismatch {
            expected: (w * h * 4) as usize,
            actual: 16,
        })
    );

    let mut expected_xs = Vec::with_capacity(frames as usize);
    for frame_idx in 0..frames {
        if !delay_per_frame.is_zero() {
            std::thread::sleep(delay_per_frame);
        }
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for px in rgba.chunks_exact_mut(4) {
            px[0] = 10;
            px[1] = 14;
            px[2] = 22;
            px[3] = 255;
        }
        let x0 = (8 + frame_idx * 8) as usize;
        expected_xs.push(x0 + 3);
        for y in 24..40 {
            for x in x0..x0 + 6 {
                let off = (y * w as usize + x) * 4;
                rgba[off..off + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
        writer.write_frame(&rgba).expect("write frame");
    }
    assert_eq!(writer.finish().expect("finish video"), u64::from(frames));
    expected_xs
}

fn probe_and_decode(path: &std::path::Path) -> (String, Vec<u8>) {
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_read_packets",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .expect("ffprobe");
    assert!(probe.status.success(), "ffprobe failed");
    let metadata = String::from_utf8(probe.stdout).unwrap().trim().to_owned();

    let decoded = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-f", "rawvideo", "-pix_fmt", "rgba", "-"])
        .output()
        .expect("ffmpeg decode");
    assert!(decoded.status.success(), "ffmpeg decode failed");
    (metadata, decoded.stdout)
}

fn marker_center_x(frame: &[u8], width: usize, row: usize) -> usize {
    let mut sum_x = 0usize;
    let mut count = 0usize;
    for x in 0..width {
        let off = (row * width + x) * 4;
        if frame[off] > 200 && frame[off + 1] > 200 && frame[off + 2] > 200 {
            sum_x += x;
            count += 1;
        }
    }
    assert!(count > 0, "no bright marker found on row {row}");
    sum_x / count
}

#[test]
fn video_writer_timing_and_marker_positions_are_independent_of_wall_clock_stalls() {
    let dir = temp_dir("timing");
    let fast_path = dir.join("fast.mp4");
    let stalled_path = dir.join("stalled.mp4");
    let frames = 12u32;

    let expected_xs = render_marker_video(&fast_path, frames, Duration::ZERO);
    let stalled_xs = render_marker_video(&stalled_path, frames, Duration::from_millis(8));
    assert_eq!(expected_xs, stalled_xs);

    let (fast_meta, fast_raw) = probe_and_decode(&fast_path);
    let (stalled_meta, stalled_raw) = probe_and_decode(&stalled_path);
    assert_eq!(fast_meta, "128,64,30/1,12");
    assert_eq!(stalled_meta, "128,64,30/1,12");

    let frame_bytes = 128 * 64 * 4;
    assert_eq!(fast_raw.len(), frame_bytes * frames as usize);
    assert_eq!(stalled_raw.len(), frame_bytes * frames as usize);

    for (idx, &expected_x) in expected_xs.iter().enumerate() {
        let fast_frame = &fast_raw[idx * frame_bytes..(idx + 1) * frame_bytes];
        let stalled_frame = &stalled_raw[idx * frame_bytes..(idx + 1) * frame_bytes];
        let fast_x = marker_center_x(fast_frame, 128, 32);
        let stalled_x = marker_center_x(stalled_frame, 128, 32);
        assert!(
            fast_x.abs_diff(expected_x) <= 1,
            "frame {idx}: expected marker center near {expected_x}, got {fast_x}"
        );
        assert_eq!(
            fast_x, stalled_x,
            "frame {idx}: stalled run shifted marker position"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn composited_sgl2d_hud_over_sgl3d_video_matches_still_png() {
    let Some(gpu) = shared_gpu() else { return };
    let (device, queue) = (&gpu.device, &gpu.queue);
    let (w, h) = (128u32, 72u32);
    let size = [w, h];

    let mut canvas = sgl_2d::canvas::Renderer::headless(&gpu, w, h, [0.0; 3], LightingSpace::Gamma);
    let settings = Settings {
        preset: RenderPreset::Low,
        ..Settings::default()
    };
    let mut renderer = sgl_3d::Renderer::new(device);
    let mut scene = Scene::new(device, queue);
    let mut view = View::new(&renderer, device, queue, SCENE_FORMAT, size, 1., &settings)
        .expect("create view");
    let mut input = FrameInput::new(Camera {
        view: Mat4::IDENTITY,
        projection: perspective(1., w as f32 / h as f32, 0.1),
        eye: Vec3::ZERO,
    });
    input.backdrop = Backdrop::Color([0.35, 0.22, 0.45]);
    input.camera_cut = true;

    // Wait on Renderer::compile before frame 0.
    loop {
        let compilation = renderer.compile(
            device,
            queue,
            &mut scene,
            &mut [ViewFrame {
                view: &mut view,
                input: &input,
                settings: &settings,
                output: ViewOutput::Texture(canvas.scene_view()),
                timing: None,
            }],
        );
        assert!(
            compilation.errors.is_empty(),
            "compile errors: {:?}",
            compilation.errors
        );
        if compilation.ready() {
            break;
        }
        for job in compilation.jobs {
            job.run();
        }
    }

    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.render(
        device,
        queue,
        &mut encoder,
        &mut scene,
        &mut [ViewFrame {
            view: &mut view,
            input: &input,
            settings: &settings,
            output: ViewOutput::Texture(canvas.scene_view()),
            timing: None,
        }],
    );
    queue.submit([encoder.finish()]);
    renderer.finish_frame(&mut scene);

    let mut assets = Assets::new();
    let white = canvas.white_texture(&gpu, &mut assets);
    let mut list = DrawList::new();
    Overlay {
        color: [0.1, 0.9, 0.25, 1.0],
        ..Overlay::new(white)
    }
    .fill_rect(&mut list.screen, Rect::new(16.0, 12.0, 48.0, 24.0));
    canvas.render_screen(&gpu, &mut list);

    let dir = temp_dir("hud-match");
    let png_path = dir.join("still.png");
    let mp4_path = dir.join("clip.mp4");

    canvas
        .capture_scene(&gpu, &png_path)
        .expect("capture still PNG");
    let frame_rgba = canvas.read_scene(&gpu).expect("read composited scene");
    let still_rgba = image::open(&png_path)
        .expect("open still PNG")
        .to_rgba8()
        .into_raw();
    assert_eq!(frame_rgba, still_rgba);

    let mut config = VideoConfig::new(w, h, 30, &mp4_path);
    config.quality = VideoQuality::High;
    let mut writer = VideoWriter::open(config).expect("open video writer");
    for _ in 0..4 {
        writer
            .write_frame(&frame_rgba)
            .expect("write composited frame");
    }
    assert_eq!(writer.finish().expect("finish"), 4);

    let (meta, raw) = probe_and_decode(&mp4_path);
    assert_eq!(meta, "128,72,30/1,4");
    let frame_bytes = (w * h * 4) as usize;
    let decoded_frame = &raw[..frame_bytes];

    // Verify decoded H.264 High frame matches the still PNG closely (mean absolute
    // RGB error well under 4/255, and both backdrop and HUD interior match within tolerance).
    let mut total_abs_err = 0u64;
    for (a, b) in decoded_frame
        .chunks_exact(4)
        .zip(still_rgba.chunks_exact(4))
    {
        for c in 0..3 {
            total_abs_err += u64::from(a[c].abs_diff(b[c]));
        }
    }
    let mae = total_abs_err as f64 / f64::from(w * h * 3);
    assert!(
        mae < 4.0,
        "decoded High video frame diverged from still PNG: MAE={mae:.3}"
    );

    // Interior of HUD rectangle (pixel 32, 24) stays vivid green; exterior (pixel 4, 4) stays backdrop.
    let hud_off = (24 * w as usize + 32) * 4;
    let bg_off = (4 * w as usize + 4) * 4;
    for c in 0..3 {
        assert!(
            decoded_frame[hud_off + c].abs_diff(still_rgba[hud_off + c]) <= 12,
            "HUD interior channel {c} mismatch: decoded={}, still={}",
            decoded_frame[hud_off + c],
            still_rgba[hud_off + c]
        );
        assert!(
            decoded_frame[bg_off + c].abs_diff(still_rgba[bg_off + c]) <= 12,
            "backdrop channel {c} mismatch: decoded={}, still={}",
            decoded_frame[bg_off + c],
            still_rgba[bg_off + c]
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
