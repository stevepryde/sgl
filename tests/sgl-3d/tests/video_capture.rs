//! Integration tests for #899 and #1106:
//! 1. `sgl_3d::read_output_texture` across `Rgba8Unorm`, `Bgra8Unorm`,
//!    `Rgba16Float`, and error paths (`MissingCopySrc`, `UnsupportedFormat`),
//!    plus `capture_output_texture` PNG output.
//! 2. `sgl_capture::VideoWriter` fixed-rate output verified via `ffprobe` and
//!    independent `ffmpeg` decode: frame count, frame rate, dimensions, moving
//!    marker X coordinates, and wall-clock stall independence.
//! 3. `sgl-2d` UI over an `sgl-3d` view (`scene_view` -> `render_screen` ->
//!    `read_scene`) matching a still PNG of the same frame within H.264
//!    `High`/`Lossless` tolerance.
//! 4. Offline HDR integration, shutter and lens geometry, cancellation,
//!    and playback duration independent of the sample count.
//!
//! Runs sequentially:
//! `cargo test -p sgl-3d-tests --test video_capture -- --test-threads=1`

#![cfg(not(target_arch = "wasm32"))]

use pollster::block_on;
use sgl_2d::assets::Assets;
use sgl_2d::canvas::{DrawList, Gpu, LightingSpace, Overlay, Rect, blit::SCENE_FORMAT};
use sgl_3d::glam::{Mat4, Vec3};
use sgl_3d::settings::{RenderPreset, Settings};
use sgl_3d::{
    Aperture, Backdrop, Camera, CaptureRequest, CaptureSession, FrameInput, InstanceState,
    Mobility, ReadbackError, Scene, View, ViewFrame, ViewOutput, asset, capture_output_texture,
    perspective, read_output_texture,
};
use sgl_capture::{VideoConfig, VideoError, VideoQuality, VideoWriter};
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

fn shared_gpu() -> Option<Gpu> {
    gpu_with(|adapter| {
        sgl_3d::graphics_device::device_descriptor(adapter, wgpu::ExperimentalFeatures::disabled())
    })
}

fn gpu_with(
    request: impl FnOnce(&wgpu::Adapter) -> wgpu::DeviceDescriptor<'static>,
) -> Option<Gpu> {
    let required = std::env::var("SGL_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0");
    match Gpu::headless_with(request) {
        Ok(gpu) => Some(gpu),
        Err(sgl_2d::canvas::GpuError::NoDevice(error)) => panic!("device request failed: {error}"),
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

#[test]
fn graphics_device_requests_supported_ray_queries_with_explicit_consent() {
    let mut available = false;
    let Some(gpu) = gpu_with(|adapter| {
        available = adapter
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
        // SAFETY: this test opts in to wgpu's experimental ray queries.
        sgl_3d::graphics_device::device_descriptor(adapter, unsafe {
            wgpu::ExperimentalFeatures::enabled()
        })
    }) else {
        return;
    };
    assert_eq!(
        gpu.device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
        available
    );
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

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const SIDE: usize = 64;

fn target(gpu: &Gpu, side: u32) -> wgpu::TextureView {
    gpu.device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("film"),
            size: wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

fn shot(n: u16) -> CaptureRequest {
    CaptureRequest::still(0, 0., n.try_into().unwrap())
}

fn film(gpu: &Gpu) -> (CaptureSession, wgpu::TextureView) {
    film_with_focus(gpu, sgl_3d::settings::DepthOfField::Off)
}

fn film_with_focus(
    gpu: &Gpu,
    depth_of_field: sgl_3d::settings::DepthOfField,
) -> (CaptureSession, wgpu::TextureView) {
    let settings = Settings {
        preset: RenderPreset::Low,
        antialiasing: sgl_3d::settings::Antialiasing::Fsr3,
        motion_blur: sgl_3d::settings::MotionBlur::Full,
        depth_of_field,
        occlusion_culling: true,
        ..Default::default()
    };
    let session = CaptureSession::new(
        &gpu.device,
        &gpu.queue,
        Scene::new(&gpu.device, &gpu.queue),
        FORMAT,
        [SIDE as u32; 2],
        &settings,
    )
    .unwrap();
    (session, target(gpu, SIDE as u32))
}

fn camera(color: [f32; 3]) -> FrameInput {
    let mut input = FrameInput::new(Camera {
        eye: Vec3::ZERO,
        view: Mat4::IDENTITY,
        projection: perspective(std::f32::consts::FRAC_PI_2, 1., 0.1),
    });
    input.backdrop = Backdrop::Color(color);
    input
}

fn display(gpu: &Gpu, view: &wgpu::TextureView) -> Vec<u8> {
    read_output_texture(&gpu.device, &gpu.queue, view.texture())
        .unwrap()
        .rgba8
}

#[test]
fn hdr_mean_precedes_effect_exposure_and_display_transfer() {
    let Some(gpu) = shared_gpu() else { return };
    let (mut session, output) = film(&gpu);
    // A nonlinear game effect distinguishes resolving before it from
    // averaging its two outputs. The HDR export must precede it too.
    let id = session
        .scene()
        .add_hdr_effect(sgl_3d::ShaderSource {
            label: "square".into(),
            wgsl: r#"
struct EffectParams { scale:vec4<f32>, }
fn hdr_effect(color:vec3<f32>,ctx:EffectContext,params:EffectParams)->vec3<f32> {
    return color*color*params.scale.rgb;
}
"#
            .into(),
        })
        .unwrap();
    let effect = session
        .scene()
        .hdr_effect(id, bytemuck::cast_slice(&[0.125f32; 4]))
        .unwrap();
    let render = |session: &mut CaptureSession, n, levels: [f32; 2]| {
        let frame = block_on(session.capture(shot(n), &output, None, |_, sample| {
            let mut input = camera([levels[sample.index as usize % 2], 0.25, 5.5]);
            input.exposure.stops = -1.;
            input.hdr_effect = Some(effect);
            Ok::<_, ()>(input)
        }))
        .unwrap();
        let hdr = frame.read_hdr().unwrap();
        assert!(
            hdr.rgb.iter().all(|&v| v == [2., 0.25, 5.5]),
            "{:?}",
            hdr.rgb[0]
        );
        display(&gpu, &output)
    };
    let mixed = render(&mut session, 2, [0., 4.]);
    let flat = render(&mut session, 17, [2., 2.]);
    assert_eq!(mixed, flat);
    block_on(session.capture(shot(1), &output, None, |_, _| {
        Ok::<_, ()>(camera([0.25, 0.00390625, 1.890625]))
    }))
    .unwrap();
    assert_eq!(mixed, display(&gpu, &output));

    // Check the actual half-float resolve at the top of its range, in
    // addition to the maximum-budget shader test.
    let peak = [65504., 123.375, 2.];
    let frame =
        block_on(session.capture(shot(128), &output, None, |_, _| Ok::<_, ()>(camera(peak))))
            .unwrap();
    let hdr = frame.read_hdr().unwrap();
    assert!(hdr.rgb.iter().all(|&v| v == peak), "{:?}", hdr.rgb[0]);

    // Every dim sample would round away in a half-precision running sum.
    // Only the resolved mean may be rounded to a half (spacing 0.25).
    let frame = block_on(session.capture(shot(16), &output, None, |_, sample| {
        let level = if sample.index == 0 { 4096. } else { 1. };
        Ok::<_, ()>(camera([level; 3]))
    }))
    .unwrap();
    let hdr = frame.read_hdr().unwrap();
    assert!((hdr.rgb[0][0] - 256.9375).abs() < 0.25, "{:?}", hdr.rgb[0]);
}

// A white XY panel. With 90° FOV, 64 pixels across, one metre covers
// 32/depth pixels. Specify panel centres and extents in pinhole pixels.
fn panel(
    gpu: &Gpu,
    session: &mut CaptureSession,
    center: [f32; 2],
    size: [f32; 2],
    depth: f32,
) -> sgl_3d::InstanceId {
    let scale = depth / 32.;
    let mut data = asset::empty();
    data.materials.push(asset::Material {
        base: [1.; 4],
        unlit: true,
        ..Default::default()
    });
    data.meshes.push(asset::CpuMesh {
        vertices: [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]
            .map(|[x, y]| asset::Vertex {
                position: [
                    (center[0] - 32. + size[0] * x) * scale,
                    (32. - center[1] + size[1] * y) * scale,
                    -depth,
                ],
                normal: [0., 0., 1.],
                tangent: [1., 0., 0., 1.],
                color: [1.; 4],
                uv: [0.; 2],
                uv1: [0.; 2],
            })
            .to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        material: 0,
        deformation: Default::default(),
    });
    let scene = session.scene();
    let model = scene
        .add_asset(&gpu.device, &gpu.queue, data)
        .unwrap()
        .model;
    scene
        .add_instance(
            &gpu.device,
            &gpu.queue,
            InstanceState::new(model),
            Mobility::Moving,
        )
        .unwrap()
}

fn image(
    session: &mut CaptureSession,
    output: &wgpu::TextureView,
    request: CaptureRequest,
) -> Vec<f32> {
    block_on(session.capture(request, output, None, |_, _| Ok::<_, ()>(camera([0.; 3]))))
        .unwrap()
        .read_hdr()
        .unwrap()
        .rgb
        .into_iter()
        .map(|p| p[0])
        .collect()
}

#[test]
fn moving_edge_integrates_the_shutter_once() {
    let Some(gpu) = shared_gpu() else { return };
    let (mut session, output) = film(&gpu);
    let edge = panel(&gpu, &mut session, [-16., 32.], [64., 64.], 2.);
    let mut state = *session.scene().instance(edge).unwrap();
    // The right edge travels from x=16 to x=48 in one second.
    let request = CaptureRequest {
        seconds: 3.,
        shutter: Some(Duration::from_secs(1)),
        ..shot(64)
    };
    let pixels = block_on(session.capture(request, &output, None, |scene, sample| {
        state.pose = Mat4::from_translation(Vec3::X * (2. * (sample.seconds - 3.) as f32));
        scene.set_instance(&gpu.queue, edge, state)?;
        Ok::<_, sgl_3d::SceneError>(camera([0.; 3]))
    }))
    .unwrap()
    .read_hdr()
    .unwrap();
    for x in 0..SIDE {
        let expected = ((48. - (x as f32 + 0.5)) / 32.).clamp(0., 1.);
        let actual = pixels.rgb[32 * SIDE + x][0];
        // Subpixel integration and midpoint time quantisation can each
        // displace the edge by half a pixel and half a time bin respectively.
        assert!(
            (expected - actual).abs() <= 0.5 / 32. + 0.5 / 64.,
            "x={x}, {expected} vs {actual}"
        );
    }
}

#[test]
fn fine_geometry_converges_to_dense_reference() {
    let Some(gpu) = shared_gpu() else { return };
    let (mut session, output) = film(&gpu);
    for i in 0..12 {
        panel(
            &gpu,
            &mut session,
            [5. + 4. * i as f32 + 0.07 * i as f32, 32.],
            [0.43, 52.],
            2.,
        );
    }
    let reference = image(&mut session, &output, shot(128));
    let error = |pixels: Vec<f32>| {
        pixels
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / reference.len() as f32
    };
    let [one, four, sixteen] = [1, 4, 16].map(|n| error(image(&mut session, &output, shot(n))));
    eprintln!(
        "fine geometry mean absolute error against 128 samples: 1={one}, 4={four}, 16={sixteen}"
    );
    assert!(sixteen < four && four < one);
}

#[test]
fn lens_keeps_focus_and_sees_beyond_the_pinhole() {
    let Some(gpu) = shared_gpu() else { return };
    let (mut session, output) = film_with_focus(&gpu, sgl_3d::settings::DepthOfField::High);
    panel(&gpu, &mut session, [16.5, 16.5], [1., 1.], 4.);
    panel(&gpu, &mut session, [32.5, 32.5], [1., 1.], 1.);
    panel(&gpu, &mut session, [67., 50.], [2., 4.], 1.);
    let pinhole = image(&mut session, &output, shot(1));
    assert_eq!(pinhole.iter().sum::<f32>(), 2.);
    let request = CaptureRequest {
        aperture: Some(Aperture {
            radius: 0.25,
            focus_distance: 4.,
        }),
        ..shot(128)
    };
    let pixels = image(&mut session, &output, request);
    assert_eq!(pixels[16 * SIDE + 16], 1.);
    assert!(
        pixels[46 * SIDE..]
            .chunks_exact(SIDE)
            .any(|r| r[60..].iter().any(|x| *x > 0.))
    );
    let support: Vec<_> = pixels[23 * SIDE..42 * SIDE]
        .chunks_exact(SIDE)
        .flat_map(|row| {
            row.iter()
                .enumerate()
                .filter(|(_, v)| **v > 0.)
                .map(|(x, _)| x)
        })
        .collect();
    // D = 2 R f_pixels |1/z - 1/focus|, plus one pixel of source.
    // Allow one pixel per side for finite sampling of the rim.
    let width = 1 + support.iter().max().unwrap() - support.iter().min().unwrap();
    assert!(width.abs_diff(13) <= 2, "disk width {width}");

    // Rack screen-space focus across the two points. The display changes
    // with a pinhole, but a physically integrated lens replaces this pass.
    let mut focused = |aperture, focus| {
        let request = CaptureRequest {
            aperture,
            ..shot(8)
        };
        block_on(session.capture(request, &output, None, |_, _| {
            let mut input = camera([0.; 3]);
            input.depth_of_field = sgl_3d::DepthOfFieldParameters {
                focus_distance: focus,
                f_number: 0.1,
                sensor_height: 0.1,
            };
            Ok::<_, ()>(input)
        }))
        .unwrap();
        display(&gpu, &output)
    };
    assert_ne!(focused(None, 1.), focused(None, 4.));
    assert_eq!(focused(request.aperture, 1.), focused(request.aperture, 4.));
}

// A cancel after real submissions must leave the interactive frame, its
// adapted exposure and history untouched. Submit between render and finish
// so accidentally superseding a scene attempt is observable too.
#[test]
fn cancelled_capture_does_not_advance_interactive_history() {
    let Some(gpu) = shared_gpu() else { return };
    let (device, queue) = (&gpu.device, &gpu.queue);
    let settings = Settings {
        preset: RenderPreset::Low,
        antialiasing: sgl_3d::settings::Antialiasing::Taa,
        ..Default::default()
    };
    let run = |interrupt: bool| {
        let mut renderer = sgl_3d::Renderer::new(device);
        let mut view = View::new(&renderer, device, queue, FORMAT, [64; 2], 1., &settings).unwrap();
        let mut scene = Scene::new(device, queue);
        let output = target(&gpu, 64);
        let mut frames = Vec::new();
        for i in 0..4 {
            let mut input = camera([if i == 0 { 1. } else { 0.25 }; 3]);
            input.frame_time_ms = 250.;
            input.exposure.automatic = Some(Default::default());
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
                    output: ViewOutput::Texture(&output),
                    timing: None,
                }],
            );
            queue.submit([encoder.finish()]);
            if interrupt && i == 1 {
                let before = display(&gpu, &output);
                let (mut session, _) = film(&gpu);
                let result = block_on(session.capture(shot(8), &output, None, |_, sample| {
                    if sample.index == 3 {
                        Err("cut")
                    } else {
                        Ok(camera([25.; 3]))
                    }
                }));
                assert!(matches!(result, Err("cut")));
                assert_eq!(before, display(&gpu, &output));
                assert!(
                    image(&mut session, &target(&gpu, 64), shot(2))
                        .iter()
                        .all(|x| *x == 0.)
                );
                session.resize([31; 2]);
                let next = block_on(session.capture(shot(3), &target(&gpu, 31), None, |_, _| {
                    Ok::<_, ()>(camera([4.; 3]))
                }))
                .unwrap()
                .read_hdr()
                .unwrap();
                assert_eq!(next.rgb, vec![[4.; 3]; 31 * 31]);
            }
            renderer.finish_frame(&mut scene);
            frames.push(display(&gpu, &output));
        }
        frames
    };
    let control = run(false);
    assert_ne!(control[0], control[1]);
    assert_ne!(control[1], control[3]);
    assert_eq!(control, run(true));
}

#[test]
fn shutter_samples_do_not_change_encoded_duration() {
    let Some(gpu) = shared_gpu() else { return };
    let (mut session, output) = film(&gpu);
    let dir = temp_dir("shot-length");
    for samples in [1, 8] {
        let path = dir.join(format!("{samples}.mp4"));
        let mut writer = VideoWriter::open(VideoConfig::new(64, 64, 24, &path)).unwrap();
        for frame in 0..6 {
            let request = CaptureRequest {
                frame,
                seconds: frame as f64 / 24.,
                shutter: Some(Duration::from_secs_f64(1. / 48.)),
                ..shot(samples)
            };
            let mut evaluations = Vec::new();
            block_on(session.capture(request, &output, None, |_, sample| {
                evaluations.push(sample);
                Ok::<_, ()>(camera([sample.seconds as f32; 3]))
            }))
            .unwrap();
            assert_eq!(evaluations.len(), usize::from(samples));
            let (first, rest) = evaluations.split_first().unwrap();
            let (last, earlier) = evaluations.split_last().unwrap();
            assert!(first.is_first() && !rest.iter().any(|s| s.is_first()));
            assert!(last.is_last() && !earlier.iter().any(|s| s.is_last()));
            assert!(
                evaluations
                    .iter()
                    .all(|s| s.count() as usize == evaluations.len())
            );
            writer.write_frame(&display(&gpu, &output)).unwrap();
        }
        writer.finish().unwrap();
        let (metadata, rgba) = probe_and_decode(&path);
        assert_eq!(metadata, "64,64,24/1,6");
        assert_eq!(rgba.len(), 6 * 64 * 64 * 4);
        let duration = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=duration",
                "-of",
                "csv=p=0",
            ])
            .arg(&path)
            .output()
            .unwrap();
        assert_eq!(
            String::from_utf8(duration.stdout)
                .unwrap()
                .trim()
                .parse::<f64>()
                .unwrap(),
            0.25
        );
    }
    std::fs::remove_dir_all(dir).unwrap();
}
