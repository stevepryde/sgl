//! The renderers share the real SGL canvas device. A screen overlay must
//! change exactly the covered pixels while preserving the scene around it.
#![cfg(not(target_arch = "wasm32"))]

use sgl_2d::{
    assets::Assets,
    canvas::{self, DrawList, Gpu, LightingSpace, Overlay, Rect, blit::SCENE_FORMAT},
};
use sgl_velox::{FrameInput, Renderer, Scene, Settings};

#[test]
fn screen_overlay_preserves_the_velox_background_outside_its_rectangle() {
    let gpu = match Gpu::headless() {
        Ok(gpu) => gpu,
        Err(error) => {
            let require = cfg!(target_os = "macos")
                || std::env::var("SGL_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0");
            assert!(!require, "GPU required: {error}");
            eprintln!("skipping GPU test: {error}");
            return;
        }
    };
    let mut canvas = canvas::Renderer::headless(&gpu, 96, 64, [0.; 3], LightingSpace::Gamma);
    let settings = Settings {
        width: 96,
        height: 64,
        format: SCENE_FORMAT,
    };
    let mut renderer = Renderer::new(&gpu.device, settings, &Scene::default()).unwrap();
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    renderer
        .encode(
            &gpu.queue,
            &mut encoder,
            canvas.scene_view(),
            &FrameInput::default(),
        )
        .unwrap();
    gpu.queue.submit([encoder.finish()]);
    let before = canvas.read_scene(&gpu).unwrap();
    assert!(
        before.chunks_exact(4).any(|p| p[2] > 0 && p[3] == 255),
        "missing sky"
    );

    let mut list = DrawList::new();
    let mut assets = Assets::new();
    let white = canvas.white_texture(&gpu, &mut assets);
    Overlay {
        color: [0., 1., 0., 1.],
        ..Overlay::new(white)
    }
    .fill_rect(&mut list.screen, Rect::new(9., 7., 22., 10.));
    canvas.render_screen(&gpu, &mut list);
    let after = canvas.read_scene(&gpu).unwrap();
    for (i, pixel) in after.chunks_exact(4).enumerate() {
        let (x, y) = (i % 96, i / 96);
        if (9..31).contains(&x) && (7..17).contains(&y) {
            assert_eq!(pixel, [0, 255, 0, 255], "HUD at {x}, {y}");
        } else {
            assert_eq!(pixel, &before[i * 4..][..4], "background at {x}, {y}");
        }
    }
}
