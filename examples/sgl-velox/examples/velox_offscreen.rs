//! Render one asset-free scene to a PNG with baseline wgpu features.
//! `cargo run -p sgl-velox-examples --example velox_offscreen -- [output.png]`

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
#[path = "support/scene.rs"]
mod scene;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use sgl_velox::{FrameInput, Renderer, Settings};
    use std::{fs, io::BufWriter, path::PathBuf};
    let path = std::env::args_os().nth(1).map_or_else(
        || PathBuf::from("target/sgl-velox-offscreen.png"),
        PathBuf::from,
    );
    let adapter = pollster::block_on(
        wgpu::Instance::default().request_adapter(&wgpu::RequestAdapterOptions::default()),
    )?;
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))?;
    let settings = Settings {
        width: 256,
        height: 192,
        format: wgpu::TextureFormat::Rgba8Unorm,
    };
    let output = scene::target(&device, settings);
    let mut renderer = Renderer::new(&device, settings, &scene::red_card(&device, &queue))?;

    let render = |renderer: &mut Renderer| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        renderer.encode(&queue, &mut encoder, &output, &FrameInput::default())?;
        pollster::block_on(scene::read(&device, &queue, encoder, &output))
    };
    let pixels = render(&mut renderer)?;
    renderer.set_instances(0, &[scene::offscreen()])?;
    let empty = render(&mut renderer)?;
    let center = ((settings.height / 2 * settings.width + settings.width / 2) * 4) as usize;
    if pixels[center] <= pixels[center + 2] || empty[center] >= empty[center + 2] {
        return Err("expected the red foreground to move away and reveal the sky".into());
    }

    if let Some(parent) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut png = png::Encoder::new(
        BufWriter::new(fs::File::create(&path)?),
        settings.width,
        settings.height,
    );
    png.set_color(png::ColorType::Rgba);
    let mut writer = png.write_header()?;
    writer.write_image_data(&pixels)?;
    writer.finish()?;
    println!("{} rendered {}", adapter.get_info().name, path.display());
    Ok(())
}
