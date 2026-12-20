//! Cross-platform GPU checks. Inputs, submission and pixels belong to the
//! caller. No optional adapter features or scene assets are required.
use crate::scene::{self, panel};
use sgl_velox::{
    Camera, Emitter, FrameInput, PointLight, Reflection, Renderer, Scene, Settings, Sun, Water,
};
use std::{
    error::Error,
    sync::{Arc, Mutex},
};
use wgpu::{Device, Queue, TextureFormat};

pub type Outcome = Result<String, Box<dyn Error>>;
pub const SETTINGS: Settings = Settings {
    width: 128,
    height: 96,
    format: TextureFormat::Rgba8Unorm,
};

pub struct Gpu {
    pub device: Device,
    pub queue: Queue,
    uncaptured: Arc<Mutex<Vec<String>>>,
}

impl Gpu {
    pub async fn new(adapter: &wgpu::Adapter) -> Result<Self, Box<dyn Error>> {
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await?;
        let uncaptured = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&uncaptured);
        device.on_uncaptured_error(Arc::new(move |error| {
            sink.lock().unwrap().push(error.to_string());
        }));
        Ok(Self {
            device,
            queue,
            uncaptured,
        })
    }

    pub async fn checked(&self, check: impl Future<Output = Outcome>) -> Outcome {
        let internal = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = check.await;
        let errors = [
            validation.pop().await,
            oom.pop().await,
            internal.pop().await,
        ];
        let mut uncaptured = self.uncaptured.lock().unwrap();
        uncaptured.extend(errors.into_iter().flatten().map(|e| e.to_string()));
        if !uncaptured.is_empty() {
            return Err(std::mem::take(&mut *uncaptured).join("\n").into());
        }
        result
    }

    pub(super) async fn capture(
        &self,
        renderer: &mut Renderer,
        settings: Settings,
        frame: &FrameInput<'_>,
    ) -> Result<Vec<u8>, Box<dyn Error>> {
        let output = scene::target(&self.device, settings);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        renderer.encode(&self.queue, &mut encoder, &output, frame)?;
        scene::read(&self.device, &self.queue, encoder, &output).await
    }

    async fn draw(
        &self,
        scene: &Scene<'_>,
        settings: Settings,
        frame: &FrameInput<'_>,
    ) -> Result<Vec<u8>, Box<dyn Error>> {
        let mut renderer = Renderer::new(&self.device, settings, scene)?;
        self.capture(&mut renderer, settings, frame).await
    }

    pub async fn sky(&self) -> Outcome {
        let image = self
            .draw(&Scene::default(), SETTINGS, &FrameInput::default())
            .await?;
        let sky = pixel(&image, SETTINGS.width, 16, 12);
        if sky[3] != 255 || sky[2] <= sky[0] || sky[2] < 20 {
            return Err(format!("expected an opaque blue sky, got {sky:?}").into());
        }
        Ok(format!("sky {sky:?}"))
    }

    pub async fn move_card(&self) -> Outcome {
        let card = scene::red_card(&self.device, &self.queue);
        let mut renderer = Renderer::new(&self.device, SETTINGS, &card)?;
        let input = FrameInput::default();
        let visible = self.capture(&mut renderer, SETTINGS, &input).await?;
        foreground(&visible, SETTINGS)?;
        renderer.set_instances(0, &[scene::offscreen()])?;
        let moved = self.capture(&mut renderer, SETTINGS, &input).await?;
        renderer.set_instances(0, &[])?;
        let empty = self.capture(&mut renderer, SETTINGS, &input).await?;
        let after = center(&moved);
        if after[2] <= after[0] || moved != empty {
            return Err(format!("out-of-view card left pixels behind, center {after:?}").into());
        }
        Ok(format!("red {:?} to sky {after:?}", center(&visible)))
    }

    pub async fn resize(&self) -> Outcome {
        let card = scene::red_card(&self.device, &self.queue);
        let mut renderer = Renderer::new(&self.device, SETTINGS, &card)?;
        for (width, height) in [(137, 99), (85, 63)] {
            renderer.resize(width, height)?;
            let settings = Settings {
                width,
                height,
                ..SETTINGS
            };
            let image = self
                .capture(&mut renderer, settings, &FrameInput::default())
                .await?;
            foreground(&image, settings)?;
        }
        Ok("card projected at both odd extents".into())
    }

    pub async fn encoding(&self) -> Outcome {
        let scene = scene::red_card(&self.device, &self.queue);
        let frame = FrameInput::default();
        let rgba = self.draw(&scene, SETTINGS, &frame).await?;
        foreground(&rgba, SETTINGS)?;
        let mut peak = 0;
        for format in [
            TextureFormat::Bgra8Unorm,
            TextureFormat::Rgba8UnormSrgb,
            TextureFormat::Bgra8UnormSrgb,
        ] {
            let mut other = self
                .draw(&scene, Settings { format, ..SETTINGS }, &frame)
                .await?;
            if matches!(
                format,
                TextureFormat::Bgra8Unorm | TextureFormat::Bgra8UnormSrgb
            ) {
                for sample in other.chunks_exact_mut(4) {
                    sample.swap(0, 2);
                }
            }
            let worst = rgba
                .iter()
                .zip(other)
                .map(|(a, b)| a.abs_diff(b))
                .max()
                .unwrap();
            // The hardware sRGB OETF and final UNORM quantization can round
            // differently. A second transfer shifts midtones by tens of codes.
            if worst > if format.is_srgb() { 3 } else { 1 } {
                return Err(format!("{format:?} display codes differ by up to {worst}").into());
            }
            peak = peak.max(worst);
        }
        Ok(format!("largest display-code difference {peak}"))
    }

    pub async fn lights(&self) -> Outcome {
        let mut panel_scene = Scene {
            batches: vec![panel(
                &self.device,
                &self.queue,
                [0., 2., -4.],
                [1.2, 0.9],
                false,
                [196, 196, 196, 255],
            )],
            sun: Sun {
                direction: [0.8, 0.5, 0.],
                intensity: 0.15,
                ..Sun::default()
            },
            ..Scene::default()
        };
        let frame = above_water();
        let dark = center(&self.draw(&panel_scene, SETTINGS, &frame).await?);
        panel_scene.lights.push(PointLight {
            position: [0., 2., -2.5],
            range: 8.,
            color: [0.04, 1., 0.04],
            intensity: 36.,
            radius: 0.25,
            specular: 0.3,
        });
        let direct = center(&self.draw(&panel_scene, SETTINGS, &frame).await?);
        panel_scene.lights.clear();
        panel_scene.emitters.push(Emitter {
            position: [0., 2., -3.5],
            power: 2.,
            color: [1., 0., 0.],
            phase: 0.,
        });
        let indirect = center(&self.draw(&panel_scene, SETTINGS, &frame).await?);
        if direct[1] <= dark[1].saturating_add(30)
            || direct[1] <= direct[0].max(direct[2])
            || indirect[0] <= dark[0].saturating_add(30)
            || indirect[0] <= indirect[1].max(indirect[2])
        {
            return Err(format!("expected green direct and red indirect light, got {dark:?} -> {direct:?}, {indirect:?}").into());
        }
        Ok(format!(
            "unlit {dark:?}, direct {direct:?}, indirect {indirect:?}"
        ))
    }

    pub async fn shadows(&self) -> Outcome {
        // A sun ray from the wall center moves up two metres per metre
        // toward the camera. The slab intersects that ray above the frustum.
        let scene = Scene {
            batches: vec![
                panel(
                    &self.device,
                    &self.queue,
                    [0., 2., -4.],
                    [2.4, 1.],
                    false,
                    [210, 210, 210, 255],
                ),
                panel(
                    &self.device,
                    &self.queue,
                    [0., 5., -2.5],
                    [0.8, 0.8],
                    true,
                    [80, 80, 80, 255],
                ),
            ],
            sun: Sun {
                direction: [0., 2., 1.],
                intensity: 14.,
                ..Sun::default()
            },
            ..Scene::default()
        };
        let mut renderer = Renderer::new(&self.device, SETTINGS, &scene)?;
        let frame = above_water();
        let before = self.capture(&mut renderer, SETTINGS, &frame).await?;
        renderer.set_instances(1, &[])?;
        let after = self.capture(&mut renderer, SETTINGS, &frame).await?;
        let shadowed = center(&before);
        let side = pixel(&before, SETTINGS.width, 31, 48);
        let cleared = center(&after);
        if side[1].min(cleared[1]) <= shadowed[1].saturating_add(15) {
            return Err(format!(
                "expected the shadow to clear, center {shadowed:?} -> {cleared:?}, side {side:?}"
            )
            .into());
        }
        Ok(format!("center {shadowed:?} -> {cleared:?}"))
    }

    pub async fn reflection(&self) -> Outcome {
        // The real tour style runs without the GLBs. The panel remains in
        // the main view throughout. Only its contribution to the mirror changes.
        let mut scene = Scene {
            batches: vec![panel(
                &self.device,
                &self.queue,
                [0., 2., -12.],
                [3., 1.5],
                false,
                [255, 10, 8, 255],
            )],
            sun: Sun {
                direction: [0., 1., 1.],
                intensity: 12.,
                ..Sun::default()
            },
            water: Some(Water {
                coast: scene::solid(
                    &self.device,
                    &self.queue,
                    TextureFormat::Rgba8Unorm,
                    [255; 4],
                ),
                origin: [-48., -88.],
            }),
            style: Some(include_str!("../thalassa/style.wgsl")),
            ..Scene::default()
        };
        let frame = FrameInput {
            reflection: Reflection {
                height: 1.,
                separate_view: true,
            },
            ..above_water()
        };
        let reflected = self.draw(&scene, SETTINGS, &frame).await?;
        scene.batches[0].reflect = false;
        let omitted = self.draw(&scene, SETTINGS, &frame).await?;
        // Image of (0,2,-12) in Y=0 is four metres below the eye.
        // At 60 degrees vertical FOV it projects near row 76. Sample
        // inside the reflected panel, allowing for the animated normal.
        let patch = |image: &[u8]| -> i32 {
            let mut red = 0;
            for y in 72..80 {
                for x in 58..70 {
                    let [r, g, _, _] = pixel(image, SETTINGS.width, x, y);
                    red += i32::from(r) - i32::from(g);
                }
            }
            red / 96
        };
        let reflected_red = patch(&reflected);
        let sky_red = patch(&omitted);
        if reflected_red <= sky_red + 10 || center(&omitted)[0] <= center(&omitted)[1] {
            return Err(format!(
                "expected a red reflection, R-G {reflected_red} vs {sky_red}, foreground {:?}",
                center(&omitted)
            )
            .into());
        }
        Ok(format!("reflected R-G {reflected_red} vs sky {sky_red}"))
    }
}

pub(super) fn above_water() -> FrameInput<'static> {
    FrameInput {
        camera: Camera {
            eye: [0., 2., 0.],
            ..Camera::default()
        },
        ..FrameInput::default()
    }
}

pub fn pixel(image: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let offset = ((y * width + x) * 4) as usize;
    image[offset..offset + 4].try_into().unwrap()
}

pub(super) fn center(image: &[u8]) -> [u8; 4] {
    pixel(
        image,
        SETTINGS.width,
        SETTINGS.width / 2,
        SETTINGS.height / 2,
    )
}

pub fn foreground(image: &[u8], settings: Settings) -> Outcome {
    let Settings { width, height, .. } = settings;
    let card = pixel(image, width, width / 2, height / 2);
    let sky = pixel(image, width, width / 8, height / 8);
    if card[3] != 255
        || sky[3] != 255
        || card[0] <= card[1].max(card[2]).saturating_add(30)
        || sky[2] <= sky[0]
    {
        return Err(format!("expected red foreground and blue sky, got {card:?}, {sky:?}").into());
    }
    // A 2.4 m panel 4 m away spans (2.4/8)*sqrt(3) viewport heights
    // at 60 degrees vertical FOV. Allow an antialiased pixel on either edge.
    let red = (0..width)
        .filter(|&x| {
            let [r, g, b, _] = pixel(image, width, x, height / 2);
            r > g.max(b).saturating_add(30)
        })
        .count();
    let expected = 0.3 * 3_f64.sqrt() * f64::from(height);
    if (f64::from(u32::try_from(red)?) - expected).abs() > 2. {
        return Err(format!("expected {expected:.1} red pixels across the card, got {red}").into());
    }
    Ok(format!("card {card:?}, sky {sky:?}"))
}
