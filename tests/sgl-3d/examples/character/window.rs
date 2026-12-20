use super::{
    controls::Controls,
    kaze::{DT, Result},
    player::Input,
    render::{Gpu, Stage},
};
use sgl_3d::glam::{Quat, Vec3};
use sgl_capture::{VideoConfig, VideoQuality, VideoWriter};
use std::{sync::Arc, time::Instant};
use winit::{
    application::ApplicationHandler,
    event::{MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

const CAMERA: Vec3 = Vec3::new(-2.83, 0.6, -1.32);

pub fn record(path: String, replay: bool) -> Result<()> {
    let (gpu, _) = Gpu::new(&wgpu::Instance::default(), None)?;
    let [width, height] = [1920, 1080];
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        format,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let mut stage = Stage::new(gpu, [width, height], None, replay)?;
    let mut writer = VideoWriter::open(VideoConfig {
        quality: VideoQuality::High,
        ..VideoConfig::new(width, height, 60, path)
    })?;
    let mut controls = Controls::default();
    for i in 0..stage.player.duration() {
        let input = if replay {
            Input::default()
        } else {
            controls.demonstration(i)
        };
        stage.advance(input)?;
        stage.draw(&view, [width, height], 1., CAMERA, DT)?;
        let image = sgl_3d::read_output_texture(&stage.gpu.device, &stage.gpu.queue, &texture)?;
        writer.write_frame(&image.rgba8)?;
    }
    writer.finish()?;
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Play,
    Replay,
    Demo,
}

pub fn play(mode: Mode) -> Result<()> {
    let mut app = App {
        mode,
        live: None,
        error: None,
    };
    EventLoop::new()?.run_app(&mut app)?;
    app.error.map_or(Ok(()), Err)
}

struct App {
    mode: Mode,
    live: Option<Live>,
    error: Option<Box<dyn std::error::Error>>,
}

struct Live {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    stage: Stage,
    controls: Controls,
    dragging: bool,
    cursor: Option<f64>,
    yaw: f32,
    last: Instant,
    accumulator: f64,
}

impl Live {
    fn new(events: &ActiveEventLoop, mode: Mode) -> Result<Self> {
        let window = Arc::new(
            events.create_window(
                Window::default_attributes()
                    .with_title("SGL · Kaze")
                    .with_inner_size(winit::dpi::LogicalSize::new(1152, 648)),
            )?,
        );
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window.clone())?;
        let (gpu, adapter) = Gpu::new(&instance, Some(&surface))?;
        let [w, h] = window.inner_size().into();
        let mut config = surface
            .get_default_config(&adapter, w, h)
            .ok_or("No surface configuration")?;
        let caps = surface.get_capabilities(&adapter);
        let format = config.format.remove_srgb_suffix();
        if caps.formats.contains(&format) {
            config.format = format;
        }
        surface.configure(&gpu.device, &config);
        let stage = Stage::new(gpu, [w, h], Some((&config, &caps)), mode == Mode::Replay)?;
        window.request_redraw();
        Ok(Self {
            window,
            surface,
            config,
            stage,
            controls: Controls::default(),
            dragging: false,
            cursor: None,
            yaw: 0.,
            last: Instant::now(),
            accumulator: 1. / 60.,
        })
    }

    fn resize(&mut self) {
        let size = self.window.inner_size();
        if size.width > 0 && size.height > 0 {
            self.config.width = size.width;
            self.config.height = size.height;
            self.surface.configure(&self.stage.gpu.device, &self.config);
            self.window.request_redraw();
        }
    }

    fn frame(&mut self, mode: Mode, events: &ActiveEventLoop) -> Result<()> {
        use wgpu::CurrentSurfaceTexture::*;
        let output = match self.surface.get_current_texture() {
            Success(o) | Suboptimal(o) => o,
            Outdated | Lost => {
                self.resize();
                return Ok(());
            }
            Occluded => return Ok(()),
            Timeout => {
                self.window.request_redraw();
                return Ok(());
            }
            Validation => return Err("Surface acquisition failed".into()),
        };
        let now = Instant::now();
        let elapsed = (now - self.last).as_secs_f64().min(0.1);
        self.last = now;
        if self.stage.player.tick > 0 {
            self.accumulator += elapsed;
        }
        let mut finished = false;
        while self.accumulator >= 1. / 60. {
            let tick = self.stage.player.tick;
            if mode != Mode::Play && tick == self.stage.player.duration() {
                finished = true;
                break;
            }
            let input = match mode {
                Mode::Play => self.controls.sample(self.yaw),
                Mode::Replay => Input::default(),
                Mode::Demo => self.controls.demonstration(tick),
            };
            self.stage.advance(input)?;
            self.accumulator -= 1. / 60.;
        }
        let offset = if mode == Mode::Play {
            Quat::from_rotation_y(self.yaw) * Vec3::new(0., 0.94, -3.6)
        } else {
            CAMERA
        };
        let view = output.texture.create_view(&Default::default());
        self.stage.draw(
            &view,
            [self.config.width, self.config.height],
            (60. * self.accumulator).min(1.) as f32,
            offset,
            elapsed as f32,
        )?;
        self.window.pre_present_notify();
        self.stage.gpu.queue.present(output);
        if finished {
            events.exit()
        } else {
            self.window.request_redraw()
        }
        Ok(())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.live.is_some() {
            return;
        }
        match Live::new(events, self.mode) {
            Ok(window) => self.live = Some(window),
            Err(e) => {
                self.error = Some(e);
                events.exit()
            }
        }
    }
    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(live) = self.live.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Resized(_) => live.resize(),
            WindowEvent::Occluded(false) => {
                live.last = Instant::now();
                live.window.request_redraw()
            }
            WindowEvent::Focused(false) => {
                if self.mode == Mode::Play {
                    live.controls = Controls::default();
                }
                live.dragging = false;
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key
                    && !event.repeat
                {
                    let down = event.state.is_pressed();
                    if code == KeyCode::Escape && down {
                        events.exit();
                    } else if self.mode == Mode::Play {
                        if code == KeyCode::Backspace && down {
                            live.controls = Controls::default();
                            live.stage.player.restart();
                            live.accumulator = 1. / 60.;
                        } else {
                            live.controls.key(code, down);
                        }
                    }
                }
            }
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state,
                ..
            } => live.dragging = state.is_pressed(),
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(x) = live.cursor.replace(position.x)
                    && live.dragging
                {
                    live.yaw += (position.x - x) as f32 * 0.004;
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = live.frame(self.mode, events) {
                    self.error = Some(e);
                    events.exit();
                }
            }
            _ => {}
        }
    }
}
