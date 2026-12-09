//! #1016 (D-144, rendering.md 4): once warm, a frame of sorted sprites,
//! outlined text and UI widgets allocates nothing on the CPU, and a rendered
//! frame allocates only inside wgpu.
//!
//! A counting global allocator records a backtrace for every allocation the
//! test thread makes while a frame is measured. The CPU frame must record
//! none. A rendered frame's allocations must each have a wgpu frame on their
//! stack: wgpu allocates for every buffer write and submit, which D-144
//! leaves to it, while anything SGL allocates itself has no wgpu caller.
#![cfg(not(target_arch = "wasm32"))]
#![allow(unsafe_code, reason = "a counting allocator implements GlobalAlloc")]
#![allow(clippy::cast_precision_loss)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::backtrace::Backtrace;
use std::cell::{Cell, RefCell};

use sgl_2d::assets::{Assets, Texture};
use sgl_2d::canvas::text::{HAlign, TextChannel, TextRenderer, TextStyle, VAlign};
use sgl_2d::canvas::{
    Camera, DrawList, Gpu, LightFrame, LightingSpace, PointLight, Rect, Renderer, SpriteInstance,
};
use sgl_2d::ui::{FpsCounter, IconButton, NumberField, Slider, Ui, UiInput, UiKey};
use sgl_core::math::Vec2;

/// Forwards to the system allocator, recording a backtrace of each
/// allocation and reallocation on a thread that is measuring.
struct Recording;

thread_local! {
    static MEASURING: Cell<bool> = const { Cell::new(false) };
    /// Set while recording, so the recording's own allocations pass.
    static RECORDING: Cell<bool> = const { Cell::new(false) };
    static RECORDED: RefCell<Vec<Backtrace>> = const { RefCell::new(Vec::new()) };
}

fn record() {
    // `try_with`: thread-locals are gone while a thread exits.
    let measuring = MEASURING.try_with(Cell::get).unwrap_or(false);
    if !measuring || RECORDING.try_with(|r| r.replace(true)).unwrap_or(true) {
        return;
    }
    let trace = Backtrace::force_capture();
    RECORDED.with(|recorded| recorded.borrow_mut().push(trace));
    RECORDING.with(|r| r.set(false));
}

// SAFETY: every method forwards to `System` with the caller's arguments.
unsafe impl GlobalAlloc for Recording {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record();
        // SAFETY: forwarded unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record();
        // SAFETY: forwarded unchanged.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record();
        // SAFETY: forwarded unchanged.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Recording = Recording;

/// The backtraces of the allocations `frame` makes on this thread.
fn allocations(frame: impl FnOnce()) -> Vec<String> {
    RECORDED.with(|recorded| recorded.borrow_mut().clear());
    MEASURING.with(|m| m.set(true));
    frame();
    MEASURING.with(|m| m.set(false));
    let traces = RECORDED.with(RefCell::take);
    traces.iter().map(ToString::to_string).collect()
}

/// Whether a rendered backtrace passes through wgpu: a frame line
/// (`  12: <symbol>`) whose symbol, past any `<` or `&`, is in a crate whose
/// name starts `wgpu` (`wgpu`, `wgpu_core`, `wgpu_hal`, …).
fn inside_wgpu(trace: &str) -> bool {
    trace.lines().any(|line| {
        line.trim_start()
            .split_once(": ")
            .is_some_and(|(index, symbol)| {
                index.bytes().all(|b| b.is_ascii_digit())
                    && symbol.trim_start_matches(['<', '&']).starts_with("wgpu")
            })
    })
}

/// Fail with the first few offending backtraces.
fn assert_none(what: &str, offending: &[String]) {
    assert!(
        offending.is_empty(),
        "{what}: {} allocation(s); first:\n{}",
        offending.len(),
        offending
            .iter()
            .take(3)
            .map(|trace| trace.lines().take(40).collect::<Vec<_>>().join("\n"))
            .collect::<Vec<_>>()
            .join("\n----\n")
    );
}

/// What a frame shows: each a different set of UI paths.
#[derive(Clone, Copy, Debug)]
enum Phase {
    /// A focused line edit typed into (a character, then Backspace),
    /// labels, buttons, a checkbox, a scroll area, a masked field, a
    /// numeric field, an icon button and a hovered wrapping tooltip.
    Typing,
    /// An open dropdown popover over the same widgets.
    Dropdown,
    /// A confirmation modal over them.
    Modal,
    /// Tab pressed every frame, cycling focus through the widgets.
    Tab,
    /// Dragging a horizontal slider with changing formatted values each frame.
    SliderDrag,
}

const SLIDER: Rect = Rect {
    min: Vec2::new(10.0, 256.0),
    max: Vec2::new(250.0, 284.0),
};

const DROPDOWN: Rect = Rect {
    min: Vec2::new(300.0, 20.0),
    max: Vec2::new(420.0, 44.0),
};
const TOOLTIP_ANCHOR: Rect = Rect {
    min: Vec2::new(500.0, 300.0),
    max: Vec2::new(524.0, 324.0),
};
const OPTIONS: [&str; 4] = ["Easy", "Normal", "Hard", "Nightmare"];

/// A game's per-frame state, all of it reused across frames.
struct Game {
    assets: Assets<Texture>,
    ui: Ui,
    text: TextRenderer,
    list: DrawList,
    input: UiInput,
    fps: FpsCounter,
    draft: String,
    secret: String,
    value: f32,
    slider_value: f32,
    selected: usize,
    checked: bool,
    scroll: f32,
    frame: u32,
}

impl Game {
    fn new() -> Self {
        let mut assets = Assets::new();
        let ui = Ui::new(&mut assets);
        let text = TextRenderer::new(include_bytes!(
            "../../../crates/sgl-2d/tests/fixtures/IBMPlexSans-Regular.ttf"
        ))
        .expect("font loads");
        let mut secret = String::with_capacity(32);
        secret.push_str("hunter2");
        Self {
            assets,
            ui,
            text,
            list: DrawList::new(),
            input: UiInput::default(),
            fps: FpsCounter::new(),
            draft: String::from("Forest room"),
            secret,
            value: 12.5,
            slider_value: 25.0,
            selected: 1,
            checked: false,
            scroll: 0.0,
            frame: 0,
        }
    }

    /// Build one frame's draw list, as a game does each frame: input,
    /// sprites in an order the sort has to change, text, then the UI. The
    /// caller ends the text frame.
    #[allow(clippy::too_many_lines)]
    fn build(&mut self, phase: Phase) {
        let frame = self.frame;
        self.frame += 1;
        self.list.clear();
        let input = &mut self.input;
        input.mouse_pressed = false;
        input.mouse_released = false;
        input.mouse_down = false;
        input.chars.clear();
        input.keys.clear();
        input.backspace = false;
        input.mouse_pos = TOOLTIP_ANCHOR.min + Vec2::splat(4.0);
        input.dt = 0.0;
        match phase {
            // Typed characters and Backspace alternate, so the draft
            // returns to its length every second frame.
            Phase::Typing if frame.is_multiple_of(2) => input.chars.push('x'),
            Phase::Typing => input.backspace = true,
            // The first frame opens the dropdown; later ones keep it open.
            Phase::Dropdown if !self.ui.any_popup_open() => {
                input.mouse_pos = DROPDOWN.min + Vec2::splat(4.0);
                input.mouse_pressed = true;
                input.mouse_down = true;
            }
            Phase::Dropdown | Phase::Modal => {}
            Phase::Tab => input.keys.push(UiKey::Tab),
            // First frame captures the slider; subsequent frames drag between
            // two x coordinates so the displayed value changes every frame.
            Phase::SliderDrag if !self.ui.pointer_captured() => {
                input.mouse_pos = Vec2::new(SLIDER.min.x + 60.0, SLIDER.min.y + 14.0);
                input.mouse_pressed = true;
                input.mouse_down = true;
            }
            Phase::SliderDrag => {
                let x = if frame.is_multiple_of(2) {
                    SLIDER.min.x + 60.0
                } else {
                    SLIDER.max.x - 60.0
                };
                input.mouse_pos = Vec2::new(x, SLIDER.min.y + 14.0);
                input.mouse_down = true;
            }
        }

        // World sprites in descending z, screen sprites interleaved.
        let white = self.ui.white_texture();
        for i in 0..40u16 {
            self.list.push(SpriteInstance {
                z: f32::from(40 - i),
                ..SpriteInstance::new(white, Vec2::new(f32::from(i) * 20.0, 100.0))
            });
            self.list.push_screen(SpriteInstance {
                z: f32::from(i % 7) - 3.0,
                scale: Vec2::splat(4.0),
                ..SpriteInstance::new(white, Vec2::new(f32::from(i) * 10.0, 500.0))
            });
        }

        // HUD text: outlined, shadowed, rotated, aligned and in the world.
        let hud = TextStyle::new(20.0, [1.0; 4])
            .with_outline(2.0)
            .with_shadow(Vec2::new(2.0, 2.0), 1.0);
        self.text.draw(
            "Score 1234",
            Vec2::new(10.0, 10.0),
            &hud,
            5.0,
            TextChannel::Screen,
        );
        self.text.draw_rotated(
            "Wave 7",
            Vec2::new(600.0, 40.0),
            Vec2::new(620.0, 50.0),
            0.3,
            &hud,
            5.0,
            TextChannel::Screen,
        );
        self.text.draw_in_rect(
            "Paused",
            Rect::new(0.0, 200.0, 960.0, 40.0),
            HAlign::Center,
            VAlign::Center,
            &TextStyle::new(28.0, [1.0; 4]).with_outline(1.0),
            6.0,
            TextChannel::Screen,
        );
        self.text.draw(
            "-12",
            Vec2::new(300.0, 120.0),
            &TextStyle::new(16.0, [1.0, 0.2, 0.2, 1.0]).with_outline(1.0),
            50.0,
            TextChannel::World,
        );
        if self.fps.tick(0.6) {
            // Refreshes every second frame.
        }

        let mut ui = self.ui.begin(&mut self.text, &mut self.list, &self.input);
        let px = 16.0;
        ui.panel(Rect::new(0.0, 0.0, 480.0, 400.0));
        ui.label(
            Rect::new(10.0, 60.0, 200.0, 20.0),
            self.fps.text(),
            &TextStyle::new(px, [1.0; 4]).with_outline(1.0),
            HAlign::Left,
            VAlign::Center,
        );
        ui.button("play", Rect::new(10.0, 90.0, 120.0, 28.0), "Play", px);
        ui.button("quit", Rect::new(140.0, 90.0, 120.0, 28.0), "Quit", px);
        ui.checkbox(
            "music",
            Rect::new(10.0, 124.0, 200.0, 24.0),
            "Music",
            px,
            &mut self.checked,
        );
        if matches!(phase, Phase::Typing) {
            ui.focus("name");
        }
        ui.line_edit(
            "name",
            Rect::new(10.0, 154.0, 240.0, 28.0),
            &mut self.draft,
            40,
            px,
        );
        ui.password_edit_clear(
            "secret",
            Rect::new(10.0, 188.0, 240.0, 28.0),
            &mut self.secret,
            32,
            px,
        );
        ui.number_field(
            "count",
            Rect::new(10.0, 222.0, 240.0, 28.0),
            &mut self.value,
            NumberField::default().decimals(3),
            px,
        );
        ui.slider(
            Slider::new("gain", SLIDER, 0.0, 100.0)
                .label("Gain")
                .step(0.5)
                .decimals(2)
                .px(px),
            &mut self.slider_value,
        );
        let area = Rect::new(260.0, 60.0, 200.0, 120.0);
        ui.scroll_area_begin("list", area, 400.0, &mut self.scroll);
        for row in 0..12u16 {
            let y = area.min.y - self.scroll + f32::from(row) * 30.0;
            ui.button(
                "row",
                Rect::new(area.min.x, y, 180.0, 28.0),
                OPTIONS[usize::from(row) % OPTIONS.len()],
                px,
            );
        }
        ui.scroll_area_end(&mut self.scroll);
        ui.icon_button(
            "lock",
            TOOLTIP_ANCHOR,
            "L",
            px,
            IconButton {
                selected: false,
                disabled: true,
            },
        );
        let viewport = Rect::new(0.0, 0.0, 960.0, 540.0);
        ui.tooltip_for(
            "lock",
            TOOLTIP_ANCHOR,
            viewport,
            "Locked until the first boss falls, which unlocks every door in the keep",
            14.0,
        );
        ui.dropdown("mode", DROPDOWN, &OPTIONS, &mut self.selected, px);
        if matches!(phase, Phase::Modal) {
            ui.confirm_modal(
                "quit?",
                viewport,
                "Quit",
                "Unsaved progress is lost.",
                "Quit",
                "Stay",
                px,
            );
        }
        ui.end();
    }
}

const PHASES: [Phase; 5] = [
    Phase::Typing,
    Phase::Dropdown,
    Phase::Modal,
    Phase::Tab,
    Phase::SliderDrag,
];
/// Frames that warm every buffer to its high-water mark (glyphs rasterize,
/// scratch grows, the dropdown opens), then frames measured. Tab focus
/// cycles through fewer widgets than the measured frames' period allows.
const WARM: u32 = 24;
const MEASURED: u32 = 4;

/// Sorting the draw list, laying out outlined, shadowed and rotated text,
/// the FPS label and every UI phase allocate nothing once warm.
#[test]
fn a_warm_cpu_frame_allocates_nothing() {
    let mut game = Game::new();
    for phase in PHASES {
        // Pages change only while new glyphs rasterize, during warm-up;
        // nothing reads them here.
        for _ in 0..WARM {
            game.build(phase);
            game.text.end_frame(&mut game.assets, &mut game.list);
            game.list.sort();
        }
        let recorded = allocations(|| {
            for _ in 0..MEASURED {
                game.build(phase);
                game.text.end_frame(&mut game.assets, &mut game.list);
                game.list.sort();
            }
        });
        assert_none(&format!("{phase:?} frames"), &recorded);
        // The phase did what it is meant to measure.
        match phase {
            Phase::Typing => assert!(game.ui.has_focus(), "the line edit is focused"),
            Phase::Dropdown => assert!(game.ui.any_popup_open(), "the dropdown is open"),
            Phase::Modal | Phase::Tab => assert!(game.ui.keyboard_captured()),
            Phase::SliderDrag => assert!(game.ui.pointer_captured(), "the slider is dragging"),
        }
        assert!(game.list.screen.len() > 20 && game.list.world.len() > 20);
        assert!(
            game.list.screen.is_sorted_by(|a, b| a.z <= b.z),
            "the screen channel is sorted"
        );
    }
}

/// The same frames rendered — `SpritePass` and `LightPass` prepared, every
/// pass encoded and submitted, lit by shadowed lights, with the HUD-only
/// path (`encode_screen` into the game's encoder) in alternate frames —
/// allocate only inside wgpu once warm.
#[test]
fn a_warm_rendered_frame_allocates_only_inside_wgpu() {
    let gpu = match Gpu::headless() {
        Ok(gpu) => gpu,
        Err(error) => {
            assert!(
                !std::env::var("SGL_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0"),
                "required GPU: {error}"
            );
            eprintln!("skipping GPU allocation test: {error}");
            return;
        }
    };
    let mut renderer = Renderer::headless(&gpu, 960, 540, [0.1; 3], LightingSpace::Linear);
    let mut game = Game::new();
    let white = game.ui.white_texture();
    renderer
        .upload_texture(&gpu, white, game.assets.get(white).unwrap())
        .unwrap();
    let camera = Camera::new(960, 540);
    let lighting = LightFrame {
        canvas_modulate: [0.3, 0.3, 0.4, 1.0],
        lights: vec![
            PointLight {
                shadows: true,
                ..PointLight::analytic(Vec2::new(200.0, 150.0), 300.0, 1.0)
            },
            PointLight::analytic(Vec2::new(700.0, 300.0), 200.0, 2.0),
        ],
        occluders: vec![vec![
            Vec2::new(250.0, 100.0),
            Vec2::new(300.0, 100.0),
            Vec2::new(300.0, 140.0),
            Vec2::new(250.0, 140.0),
        ]],
    };
    let mut uploads = 0;
    let mut render = |game: &mut Game, phase: Phase, hud_only: bool| {
        game.build(phase);
        // Pages change only while warm-up rasterizes new glyphs.
        for &page in game.text.end_frame(&mut game.assets, &mut game.list) {
            renderer
                .upload_texture(&gpu, page, game.assets.get(page).unwrap())
                .unwrap();
            uploads += 1;
        }
        if hud_only {
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("game frame"),
                });
            renderer.encode_screen(&gpu, &mut encoder, &mut game.list);
            gpu.queue.submit([encoder.finish()]);
        } else {
            renderer.render_scene(&gpu, &mut game.list, &camera, &lighting);
        }
    };
    for phase in PHASES {
        for i in 0..WARM {
            render(&mut game, phase, i % 2 == 1);
        }
        let recorded = allocations(|| {
            for i in 0..MEASURED {
                render(&mut game, phase, i % 2 == 1);
            }
        });
        let sgl: Vec<String> = recorded.into_iter().filter(|t| !inside_wgpu(t)).collect();
        assert_none(&format!("rendered {phase:?} frames outside wgpu"), &sgl);
    }
    assert!(uploads > 0, "the glyph pages reached the renderer");
}
