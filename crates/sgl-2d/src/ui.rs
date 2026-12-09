//! Immediate-mode UI over the [`DrawList`] screen channel (AR-6): the app
//! rebuilds every widget each frame; the only retained state is interaction
//! (which widget the mouse went down on, which line-edit has focus, a blink
//! clock).
//!
//! Frame shape:
//! ```text
//!   let mut frame = ui.begin(&mut text, &mut list, &input); // UiInput from the app
//!   frame.panel(..); frame.button(..); frame.line_edit(..);
//!   frame.end();
//!   let uploads = text.end_frame(&mut assets.textures, &mut list);
//!   // upload `uploads` + render `list`
//! ```
//!
//! The app owns input translation: it fills [`UiInput`] (mouse in **logical**
//! pixels, printable chars, navigation/edit commands) from whatever platform
//! events it receives — `ui` never touches `platform`. Translate platform
//! select-all/copy/cut shortcuts to [`UiKey`], supply clipboard paste text in
//! [`UiInput::paste`], and drain [`Ui::take_clipboard_text`] to the clipboard.
//! After ending the frame, consult [`Ui::keyboard_captured`] before dispatching
//! world shortcuts so Tab, activation, editing and Escape have one owner.
//! Widgets use stable names for focus and edit selection. Tab traverses visible
//! widgets in the preceding frame's submission order (Shift reverses), wrapping
//! and staying inside the open popup/modal. Missing or fully clipped widgets
//! lose focus at frame end. `has_focus` retains its text-input meaning.
//!
//! [`UiTheme::default`] preserves the original translucent game palette;
//! [`UiTheme::tools_dark`] and [`UiTheme::tools_light`] provide opaque tool
//! chrome. Copy [`Ui::theme`] for caller-composed labels and surfaces. Buttons
//! **act on press-down**, not release.
//!
//! # Composing tools (including agent-authored interfaces)
//!
//! Derive layout and input from the current logical viewport in points, not a
//! fixed resolution. Map physical pointer coordinates through the platform's
//! DPI/letterbox transform once; configure text raster scale for that mapping.
//! Bound pane sizes against the viewport; [`UiFrame::splitter`] only changes a
//! caller-owned extent. Measure labels with [`TextRenderer::measure`], reserve
//! trailing row actions first, then clip or wrap the remaining label/help area.
//! Give each overflowing region one [`UiFrame::scroll_area_begin`] and its own offset,
//! passed again to [`UiFrame::scroll_area_end`]; nested areas take the wheel innermost
//! first. Restore enclosing clips and keep fixed toolbars outside scrolling content.
//!
//! Use text for unfamiliar/consequential commands and compact icons for repeated
//! familiar actions. Pair icons with [`UiFrame::tooltip_for`] using the same
//! stable name: keyboard focus also reveals help, including disabled reasons.
//! Keep hit targets larger than glyphs and retain visible focus/selection marks;
//! state must not depend only on color. Submit in useful keyboard traversal order.
//! Route keyboard/pointer capture before game shortcuts or world gestures, and
//! cancel interactions on window focus loss. The game owns layout, persistence,
//! undo and confirmation; use explicit labels such as “Delete layer”/“Cancel”.
//! See `specs/client.md` tool composition and the runnable `tool_ui` example.

// Immediate input snapshots intentionally expose independent edge/state flags;
// bounded widget indices and frame counters are converted to logical pixels.
#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::items_after_statements,
    clippy::struct_excessive_bools
)]

use crate::assets::{Assets, Handle, Texture};
use crate::canvas::draw::{DrawList, Rect, Shape, SpriteInstance};
use crate::canvas::text::{HAlign, TextChannel, TextRenderer, TextStyle, VAlign};
use sgl_core::math::Vec2;

mod button;
mod input;
mod layout;
mod number_field;
mod popup;
mod slider;
#[cfg(test)]
mod test_ui;
mod text_edit;
mod theme;

pub use crate::fps::FpsCounter;
pub use button::IconButton;
pub use input::{UiInput, UiKey};
pub use layout::{Splitter, SplitterAxis, SplitterResponse, UiCursor};
pub use number_field::NumberField;
pub use slider::Slider;
pub use theme::UiTheme;

use input::FocusTarget;
use layout::SplitterDrag;
use number_field::NumberDrag;
use text_edit::EditState;

// --- Godot-4-default-theme-ish palette (sRGB, straight alpha). ---

/// Panel background (Godot default `Panel` style box).
pub const PANEL_COLOR: [f32; 4] = [0.1, 0.1, 0.1, 0.6];
const BUTTON_NORMAL: [f32; 4] = [0.1, 0.1, 0.1, 0.6];
const BUTTON_HOVER: [f32; 4] = [0.225, 0.225, 0.225, 0.6];
const BUTTON_PRESSED: [f32; 4] = [0.0, 0.0, 0.0, 0.6];
const FONT_NORMAL: [f32; 4] = [0.875, 0.875, 0.875, 1.0];
const FONT_HOVER: [f32; 4] = [0.95, 0.95, 0.95, 1.0];
const FONT_PRESSED: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
/// Godot default accent blue (focus/selection borders).
const ACCENT: [f32; 4] = [0.44, 0.73, 0.98, 1.0];
const CARET: [f32; 4] = [0.95, 0.95, 0.95, 1.0];
/// Caret blink period in seconds (on for the first half).
const CARET_BLINK: f32 = 1.0;
/// Non-title text carries a 1 px black outline (PR-9: outline 10 for the
/// title, 1 elsewhere).
const WIDGET_OUTLINE: f32 = 1.0;

/// FNV-1a's 64-bit offset basis and prime.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x100_0000_01b3;

/// `hash` advanced over `bytes` (FNV-1a), so a name's identity can be
/// extended with a suffix without building the joined string.
fn fnv1a(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Stable widget identity, hashed from the caller's name string (FNV-1a).
fn widget_id(name: &str) -> u64 {
    fnv1a(FNV_OFFSET, name.as_bytes())
}

/// The identity of the part named `{name}{suffix}` (a numeric field's
/// `name.dec`), hashed without building the name.
fn widget_id_suffix(name: &str, suffix: &str) -> u64 {
    fnv1a(widget_id(name), suffix.as_bytes())
}

/// The identity of the part named `{name}{suffix}{index}` in decimal (a
/// dropdown row's `name.opt3`), hashed without building the name.
fn widget_id_indexed(name: &str, suffix: &str, index: usize) -> u64 {
    // usize::MAX has 20 decimal digits.
    let mut digits = [0u8; 20];
    let mut at = digits.len();
    let mut rest = index;
    loop {
        at -= 1;
        digits[at] = b'0' + u8::try_from(rest % 10).expect("a decimal digit");
        rest /= 10;
        if rest == 0 {
            break;
        }
    }
    fnv1a(widget_id_suffix(name, suffix), &digits[at..])
}

fn contains(rect: &Rect, p: Vec2) -> bool {
    p.x >= rect.min.x && p.x < rect.max.x && p.y >= rect.min.y && p.y < rect.max.y
}

const SCROLLBAR_TRACK: [f32; 4] = [0.0, 0.0, 0.0, 0.35];
const SCROLLBAR_THUMB: [f32; 4] = [0.5, 0.5, 0.5, 0.8];
const SCROLLBAR_THUMB_HOVER: [f32; 4] = [0.65, 0.65, 0.65, 0.9];
/// Millions of exactly representable integer z steps per band keep panels
/// below popovers and modals even when submitted later. Cursors saturate
/// within their band; the draw list's stable sort keeps equal-z push order.
const OVERLAY_Z: f32 = 2_097_152.0;
const POPOVER_Z: f32 = 4_194_304.0;
const MODAL_Z: f32 = 8_388_608.0;
/// f32 represents every integer through 2^24 exactly.
const MAX_UI_Z: f32 = 16_777_216.0;
/// Popover/modal backdrop colors.
const POPOVER_BG: [f32; 4] = [0.08, 0.08, 0.08, 0.98];
const MODAL_DIM: [f32; 4] = [0.0, 0.0, 0.0, 0.55];

/// Persistent UI interaction state + the shared 1×1 white texture used for
/// every flat rect. Create once; `begin` each frame.
pub struct Ui {
    white: Handle<Texture>,
    theme: UiTheme,
    /// Widget the primary button went down on (pressed visual until release).
    active: Option<u64>,
    /// Focused widget.
    focus: Option<u64>,
    focus_order: Vec<FocusTarget>,
    /// The vector the next frame fills its focus order into: the frames
    /// alternate between it and `focus_order` (D-144).
    focus_order_next: Vec<FocusTarget>,
    edit: EditState,
    keyboard_captured: bool,
    clipboard_text: Option<String>,
    /// Caret-blink clock, advanced by `UiInput::dt`.
    clock: f32,
    /// The open dropdown/popover, if any (retained across frames).
    open_popup: Option<u64>,
    /// Overlay panel regions drawn **last** frame: ordinary widgets ignore
    /// the mouse inside them this frame, so a click on a panel never falls
    /// through to the widget underneath.
    blocked: Vec<Rect>,
    /// The next frame's blockers, alternating with `blocked`.
    blocked_next: Vec<Rect>,
    /// A frame's open scroll areas, reused.
    scroll_scopes: Vec<layout::ScrollScope>,
    /// Scratch the widgets reuse every frame instead of allocating: a
    /// numeric field's shown value, a masked field's bullets, a text edit's
    /// characters (zeroed after each use), and a tooltip's wrapped lines as
    /// byte ranges of its text.
    scratch: UiScratch,
    /// The previous frame's popover owner and visible rect. Its shield
    /// lasts through the selection frame so the press cannot fall through.
    popover_blocked: Option<(u64, Rect)>,
    /// A modal was drawn last frame: widgets outside its scope ignore input.
    modal_blocking: bool,
    modal_scope: Option<u64>,
    /// Scrollbar-thumb drag: `(widget id, grab offset within the thumb)`.
    thumb_drag: Option<(u64, f32)>,
    /// A numeric field's value scrub in progress (see [`UiFrame::number_field`]).
    number_drag: Option<NumberDrag>,
    /// The text of the numeric field that has keyboard focus (the field
    /// re-parses it whenever it changes; dropped with the focus).
    number_edit: String,
    splitter_drag: Option<SplitterDrag>,
    /// Horizontal slider drag in progress (widget id).
    slider_drag: Option<u64>,
    pointer_consumed: bool,
}

/// [`Ui`]'s per-widget scratch buffers (see `Ui::scratch`).
#[derive(Default)]
struct UiScratch {
    text: String,
    chars: Vec<char>,
    tooltip: String,
    lines: Vec<(usize, usize)>,
}

impl Ui {
    /// Register the shared white pixel texture in `assets` and build the UI
    /// state. The app must upload [`white_texture`](Self::white_texture) to
    /// the renderer once, like any other texture.
    pub fn new(assets: &mut Assets<Texture>) -> Self {
        let white = crate::assets::white_texture(assets);
        Self {
            white,
            theme: UiTheme::default(),
            active: None,
            focus: None,
            focus_order: Vec::new(),
            focus_order_next: Vec::new(),
            edit: EditState::default(),
            keyboard_captured: false,
            clipboard_text: None,
            clock: 0.0,
            open_popup: None,
            blocked: Vec::new(),
            blocked_next: Vec::new(),
            scroll_scopes: Vec::new(),
            scratch: UiScratch::default(),
            popover_blocked: None,
            modal_blocking: false,
            modal_scope: None,
            thumb_drag: None,
            number_drag: None,
            number_edit: String::new(),
            splitter_drag: None,
            slider_drag: None,
            pointer_consumed: false,
        }
    }

    /// Select semantic colors for subsequent frames. Interaction state survives
    /// theme changes; the game owns choosing and persisting the preference.
    pub fn set_theme(&mut self, theme: UiTheme) {
        self.theme = theme;
    }

    /// Current semantic colors, also available to caller-composed labels/rects.
    #[must_use]
    pub fn theme(&self) -> &UiTheme {
        &self.theme
    }

    /// The shared 1×1 white texture handle (upload once at startup). This is
    /// the same handle [`crate::assets::white_texture`] hands every other
    /// consumer, so the UI and an overlay share one upload.
    #[must_use]
    pub fn white_texture(&self) -> Handle<Texture> {
        self.white
    }

    /// Whether a splitter or slider owns the pointer, including outside its
    /// rect. Suppress world drags while true, including the release/removal
    /// frame. Release, removal and
    /// [`cancel_interactions`](Self::cancel_interactions) end capture.
    #[must_use]
    pub fn pointer_captured(&self) -> bool {
        self.pointer_consumed || self.splitter_drag.is_some() || self.slider_drag.is_some()
    }

    /// Whether a line-edit currently has keyboard focus (the app can use
    /// this to suppress game hotkeys while typing).
    #[must_use]
    pub fn has_focus(&self) -> bool {
        self.focus.is_some() && self.edit.id == self.focus
    }

    /// Whether this frame belongs to the UI keyboard interaction. Query after
    /// `UiFrame::end` before dispatching world actions; includes Tab and Escape
    /// even when those commands remove focus or dismiss a popup.
    #[must_use]
    pub fn keyboard_captured(&self) -> bool {
        self.keyboard_captured || self.focus.is_some() || self.any_popup_open()
    }

    /// Drain a copy/cut request and write it to the platform clipboard. Secret
    /// fields never export their contents. Paste arrives through `UiInput::paste`.
    pub fn take_clipboard_text(&mut self) -> Option<String> {
        self.clipboard_text.take()
    }

    #[cfg(test)]
    fn is_focused_name(&self, name: &str) -> bool {
        self.focus == Some(widget_id(name))
    }

    /// Whether any dropdown popover is open (apps close it on Esc via
    /// [`close_popups`](Self::close_popups)).
    #[must_use]
    pub fn any_popup_open(&self) -> bool {
        self.open_popup.is_some()
    }

    /// Close any open dropdown popover.
    pub fn close_popups(&mut self) {
        self.open_popup = None;
    }

    /// Drop transient pointer interaction (active widget, thumb drags) and
    /// close any open popover. Call on focus loss so a half-finished press
    /// cannot complete later and a dropdown does not linger open while the
    /// window is unfocused.
    pub fn cancel_interactions(&mut self) {
        self.active = None;
        self.thumb_drag = None;
        self.number_drag = None;
        self.splitter_drag = None;
        self.slider_drag = None;
        self.pointer_consumed = false;
        self.open_popup = None;
    }

    /// Drop keyboard focus from any line-edit (R-17/#25: closing a panel
    /// that hosts text fields must release focus, or app hotkeys sharing
    /// letters with typing — e.g. F for fullscreen — stay suppressed).
    pub fn clear_focus(&mut self) {
        self.focus = None;
    }

    /// Start a frame: widgets are drawn through the returned [`UiFrame`]
    /// into `list`'s screen channel (rects immediately, text via `text`'s
    /// queue). Call [`UiFrame::end`] when done, then `text.end_frame(..)`.
    /// A release and press in one frame with the button held count as
    /// release then press: the release ends any drag or held widget first.
    /// A frame with the button up and no release ends a scrollbar-thumb or
    /// numeric drag too (the release was missed), so a stale drag cannot
    /// keep the pointer. `input` is borrowed for the frame, so the app can
    /// clear and refill one `UiInput` every frame without allocating; a
    /// frame allocates nothing once its widgets' buffers have grown (D-144).
    pub fn begin<'a>(
        &'a mut self,
        text: &'a mut TextRenderer,
        list: &'a mut DrawList,
        input: &'a UiInput,
    ) -> UiFrame<'a> {
        // A non-finite or negative frame time would poison or reverse the
        // blink clock; such a frame leaves it where it was.
        if input.dt.is_finite() && input.dt > 0.0 {
            self.clock = (self.clock + input.dt) % CARET_BLINK;
        }
        // A release and press in one frame with the button held count as
        // release then press: the release ends any capture first, so the
        // press re-arms only what it hits.
        let release_then_press = input.mouse_pressed && input.mouse_released && input.mouse_down;
        if release_then_press {
            self.active = None;
            self.splitter_drag = None;
            self.slider_drag = None;
        }
        if release_then_press || !(input.mouse_down || input.mouse_released) {
            self.thumb_drag = None;
            self.number_drag = None;
            self.slider_drag = None;
        }
        self.pointer_consumed = self.splitter_drag.is_some() || self.slider_drag.is_some();
        self.keyboard_captured =
            self.focus.is_some() || self.open_popup.is_some() || self.modal_blocking;
        if input.keys.contains(&UiKey::Tab) {
            let candidates = || {
                self.focus_order.iter().filter(|target| {
                    if let Some(popup) = self.open_popup {
                        target.popup == Some(popup)
                    } else {
                        target.popup.is_none()
                            && (!self.modal_blocking || target.modal == self.modal_scope)
                    }
                })
            };
            let count = candidates().count();
            if count > 0 {
                let at = candidates().position(|target| Some(target.id) == self.focus);
                let next = match (at, input.shift) {
                    (Some(i), true) => (i + count - 1) % count,
                    (Some(i), false) => (i + 1) % count,
                    (None, true) => count - 1,
                    (None, false) => 0,
                };
                self.focus = candidates().nth(next).map(|target| target.id);
                self.keyboard_captured = true;
            }
        }
        let popup_dismissed = input.keys.contains(&UiKey::Escape) && self.open_popup.is_some();
        if popup_dismissed {
            self.focus = self.open_popup.take();
        }
        // A popover closed by Escape, `close_popups` or `cancel_interactions`
        // is not drawn this frame, so it no longer blocks.
        if self.open_popup.is_none() {
            self.popover_blocked = None;
        }
        let mut new_blocked = std::mem::take(&mut self.blocked_next);
        new_blocked.clear();
        let mut focus_order = std::mem::take(&mut self.focus_order_next);
        focus_order.clear();
        let mut scroll_scopes = std::mem::take(&mut self.scroll_scopes);
        scroll_scopes.clear();
        UiFrame {
            ui: self,
            text,
            list,
            input,
            z: 0.0,
            z_overlay: OVERLAY_Z,
            z_popover: POPOVER_Z,
            z_modal: MODAL_Z,
            overlay: false,
            clip: None,
            new_blocked,
            new_popover_blocked: None,
            new_modal: None,
            modal_scope: None,
            edit_clicked: false,
            focus_order,
            popup_scope: None,
            popup_dismissed,
            key_used: false,
            focus_requested: false,
            splitter_seen: false,
            slider_seen: false,
            popup_seen: false,
            scroll_scopes,
            wheel_consumed: false,
        }
    }
}

/// One frame's widget builder — all draws go to the screen channel with
/// increasing z within each band. Each cursor saturates before the next band;
/// equal-z draws retain their screen-list push order.
/// Panels, dropdown popovers and modals draw in successively higher z
/// bands and block the widgets underneath (see [`UiFrame::dropdown`] and
/// [`UiFrame::confirm_modal`]).
pub struct UiFrame<'a> {
    ui: &'a mut Ui,
    text: &'a mut TextRenderer,
    list: &'a mut DrawList,
    input: &'a UiInput,
    z: f32,
    /// Draw cursors for panels, popovers and modals, respectively.
    z_overlay: f32,
    z_popover: f32,
    z_modal: f32,
    /// Currently emitting overlay content (bypasses panel blockers only).
    overlay: bool,
    /// Current clip rect applied to widget draws + hit tests.
    clip: Option<Rect>,
    /// Overlay rects drawn this frame → `Ui::blocked` next frame.
    new_blocked: Vec<Rect>,
    /// The open popover's visible rect → `Ui::popover_blocked` next frame.
    new_popover_blocked: Option<(u64, Rect)>,
    /// A modal was drawn this frame → `Ui::modal_blocking` next frame.
    new_modal: Option<u64>,
    modal_scope: Option<u64>,
    /// A line-edit consumed this frame's press (suppresses unfocus).
    edit_clicked: bool,
    focus_order: Vec<FocusTarget>,
    popup_scope: Option<u64>,
    popup_dismissed: bool,
    key_used: bool,
    focus_requested: bool,
    splitter_seen: bool,
    slider_seen: bool,
    /// The open popup's dropdown was submitted this frame.
    popup_seen: bool,
    /// Open scroll areas, innermost last.
    scroll_scopes: Vec<layout::ScrollScope>,
    /// A scroll area took this frame's wheel.
    wheel_consumed: bool,
}

impl UiFrame<'_> {
    fn next_z(&mut self) -> f32 {
        let (z, cap) = if self.modal_scope.is_some() {
            (&mut self.z_modal, MAX_UI_Z)
        } else if self.popup_scope.is_some() {
            (&mut self.z_popover, MODAL_Z - 1.0)
        } else if self.overlay {
            (&mut self.z_overlay, POPOVER_Z - 1.0)
        } else {
            (&mut self.z, OVERLAY_Z - 1.0)
        };
        *z = (*z + 1.0).min(cap);
        *z
    }

    /// Pointer blockers follow ownership: panel content bypasses panel
    /// regions, while only the open modal/popover's contents bypass its gate.
    /// A modal's contents take the pointer only once it was shown last
    /// frame, so the press that opens it cannot also resolve it. While a
    /// splitter, scrollbar thumb, numeric scrub or slider owns the pointer,
    /// nothing else hovers or takes a press.
    fn hit(&self, rect: &Rect) -> bool {
        let p = self.input.mouse_pos;
        self.ui.splitter_drag.is_none()
            && self.ui.thumb_drag.is_none()
            && self.ui.number_drag.is_none()
            && self.ui.slider_drag.is_none()
            && contains(rect, p)
            && self.clip.is_none_or(|c| contains(&c, p))
            && if self.modal_scope.is_some() {
                self.modal_scope == self.ui.modal_scope
            } else {
                !self.ui.modal_blocking
            }
            && self.ui.popover_blocked.is_none_or(|(owner, blocked)| {
                !contains(&blocked, p) || self.popup_scope == Some(owner)
            })
            && (self.overlay || !self.ui.blocked.iter().any(|r| contains(r, p)))
    }

    /// Whether the mouse hovers `rect` (same gating as widget interaction —
    /// custom widget compositions use this for hover states).
    #[must_use]
    pub fn hovered(&self, rect: &Rect) -> bool {
        self.hit(rect)
    }

    /// The frame's pointer position (logical pixels) — custom widget
    /// compositions (tooltips, hover accents).
    #[must_use]
    pub fn mouse_pos(&self) -> Vec2 {
        self.input.mouse_pos
    }

    /// Single-line size of `text` at `px` through the frame's font (layout
    /// helpers: wrapping, right-alignment of composed rows).
    #[must_use]
    pub fn measure_text(&self, text: &str, px: f32) -> Vec2 {
        self.text.measure(text, px)
    }

    /// The clip rect currently applied to widget draws and hit tests
    /// (`None` = unclipped), so a widget that clips its own text can narrow
    /// it further and restore it afterwards instead of discarding an
    /// enclosing scroll area's clip.
    #[must_use]
    pub fn clip(&self) -> Option<Rect> {
        self.clip
    }

    /// Set the clip rect applied to subsequent widget draws and hit tests
    /// (`None` = unclipped). Scroll areas manage this automatically.
    pub fn set_clip(&mut self, clip: Option<Rect>) {
        self.clip = clip;
        self.text.set_clip(clip);
    }

    /// `rect` narrowed to the current clip; a zero rect, which clips
    /// everything, when they do not overlap.
    fn clip_within(&self, rect: Rect) -> Rect {
        self.clip.map_or(rect, |clip| {
            clip.intersection(&rect)
                .unwrap_or(Rect::new(0.0, 0.0, 0.0, 0.0))
        })
    }

    /// A flat colored rectangle (the 1×1 white texture scaled). It samples
    /// no texture page, so it shares a draw call with the text and widgets
    /// around it.
    pub fn rect(&mut self, rect: Rect, color: [f32; 4]) {
        let z = self.next_z();
        let size = rect.size();
        self.list.push_screen(SpriteInstance {
            scale: size,
            color,
            z,
            clip: self.clip,
            ..SpriteInstance::new(self.ui.white, rect.min + size * 0.5)
        });
    }

    /// An anti-aliased rounded rectangle at this frame's z and clip: `fill`
    /// inside (alpha 0 = a ring), an inner border `border_width` px wide in
    /// `border_color` (0 = none), corners of `radius` px (clamped to a
    /// pill). For a rotated one, pass a [`Shape`] sprite to
    /// [`sprite`](Self::sprite).
    pub fn rounded_rect(
        &mut self,
        rect: Rect,
        radius: f32,
        fill: [f32; 4],
        border_width: f32,
        border_color: [f32; 4],
    ) {
        let z = self.next_z();
        let size = rect.size();
        self.list.push_screen(SpriteInstance {
            scale: size,
            color: fill,
            z,
            clip: self.clip,
            shape: Some(Shape {
                radius,
                border: border_width,
                border_color,
            }),
            ..SpriteInstance::new(self.ui.white, rect.min + size * 0.5)
        });
    }

    /// A flat panel in the current theme’s panel color.
    pub fn panel(&mut self, rect: Rect) {
        self.rect(rect, self.ui.theme.panel);
    }

    /// An arbitrary sprite in the UI (screen channel) at this frame's z —
    /// icons/previews layered over widgets (PR-9: the fire/water animated
    /// body previews inside the element toggle buttons). The instance's `z`
    /// is replaced by the frame's draw order; the frame's clip applies
    /// unless the instance carries its own.
    pub fn sprite(&mut self, instance: SpriteInstance) {
        let z = self.next_z();
        let clip = instance.clip.or(self.clip);
        self.list.push_screen(SpriteInstance {
            z,
            clip,
            ..instance
        });
    }

    /// A border ring of `width` px just outside `rect` (four opaque strips —
    /// widget bodies are translucent, so an underlay rect would tint them).
    pub fn border(&mut self, rect: Rect, width: f32, color: [f32; 4]) {
        let (w, size) = (width, rect.size());
        let full_w = size.x + 2.0 * w;
        // Top, bottom, left, right.
        self.rect(Rect::new(rect.min.x - w, rect.min.y - w, full_w, w), color);
        self.rect(Rect::new(rect.min.x - w, rect.max.y, full_w, w), color);
        self.rect(Rect::new(rect.min.x - w, rect.min.y, w, size.y), color);
        self.rect(Rect::new(rect.max.x, rect.min.y, w, size.y), color);
    }

    /// One line of text aligned inside `rect` (a Godot `Label`).
    pub fn label(&mut self, rect: Rect, text: &str, style: &TextStyle, h: HAlign, v: VAlign) {
        let z = self.next_z();
        self.text
            .draw_in_rect(text, rect, h, v, style, z, TextChannel::Screen);
    }

    /// Finish the frame: a release with the button up clears the pressed
    /// widget (a release and press in one frame with the button held count
    /// as release then press, so the press's widget stays armed); a press
    /// that no line-edit consumed drops focus (click-away unfocus); a dropdown not
    /// submitted this frame closes; this frame's overlay regions become next
    /// frame's input blockers.
    pub fn end(self) {
        self.text.set_clip(None);
        // A release with the button still down means a press followed it in
        // this frame (the only order consistent with `mouse_down`); that
        // press may have re-armed a widget, so keep it.
        let released = self.input.mouse_released && !self.input.mouse_down;
        if released || !self.splitter_seen {
            self.ui.splitter_drag = None;
        }
        if released || !self.slider_seen {
            self.ui.slider_drag = None;
        }
        if !self.popup_seen {
            self.ui.open_popup = None;
        }
        if released {
            self.ui.active = None;
            self.ui.thumb_drag = None;
            self.ui.number_drag = None;
        }
        if self.input.mouse_pressed && !self.edit_clicked {
            self.ui.focus = None;
        }
        if self.ui.focus.is_none() && self.input.keys.contains(&UiKey::Tab) {
            let target = if self.input.shift {
                self.focus_order.last()
            } else {
                self.focus_order.first()
            };
            if let Some(target) = target {
                self.ui.focus = Some(target.id);
                self.ui.keyboard_captured = true;
            }
        }
        if !self.focus_requested
            && self
                .ui
                .focus
                .is_some_and(|id| !self.focus_order.iter().any(|target| target.id == id))
        {
            self.ui.focus = None;
        }
        if self.ui.edit.id != self.ui.focus {
            self.ui.edit = EditState::default();
        }
        // This frame's lists become the next frame's view of the last one;
        // the last frame's become the next frame's to fill.
        self.ui.focus_order_next = std::mem::replace(&mut self.ui.focus_order, self.focus_order);
        self.ui.blocked_next = std::mem::replace(&mut self.ui.blocked, self.new_blocked);
        self.ui.scroll_scopes = self.scroll_scopes;
        self.ui.popover_blocked = self.new_popover_blocked;
        self.ui.modal_blocking = self.new_modal.is_some();
        self.ui.modal_scope = self.new_modal;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::test_ui::{BTN, ROW, fixture, hover_at, press_at, release_at};
    use wasm_bindgen_test::wasm_bindgen_test;

    /// #1016: a part's identity hashed from its parent's name and suffix is
    /// the identity of the joined name, which games may still pass to
    /// `focus` or `is_focused` (`"volume.inc"`, `"mode.opt12"`), for empty,
    /// ASCII and multi-byte names and indices of every digit count.
    #[wasm_bindgen_test(unsupported = test)]
    fn part_identities_hash_the_joined_name() {
        for name in ["", "volume", "名前.field"] {
            for suffix in [".dec", ".inc", ".confirm", ".cancel", ""] {
                assert_eq!(
                    widget_id_suffix(name, suffix),
                    widget_id(&format!("{name}{suffix}")),
                    "{name:?} {suffix:?}"
                );
            }
            for index in [0, 7, 10, 99, 100, 12_345, usize::MAX] {
                assert_eq!(
                    widget_id_indexed(name, ".opt", index),
                    widget_id(&format!("{name}.opt{index}")),
                    "{name:?} {index}"
                );
            }
        }
    }

    /// #996: while a scrollbar thumb or a numeric scrub holds the pointer,
    /// through its release frame, a widget the pointer crosses neither
    /// hovers nor fires. A frame with the button up ends the drag even when
    /// its release was missed. The button is submitted before the dragged
    /// widgets, so only the drag state carried into the frame gates it.
    #[wasm_bindgen_test(unsupported = test)]
    fn pointer_drags_suppress_hover_on_other_widgets() {
        let area = Rect::new(200.0, 100.0, 200.0, 100.0);
        // Thumb of 400 px content in a 100 px view: x 392..400, y 100..125.
        for (drag, press) in [
            ("thumb", Vec2::new(396.0, 110.0)),
            ("number", Vec2::new(100.0, 116.0)),
        ] {
            for missed_release in [false, true] {
                let (mut ui, mut text, _assets) = fixture();
                let (mut offset, mut value) = (0.0, 5.0);
                let mut frame = |ui: &mut Ui, input: UiInput| {
                    let mut list = DrawList::new();
                    let mut f = ui.begin(&mut text, &mut list, &input);
                    let hovered = f.hovered(&BTN);
                    let fired = f.button("other", BTN, "Other", 16.0);
                    f.scroll_area_begin("scroll", area, 400.0, &mut offset);
                    f.scroll_area_end(&mut offset);
                    f.number_field("number", ROW, &mut value, NumberField::default(), 16.0);
                    f.end();
                    (hovered, fired)
                };
                frame(&mut ui, press_at(press.x, press.y));
                assert!(
                    ui.thumb_drag.is_some() || ui.number_drag.is_some(),
                    "{drag}: the press started a drag"
                );
                let held = frame(&mut ui, hover_at(50.0, 30.0, true));
                assert_eq!(held, (false, false), "{drag}: held");
                if !missed_release {
                    let released = frame(&mut ui, release_at(50.0, 30.0));
                    assert_eq!(released, (false, false), "{drag}: release");
                }
                let after = frame(&mut ui, hover_at(50.0, 30.0, false));
                assert_eq!(
                    after,
                    (true, false),
                    "{drag}: after, missed {missed_release}"
                );
            }
        }
    }

    /// #996: a non-finite or negative frame time leaves the caret blink
    /// clock where it was: the caret (on for the first half of each
    /// `CARET_BLINK` second) keeps blinking with later finite frames.
    #[wasm_bindgen_test(unsupported = test)]
    fn invalid_frame_time_keeps_the_caret_blinking() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.25] {
            let (mut ui, mut text, _assets) = fixture();
            let caret = ui.theme().caret;
            let mut draft = String::from("abc");
            let mut caret_shown = |ui: &mut Ui, dt: f32| {
                let mut list = DrawList::new();
                let input = UiInput {
                    dt,
                    ..UiInput::default()
                };
                let mut f = ui.begin(&mut text, &mut list, &input);
                f.focus("edit");
                f.line_edit("edit", ROW, &mut draft, 32, 16.0);
                f.end();
                list.screen
                    .iter()
                    .any(|q| q.color == caret && q.scale.x == 2.0)
            };
            let shown: Vec<bool> = [0.0, bad, 0.1, 0.5, 0.5]
                .into_iter()
                .map(|dt| caret_shown(&mut ui, dt))
                .collect();
            // Clock: 0, unchanged, 0.1, 0.6 (off), 1.1 mod 1 = 0.1 (on).
            assert_eq!(shown, [true, true, true, false, true], "dt {bad}");
        }
    }

    /// #255: a press exactly on a rect's far edge misses; one pixel inside
    /// hits.
    #[wasm_bindgen_test(unsupported = test)]
    fn hit_testing_is_half_open() {
        let (mut ui, mut text, _assets) = fixture();
        let mut list = DrawList::new();
        let frame_input = press_at(110.0, 50.0);
        let mut f = ui.begin(&mut text, &mut list, &frame_input);
        assert!(!f.button("b", BTN, "B", 20.0), "max edge is outside");
        f.end();
        let frame_input = press_at(109.0, 49.0);
        let mut f = ui.begin(&mut text, &mut list, &frame_input);
        assert!(f.button("b", BTN, "B", 20.0));
        f.end();
    }

    /// The UI's white pixel is the shared one: a renderer-only consumer
    /// asking `assets` for it afterwards gets the very same handle, so the
    /// UI and an overlay batch against one atlas entry instead of two.
    #[wasm_bindgen_test(unsupported = test)]
    fn ui_shares_the_canonical_white_texture() {
        let mut assets: Assets<Texture> = Assets::new();
        let ui = Ui::new(&mut assets);
        assert_eq!(
            ui.white_texture(),
            crate::assets::white_texture(&mut assets)
        );
    }

    /// `cancel_interactions` (focus loss) drops the active widget, any
    /// thumb drag, and an open popover so a stale press cannot complete
    /// later and no dropdown lingers open while the window is unfocused.
    #[wasm_bindgen_test(unsupported = test)]
    fn cancel_interactions_clears_pointer_state() {
        let (mut ui, mut text, _assets) = fixture();
        let mut list = DrawList::new();

        let frame_input = press_at(50.0, 30.0);
        let mut f = ui.begin(&mut text, &mut list, &frame_input);
        f.button("b", BTN, "OK", 24.0);
        f.end();
        assert!(ui.active.is_some());
        ui.cancel_interactions();
        assert!(ui.active.is_none());
        assert!(ui.thumb_drag.is_none());

        // An open dropdown popover closes too (focus loss must not leave
        // a floating popover behind).
        let dd = Rect::new(10.0, 10.0, 160.0, 30.0);
        let mut selected = 0usize;
        let frame_input = press_at(50.0, 25.0);
        let mut f = ui.begin(&mut text, &mut list, &frame_input);
        f.dropdown("zoom", dd, &["a", "b"], &mut selected, 16.0);
        f.end();
        assert!(ui.any_popup_open());
        ui.cancel_interactions();
        assert!(!ui.any_popup_open(), "focus loss closes the popover");
    }

    /// Panels and buttons emit screen-channel quads with increasing z, so
    /// later widgets draw over earlier ones.
    #[wasm_bindgen_test(unsupported = test)]
    fn draws_go_to_screen_channel_with_increasing_z() {
        let (mut ui, mut text, mut assets) = fixture();
        let mut list = DrawList::new();

        let frame_input = UiInput::default();
        let mut f = ui.begin(&mut text, &mut list, &frame_input);
        f.panel(Rect::new(40.0, 340.0, 880.0, 160.0));
        f.button("start", Rect::new(81.0, 380.0, 300.0, 80.0), "START", 48.0);
        f.end();
        text.end_frame(&mut assets, &mut list);

        assert!(list.world.is_empty());
        assert!(list.screen.len() > 2, "panel + button + glyph quads");
        // Panel first, button body second, strictly increasing z.
        assert!(list.screen[0].z < list.screen[1].z);
        // Button text z is above the button body z.
        let body_z = list.screen[1].z;
        assert!(list.screen[2..].iter().all(|i| i.z > body_z));
    }
}
