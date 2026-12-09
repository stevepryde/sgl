//! Horizontal slider control with pointer capture, step quantization, and
//! keyboard navigation.

use std::fmt::Write as _;

use super::{UiFrame, UiKey, widget_id};
use crate::canvas::draw::Rect;
use crate::canvas::text::{HAlign, TextStyle, VAlign};

/// Upper bound on displayed decimal places so formatting stays compact inside
/// [`UiScratch::text`](super::UiScratch) without growing unboundedly.
const MAX_SLIDER_DECIMALS: usize = 8;

/// Configuration for [`UiFrame::slider`].
///
/// Build one per frame with a stable `name` (focus and drag identity), screen
/// `rect`, and finite `[min, max]` range:
///
/// ```ignore
/// frame.slider(
///     Slider::new("opacity", rect, 0.0, 1.0)
///         .label("Opacity")
///         .step(0.05),
///     &mut opacity,
/// );
/// ```
///
/// When `max < min`, `max` wins (the slider pins to `max` without dividing by
/// zero, matching [`Splitter`](super::Splitter)). Non-finite bounds draw safely
/// and leave the caller's value unchanged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Slider<'a> {
    name: &'a str,
    rect: Rect,
    min: f32,
    max: f32,
    step: f32,
    decimals: usize,
    label: Option<&'a str>,
    px: f32,
    show_value: bool,
    disabled: bool,
}

impl<'a> Slider<'a> {
    /// Create a horizontal slider over `min..=max` inside `rect`.
    ///
    /// Defaults: continuous (`step = 0.0`), `decimals = 2`, no label,
    /// `px = 14.0`, `show_value = true`, `disabled = false`.
    #[must_use]
    pub fn new(name: &'a str, rect: Rect, min: f32, max: f32) -> Self {
        Self {
            name,
            rect,
            min,
            max,
            step: 0.0,
            decimals: 2,
            label: None,
            px: 14.0,
            show_value: true,
            disabled: false,
        }
    }

    /// Optional quantization and keyboard step. Values `<= 0.0` or non-finite
    /// give continuous dragging and a 1% keyboard step (`(max - min) * 0.01`).
    #[must_use]
    pub fn step(mut self, step: f32) -> Self {
        self.step = step;
        self
    }

    /// Decimal places shown for the value readout (default `2`, capped at `8`).
    #[must_use]
    pub fn decimals(mut self, decimals: usize) -> Self {
        self.decimals = decimals.min(MAX_SLIDER_DECIMALS);
        self
    }

    /// Optional leading label drawn inside the left side of the slider track.
    #[must_use]
    pub fn label(mut self, label: &'a str) -> Self {
        self.label = Some(label);
        self
    }

    /// Text size in logical points for the label and value readout (default `14.0`).
    #[must_use]
    pub fn px(mut self, px: f32) -> Self {
        self.px = px;
        self
    }

    /// Whether to draw the formatted numeric value (default `true`).
    #[must_use]
    pub fn show_value(mut self, show: bool) -> Self {
        self.show_value = show;
        self
    }

    /// Disable pointer and keyboard value changes while keeping focusability so
    /// [`UiFrame::tooltip_for`] can explain why the slider is unavailable.
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }
}

/// Quantize `raw` to `step` multiples anchored at `lo` when `step` is positive
/// and finite, then clamp into `lo..=hi`.
#[allow(clippy::cast_possible_truncation)]
fn snap_and_clamp(raw: f64, lo: f32, hi: f32, step: f32) -> f32 {
    let lo64 = f64::from(lo);
    let hi64 = f64::from(hi);
    let snapped = if step.is_finite() && step > 0.0 {
        let s = f64::from(step);
        let q = lo64 + ((raw - lo64) / s).round() * s;
        if q.is_finite() { q } else { raw }
    } else {
        raw
    };
    // `clamped` lies within finite `f32` bounds `lo..=hi`, so narrowing stays finite.
    snapped.clamp(lo64, hi64) as f32
}

/// Apply one keyboard step (`dir` is `-1.0` for Left, `+1.0` for Right).
fn step_value(current: f32, dir: f64, lo: f32, hi: f32, step: f32) -> f32 {
    let lo64 = f64::from(lo);
    let hi64 = f64::from(hi);
    let delta = if step.is_finite() && step > 0.0 {
        f64::from(step)
    } else {
        (hi64 - lo64) * 0.01
    };
    snap_and_clamp(f64::from(current) + dir * delta, lo, hi, step)
}

/// Map a logical pointer `x` coordinate onto `lo..=hi` across the usable thumb
/// travel of `rect`. Returns `None` when `x` is non-finite.
fn value_from_x(x: f32, rect: Rect, thumb_w: f32, lo: f32, hi: f32, step: f32) -> Option<f32> {
    if !x.is_finite() {
        return None;
    }
    let w = rect.size().x;
    let travel = (w - thumb_w).max(0.0);
    let t = if travel > 0.0 {
        f64::from((x - (rect.min.x + thumb_w * 0.5)) / travel).clamp(0.0, 1.0)
    } else if w > 0.0 {
        f64::from((x - rect.min.x) / w).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let raw = f64::from(lo) + t * (f64::from(hi) - f64::from(lo));
    Some(snap_and_clamp(raw, lo, hi, step))
}

/// Store `next` into `value` (normalizing `-0.0` to `0.0`) and report whether
/// the stored value changed. Replacing a non-finite value counts as a change.
fn assign_value(value: &mut f32, next: f32) -> bool {
    let next = if next == 0.0 { 0.0 } else { next };
    let changed = !value.is_finite() || *value != next;
    *value = next;
    changed
}

/// Normalized thumb position in `0.0..=1.0`, falling back to `0.0` for
/// non-finite values, non-finite bounds, or zero-span ranges.
#[allow(clippy::cast_possible_truncation)]
fn normalized_ratio(value: f32, lo: f32, hi: f32, finite_bounds: bool) -> f32 {
    if !finite_bounds || !value.is_finite() {
        return 0.0;
    }
    let span = f64::from(hi) - f64::from(lo);
    if span > 0.0 {
        ((f64::from(value) - f64::from(lo)) / span).clamp(0.0, 1.0) as f32
    } else {
        0.0
    }
}

impl UiFrame<'_> {
    /// A horizontal slider editing `value` inside `slider.rect`.
    ///
    /// Pressing inside the visible, unblocked rect jumps `*value` to the
    /// pointer position and captures the pointer across frames (even outside
    /// `rect`) until release, a missed-release frame with the button up,
    /// removal, disabling, or [`Ui::cancel_interactions`](super::Ui::cancel_interactions).
    /// While captured, [`Ui::pointer_captured`](super::Ui::pointer_captured)
    /// returns `true` and sibling widgets ignore hover and presses.
    ///
    /// Focused, enabled sliders respond to `Left`/`Right` (by `step` when
    /// positive, otherwise 1% of the range) and `Home`/`End` (`min`/`max`).
    /// Disabled sliders remain focusable for [`Self::tooltip_for`] explanation
    /// but ignore pointer and keyboard edits.
    ///
    /// When `max < min`, `max` wins (clamping to `max`). Non-finite bounds
    /// never mutate `*value`; a non-finite `*value` draws at `0.0` and resets
    /// into range when interacted with. Returns `true` iff `*value` changed
    /// this frame.
    #[allow(clippy::too_many_lines)]
    pub fn slider(&mut self, slider: Slider<'_>, value: &mut f32) -> bool {
        let id = widget_id(slider.name);
        let rect = slider.rect;
        let size = rect.size();
        if !rect.min.is_finite() || !rect.max.is_finite() || size.x <= 0.0 || size.y <= 0.0 {
            if self.ui.slider_drag == Some(id) {
                self.ui.slider_drag = None;
            }
            return false;
        }

        let finite_bounds = slider.min.is_finite() && slider.max.is_finite();
        // When `max < min`, `max` wins (`lo == hi == max`), matching `splitter`.
        let (lo, hi) = if finite_bounds {
            (slider.min.min(slider.max), slider.max)
        } else {
            (0.0, 0.0)
        };

        let thumb_w = (size.y * 0.4).clamp(6.0, 12.0).min(size.x);
        let eligible = self.register_focus(id, &rect);
        let hover = self.hit(&rect);
        let in_modal_scope = if self.modal_scope.is_some() {
            self.modal_scope == self.ui.modal_scope
        } else {
            !self.ui.modal_blocking
        };

        let mut changed = false;

        if hover && self.input.mouse_pressed {
            self.ui.focus = Some(id);
            self.edit_clicked = true;
            if !slider.disabled && finite_bounds {
                self.ui.active = Some(id);
                self.ui.slider_drag = Some(id);
                self.ui.pointer_consumed = true;
            }
        }

        if self.ui.slider_drag == Some(id) {
            if slider.disabled || !finite_bounds || !in_modal_scope {
                self.ui.slider_drag = None;
            } else {
                self.slider_seen = true;
                if (self.input.mouse_down || self.input.mouse_released)
                    && let Some(next) =
                        value_from_x(self.input.mouse_pos.x, rect, thumb_w, lo, hi, slider.step)
                {
                    changed |= assign_value(value, next);
                }
            }
        }

        let dragging = self.ui.slider_drag == Some(id) && self.input.mouse_down;
        let focused = eligible && self.ui.focus == Some(id);

        if focused
            && !slider.disabled
            && finite_bounds
            && !self.input.mouse_pressed
            && !self.key_used
            && self.ui.slider_drag.is_none()
        {
            let mut current = if value.is_finite() { *value } else { lo };
            let mut handled = false;
            for &key in &self.input.keys {
                match key {
                    UiKey::Left => {
                        current = step_value(current, -1.0, lo, hi, slider.step);
                        handled = true;
                    }
                    UiKey::Right => {
                        current = step_value(current, 1.0, lo, hi, slider.step);
                        handled = true;
                    }
                    UiKey::Home => {
                        current = lo;
                        handled = true;
                    }
                    UiKey::End => {
                        current = hi;
                        handled = true;
                    }
                    _ => {}
                }
            }
            if handled {
                self.key_used = true;
                self.ui.keyboard_captured = true;
                changed |= assign_value(value, current);
            }
        }

        // Focus outline sits outside `rect`, matching buttons and edits.
        if focused {
            self.border(rect, 1.0, self.ui.theme.accent);
        }

        // Track background.
        let track_color = if slider.disabled {
            self.ui.theme.disabled
        } else if dragging {
            self.ui.theme.pressed
        } else if hover {
            self.ui.theme.hovered
        } else {
            self.ui.theme.control
        };
        self.rect(rect, track_color);

        // Filled proportion bar + thumb handle.
        let t = normalized_ratio(*value, lo, hi, finite_bounds);
        let travel = (size.x - thumb_w).max(0.0);
        let fill_w = if t > 0.0 {
            (t * travel + thumb_w * 0.5).min(size.x)
        } else {
            0.0
        };
        if fill_w > 0.0 {
            let fill_color = if slider.disabled {
                self.ui.theme.scroll_track
            } else {
                self.ui.theme.selection
            };
            self.rect(
                Rect::new(rect.min.x, rect.min.y, fill_w, size.y),
                fill_color,
            );
        }

        let inset_y = (size.y * 0.1).min(2.0);
        let thumb_h = (size.y - 2.0 * inset_y).max(1.0).min(size.y);
        let thumb_y = rect.min.y + (size.y - thumb_h) * 0.5;
        let thumb_x = rect.min.x + t * travel;
        let thumb_color = if slider.disabled {
            self.ui.theme.disabled_text
        } else if dragging {
            self.ui.theme.accent
        } else if hover {
            self.ui.theme.scroll_thumb_hovered
        } else {
            self.ui.theme.scroll_thumb
        };
        self.rect(Rect::new(thumb_x, thumb_y, thumb_w, thumb_h), thumb_color);

        // Clipped label and/or formatted numeric readout (zero allocation).
        let label = slider.label.filter(|s| !s.is_empty());
        if label.is_some() || slider.show_value {
            let pad = 6.0;
            let inner = Rect::new(
                rect.min.x + pad,
                rect.min.y,
                (size.x - 2.0 * pad).max(0.0),
                size.y,
            );
            if inner.size().x > 0.0 {
                let outer_clip = self.clip;
                let inner_clip = self.clip_within(rect);
                self.set_clip(Some(inner_clip));

                let fg = if slider.disabled {
                    self.ui.theme.disabled_text
                } else if dragging {
                    self.ui.theme.text_pressed
                } else if hover {
                    self.ui.theme.text_hovered
                } else {
                    self.ui.theme.text
                };
                let style = TextStyle::new(slider.px, fg).with_outline(self.ui.theme.text_outline);

                let mut shown = std::mem::take(&mut self.ui.scratch.text);
                shown.clear();
                if slider.show_value {
                    let display = if *value == 0.0 { 0.0 } else { *value };
                    write!(shown, "{display:.*}", slider.decimals)
                        .expect("writing to a String cannot fail");
                }

                match (label, slider.show_value) {
                    (Some(lbl), true) => {
                        let gap = 6.0;
                        let val_w = self.text.measure(&shown, slider.px).x;
                        let label_w = (inner.size().x - val_w - gap).max(0.0);
                        if label_w > 0.0 {
                            let label_rect =
                                Rect::new(inner.min.x, inner.min.y, label_w, inner.size().y);
                            self.set_clip(Some(self.clip_within(label_rect)));
                            self.label(label_rect, lbl, &style, HAlign::Left, VAlign::Center);
                            self.set_clip(Some(inner_clip));
                        }
                        self.label(inner, &shown, &style, HAlign::Right, VAlign::Center);
                    }
                    (Some(lbl), false) => {
                        self.label(inner, lbl, &style, HAlign::Left, VAlign::Center);
                    }
                    (None, true) => {
                        self.label(inner, &shown, &style, HAlign::Center, VAlign::Center);
                    }
                    (None, false) => {}
                }

                self.ui.scratch.text = shown;
                self.set_clip(outer_clip);
            }
        }

        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canvas::draw::DrawList;
    use crate::ui::test_ui::{BTN, ROW, fixture, hover_at, press_at, release_at};
    use crate::ui::{Ui, UiInput};
    use sgl_core::math::Vec2;
    use wasm_bindgen_test::wasm_bindgen_test;

    /// Click jumps immediately to the pointer's value and holds pointer
    /// capture across frames even far outside the slider's rect, applying the
    /// release frame's position and releasing capture afterwards.
    #[wasm_bindgen_test(unsupported = test)]
    fn slider_click_jumps_and_captures_off_rect_drag() {
        let (mut ui, mut text, _assets) = fixture();
        let mut value = 0.0;
        // ROW is x=10..250 (mid x=130), y=100..132 (mid y=116).
        let mid_x = (ROW.min.x + ROW.max.x) * 0.5;
        let mid_y = (ROW.min.y + ROW.max.y) * 0.5;

        // Press at exact horizontal midpoint -> 50.0.
        let mut list = DrawList::new();
        let input = press_at(mid_x, mid_y);
        let mut f = ui.begin(&mut text, &mut list, &input);
        assert!(f.slider(Slider::new("vol", ROW, 0.0, 100.0), &mut value));
        f.end();
        assert!((value - 50.0).abs() < 1e-4, "expected 50.0, got {value}");
        assert!(ui.pointer_captured());

        // Drag far right and below the rect -> clamps to 100.0.
        let mut list = DrawList::new();
        let input = hover_at(1000.0, 500.0, true);
        let mut f = ui.begin(&mut text, &mut list, &input);
        assert!(f.slider(Slider::new("vol", ROW, 0.0, 100.0), &mut value));
        f.end();
        assert_eq!(value, 100.0);
        assert!(ui.pointer_captured());

        // Drag far left and above the rect -> clamps to 0.0.
        let mut list = DrawList::new();
        let input = hover_at(-200.0, -50.0, true);
        let mut f = ui.begin(&mut text, &mut list, &input);
        assert!(f.slider(Slider::new("vol", ROW, 0.0, 100.0), &mut value));
        f.end();
        assert_eq!(value, 0.0);
        assert!(ui.pointer_captured());

        // Release frame applies final position and keeps pointer_captured
        // through the release frame so world dispatch ignores the release.
        let mut list = DrawList::new();
        let input = release_at(mid_x, 400.0);
        let mut f = ui.begin(&mut text, &mut list, &input);
        assert!(f.slider(Slider::new("vol", ROW, 0.0, 100.0), &mut value));
        f.end();
        assert!(
            (value - 50.0).abs() < 1e-4,
            "release frame applied: {value}"
        );
        assert!(ui.pointer_captured(), "release frame stays captured");

        // Next frame without press: capture is gone and held movement does nothing.
        let mut list = DrawList::new();
        let input = hover_at(1000.0, mid_y, true);
        let mut f = ui.begin(&mut text, &mut list, &input);
        assert!(!f.slider(Slider::new("vol", ROW, 0.0, 100.0), &mut value));
        f.end();
        assert!((value - 50.0).abs() < 1e-4);
        assert!(!ui.pointer_captured());
    }

    /// While dragging, sibling widgets before and after the slider neither
    /// hover nor fire. Capture ends on release, missed release, removal,
    /// `cancel_interactions`, disabling mid-drag, or release-then-press away.
    #[wasm_bindgen_test(unsupported = test)]
    fn slider_drag_blocks_siblings_and_ends_cleanly() {
        let mid_x = (ROW.min.x + ROW.max.x) * 0.5;
        let mid_y = (ROW.min.y + ROW.max.y) * 0.5;
        let after_btn = Rect::new(10.0, 200.0, 100.0, 40.0);

        // Normal release and missed release both block siblings during drag
        // and restore sibling hover afterwards.
        for missed_release in [false, true] {
            let (mut ui, mut text, _assets) = fixture();
            let mut value = 0.0;
            let mut run = |ui: &mut Ui, input: UiInput| {
                let mut list = DrawList::new();
                let mut f = ui.begin(&mut text, &mut list, &input);
                let before_hover = f.hovered(&BTN);
                let before_fired = f.button("before", BTN, "Before", 14.0);
                f.slider(Slider::new("s", ROW, 0.0, 100.0), &mut value);
                let after_hover = f.hovered(&after_btn);
                let after_fired = f.button("after", after_btn, "After", 14.0);
                f.end();
                (before_hover, before_fired, after_hover, after_fired)
            };
            run(&mut ui, press_at(mid_x, mid_y));
            assert!(ui.pointer_captured());
            // Hovering over the before-button while held must be blocked.
            assert_eq!(
                run(&mut ui, hover_at(50.0, 30.0, true)),
                (false, false, false, false)
            );
            // Hovering over the after-button while held must be blocked.
            assert_eq!(
                run(&mut ui, hover_at(50.0, 220.0, true)),
                (false, false, false, false)
            );
            if !missed_release {
                assert_eq!(
                    run(&mut ui, release_at(50.0, 30.0)),
                    (false, false, false, false)
                );
            }
            // Button up: drag is over, sibling button hovers again.
            assert_eq!(
                run(&mut ui, hover_at(50.0, 30.0, false)),
                (true, false, false, false),
                "missed_release={missed_release}"
            );
            assert!(!ui.pointer_captured());
        }

        // Removal, cancel_interactions, and disabling mid-drag all end capture.
        for mode in ["remove", "cancel", "disable", "release_then_press_away"] {
            let (mut ui, mut text, _assets) = fixture();
            let mut value = 50.0;
            let mut list = DrawList::new();
            let input = press_at(mid_x, mid_y);
            let mut f = ui.begin(&mut text, &mut list, &input);
            f.slider(Slider::new("s", ROW, 0.0, 100.0), &mut value);
            f.end();
            assert!(ui.pointer_captured(), "{mode}");

            match mode {
                "remove" => {
                    let input = hover_at(240.0, mid_y, true);
                    ui.begin(&mut text, &mut list, &input).end();
                    assert!(
                        ui.pointer_captured(),
                        "removal frame stays consumed for world dispatch"
                    );
                }
                "cancel" => {
                    ui.cancel_interactions();
                    assert!(!ui.pointer_captured());
                }
                "disable" => {
                    let input = hover_at(240.0, mid_y, true);
                    let mut f = ui.begin(&mut text, &mut list, &input);
                    assert!(
                        !f.slider(Slider::new("s", ROW, 0.0, 100.0).disabled(true), &mut value)
                    );
                    f.end();
                }
                "release_then_press_away" => {
                    let input = UiInput {
                        mouse_pos: Vec2::new(500.0, 500.0),
                        mouse_pressed: true,
                        mouse_released: true,
                        mouse_down: true,
                        ..UiInput::default()
                    };
                    let mut f = ui.begin(&mut text, &mut list, &input);
                    assert!(!f.slider(Slider::new("s", ROW, 0.0, 100.0), &mut value));
                    f.end();
                }
                _ => unreachable!(),
            }

            let before = value;
            let input = hover_at(240.0, mid_y, true);
            let mut f = ui.begin(&mut text, &mut list, &input);
            assert!(
                !f.slider(Slider::new("s", ROW, 0.0, 100.0), &mut value),
                "{mode}: drag must stay ended"
            );
            f.end();
            assert_eq!(value, before, "{mode}");
            assert!(!ui.pointer_captured(), "{mode}");
        }
    }

    /// Keyboard Left/Right/Home/End work when focused, using 1% of range for
    /// continuous sliders or `step` when configured, with clean step snapping
    /// on pointer drags as well.
    #[wasm_bindgen_test(unsupported = test)]
    fn slider_keyboard_and_step_snapping() {
        let (mut ui, mut text, _assets) = fixture();
        let accent = ui.theme().accent;
        let mut value = 50.0;

        // Frame 1: submit slider to populate focus order; Frame 2: Tab focuses it.
        for keys in [vec![], vec![UiKey::Tab]] {
            let mut list = DrawList::new();
            let input = UiInput {
                keys,
                ..UiInput::default()
            };
            let mut f = ui.begin(&mut text, &mut list, &input);
            assert!(!f.slider(Slider::new("s", ROW, 0.0, 100.0), &mut value));
            f.end();
            if ui.is_focused_name("s") {
                let accent_quads = list.screen.iter().filter(|q| q.color == accent).count();
                assert_eq!(accent_quads, 4, "focused slider draws one 4-strip ring");
            }
        }
        assert!(ui.is_focused_name("s"));

        // Continuous: Right adds 1% (+1.0), Left subtracts 1% (-1.0), Home -> 0, End -> 100.
        for (key, expected_val, expected_changed) in [
            (UiKey::Right, 51.0, true),
            (UiKey::Left, 50.0, true),
            (UiKey::Home, 0.0, true),
            (UiKey::Left, 0.0, false),
            (UiKey::End, 100.0, true),
            (UiKey::Right, 100.0, false),
        ] {
            let mut list = DrawList::new();
            let input = UiInput {
                keys: vec![key],
                ..UiInput::default()
            };
            let mut f = ui.begin(&mut text, &mut list, &input);
            let changed = f.slider(Slider::new("s", ROW, 0.0, 100.0), &mut value);
            f.end();
            assert_eq!(changed, expected_changed, "key {key:?}");
            assert!((value - expected_val).abs() < 1e-4, "key {key:?}: {value}");
            assert!(ui.keyboard_captured(), "key {key:?} captured");
        }

        // Stepped mode: step = 2.5 over 0..=10.
        value = 0.0;
        for (key, expected) in [
            (UiKey::Right, 2.5),
            (UiKey::Right, 5.0),
            (UiKey::Left, 2.5),
            (UiKey::End, 10.0),
            (UiKey::Home, 0.0),
        ] {
            let mut list = DrawList::new();
            let input = UiInput {
                keys: vec![key],
                ..UiInput::default()
            };
            let mut f = ui.begin(&mut text, &mut list, &input);
            assert!(f.slider(Slider::new("s", ROW, 0.0, 10.0).step(2.5), &mut value));
            f.end();
            assert_eq!(value, expected, "stepped key {key:?}");
        }

        // Pointer drag with step snapping: ~30% of track snaps to 2.5, ~70% snaps to 7.5.
        let mut list = DrawList::new();
        let x30 = ROW.min.x + ROW.size().x * 0.30;
        let y = (ROW.min.y + ROW.max.y) * 0.5;
        let input = press_at(x30, y);
        let mut f = ui.begin(&mut text, &mut list, &input);
        assert!(f.slider(Slider::new("s", ROW, 0.0, 10.0).step(2.5), &mut value));
        f.end();
        assert_eq!(value, 2.5);

        let mut list = DrawList::new();
        let x70 = ROW.min.x + ROW.size().x * 0.70;
        let input = hover_at(x70, y, true);
        let mut f = ui.begin(&mut text, &mut list, &input);
        assert!(f.slider(Slider::new("s", ROW, 0.0, 10.0).step(2.5), &mut value));
        f.end();
        assert_eq!(value, 7.5);
    }

    /// Disabled sliders remain focusable for `tooltip_for` explanation but
    /// ignore pointer drags and keyboard value changes.
    #[wasm_bindgen_test(unsupported = test)]
    fn slider_disabled_focusable_with_tooltip_never_mutates() {
        let (mut ui, mut text, _assets) = fixture();
        let bounds = Rect::new(0.0, 0.0, 600.0, 400.0);
        let mut value = 42.0;
        let mid_x = (ROW.min.x + ROW.max.x) * 0.5;
        let mid_y = (ROW.min.y + ROW.max.y) * 0.5;

        for input in [
            UiInput::default(),
            UiInput {
                keys: vec![UiKey::Tab],
                ..UiInput::default()
            },
            UiInput {
                keys: vec![UiKey::Right, UiKey::End],
                ..UiInput::default()
            },
            press_at(mid_x, mid_y),
            hover_at(240.0, mid_y, true),
        ] {
            let mut list = DrawList::new();
            let mut f = ui.begin(&mut text, &mut list, &input);
            assert!(
                !f.slider(
                    Slider::new("locked", ROW, 0.0, 100.0)
                        .label("Opacity")
                        .disabled(true),
                    &mut value,
                )
            );
            let focused = f.is_focused("locked");
            let before_tip = f.list.screen.len();
            f.tooltip_for("locked", ROW, bounds, "Enable grid first", 14.0);
            if focused {
                assert!(
                    f.list.screen.len() > before_tip,
                    "focused disabled slider must reveal tooltip_for"
                );
            }
            f.end();
            assert!(!ui.pointer_captured());
        }
        assert!(ui.is_focused_name("locked"));
        assert_eq!(value, 42.0);
    }

    /// Modals, open dropdown popovers, and clip rects gate slider pointer and
    /// keyboard input.
    #[wasm_bindgen_test(unsupported = test)]
    fn slider_blocked_by_modal_popover_and_clip() {
        let mid_x = (ROW.min.x + ROW.max.x) * 0.5;
        let mid_y = (ROW.min.y + ROW.max.y) * 0.5;

        // Modal blocks pointer and keyboard on slider behind it.
        let (mut ui, mut text, _assets) = fixture();
        let screen = Rect::new(0.0, 0.0, 960.0, 540.0);
        let mut value = 25.0;
        for input in [
            UiInput::default(),
            press_at(mid_x, mid_y),
            UiInput {
                keys: vec![UiKey::Right, UiKey::End],
                ..UiInput::default()
            },
        ] {
            let mut list = DrawList::new();
            let mut f = ui.begin(&mut text, &mut list, &input);
            f.focus("s");
            assert!(!f.slider(Slider::new("s", ROW, 0.0, 100.0), &mut value));
            f.confirm_modal("m", screen, "Confirm", "Wait", "Yes", "No", 16.0);
            f.end();
        }
        assert_eq!(value, 25.0);
        assert!(!ui.pointer_captured());

        // Open dropdown popover covering ROW blocks pointer presses on ROW.
        let (mut ui, mut text, _assets) = fixture();
        let dd = Rect::new(10.0, 68.0, 200.0, 30.0); // popover covers y=100..160
        let mut selected = 0usize;
        let mut value = 25.0;
        for input in [press_at(50.0, 80.0), press_at(mid_x, mid_y)] {
            let mut list = DrawList::new();
            let mut f = ui.begin(&mut text, &mut list, &input);
            f.dropdown("menu", dd, &["A", "B"], &mut selected, 14.0);
            assert!(!f.slider(Slider::new("s", ROW, 0.0, 100.0), &mut value));
            f.end();
        }
        assert_eq!(value, 25.0);

        // Clip rect blocks presses outside the visible portion and hides fully
        // clipped sliders from Tab focus.
        let (mut ui, mut text, _assets) = fixture();
        let mut value = 25.0;
        let mut list = DrawList::new();
        let input = press_at(mid_x, mid_y);
        let mut f = ui.begin(&mut text, &mut list, &input);
        f.set_clip(Some(Rect::new(0.0, 0.0, 50.0, 50.0)));
        assert!(!f.slider(Slider::new("s", ROW, 0.0, 100.0), &mut value));
        f.set_clip(None);
        f.end();
        assert_eq!(value, 25.0);
        assert!(!ui.pointer_captured());
    }

    /// Non-finite bounds, crossed bounds (`max < min`), equal bounds,
    /// non-finite values, and non-finite pointer positions never panic or emit
    /// NaN quads.
    #[wasm_bindgen_test(unsupported = test)]
    fn slider_nan_and_crossed_bounds_safety() {
        let mid_x = (ROW.min.x + ROW.max.x) * 0.5;
        let mid_y = (ROW.min.y + ROW.max.y) * 0.5;
        let all_finite = |list: &DrawList| {
            list.screen.iter().all(|q| {
                q.pos.x.is_finite()
                    && q.pos.y.is_finite()
                    && q.scale.x.is_finite()
                    && q.scale.y.is_finite()
            })
        };

        // Non-finite bounds never mutate *value and return false.
        for (min, max) in [
            (f32::NAN, 10.0),
            (0.0, f32::NAN),
            (f32::NEG_INFINITY, 10.0),
            (0.0, f32::INFINITY),
        ] {
            let (mut ui, mut text, _assets) = fixture();
            let mut value = 3.0;
            for input in [
                press_at(mid_x, mid_y),
                UiInput {
                    keys: vec![UiKey::Right, UiKey::End],
                    ..UiInput::default()
                },
            ] {
                let mut list = DrawList::new();
                let mut f = ui.begin(&mut text, &mut list, &input);
                assert!(!f.slider(Slider::new("s", ROW, min, max), &mut value));
                f.end();
                assert!(all_finite(&list), "bounds ({min}, {max})");
                assert!(!ui.pointer_captured(), "bounds ({min}, {max})");
            }
            assert_eq!(value, 3.0);
        }

        // Crossed bounds (max < min) and equal bounds: max wins without division by zero.
        for (min, max, expected) in [(10.0, 5.0, 5.0), (5.0, 5.0, 5.0)] {
            let (mut ui, mut text, _assets) = fixture();
            let mut value = 8.0;
            let mut list = DrawList::new();
            let input = press_at(mid_x, mid_y);
            let mut f = ui.begin(&mut text, &mut list, &input);
            assert!(f.slider(Slider::new("s", ROW, min, max), &mut value));
            f.end();
            assert!(all_finite(&list));
            assert_eq!(value, expected);
        }

        // Non-finite value: idle frame emits finite quads and returns false;
        // interaction resets value into lo..=hi and returns true.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (mut ui, mut text, _assets) = fixture();
            let mut value = bad;
            let mut list = DrawList::new();
            let input = UiInput::default();
            let mut f = ui.begin(&mut text, &mut list, &input);
            assert!(
                !f.slider(Slider::new("s", ROW, 10.0, 20.0), &mut value),
                "idle non-finite value {bad} must not report changed"
            );
            f.end();
            assert!(all_finite(&list), "non-finite value {bad} quads");

            let mut list = DrawList::new();
            let input = press_at(ROW.min.x, mid_y);
            let mut f = ui.begin(&mut text, &mut list, &input);
            assert!(f.slider(Slider::new("s", ROW, 10.0, 20.0), &mut value));
            f.end();
            assert!(all_finite(&list));
            assert_eq!(value, 10.0);

            // Keyboard Left on non-finite value resets to lo cleanly.
            value = bad;
            let mut list = DrawList::new();
            let input = UiInput {
                keys: vec![UiKey::Left],
                ..UiInput::default()
            };
            let mut f = ui.begin(&mut text, &mut list, &input);
            f.focus("s");
            assert!(f.slider(Slider::new("s", ROW, 10.0, 20.0), &mut value));
            f.end();
            assert_eq!(value, 10.0);
        }

        // Non-finite pointer x during drag does not poison *value.
        let (mut ui, mut text, _assets) = fixture();
        let mut value = 5.0;
        let mut list = DrawList::new();
        let input = press_at(mid_x, mid_y);
        let mut f = ui.begin(&mut text, &mut list, &input);
        f.slider(Slider::new("s", ROW, 0.0, 10.0), &mut value);
        f.end();
        let after_press = value;
        let mut list = DrawList::new();
        let input = hover_at(f32::NAN, mid_y, true);
        let mut f = ui.begin(&mut text, &mut list, &input);
        assert!(!f.slider(Slider::new("s", ROW, 0.0, 10.0), &mut value));
        f.end();
        assert_eq!(value, after_press);
    }

    /// Warmed frames rendering and dragging a slider with label and changing
    /// formatted values reuse `UiScratch::text` without growing capacity.
    #[wasm_bindgen_test(unsupported = test)]
    fn slider_visuals_and_scratch_buffer_reuse() {
        let (mut ui, mut text, _assets) = fixture();
        let mut value = 25.0;
        let mid_y = (ROW.min.y + ROW.max.y) * 0.5;
        let mut list = DrawList::new();

        // Warm up press + alternating drags across full range.
        let press = press_at(ROW.min.x + 40.0, mid_y);
        let mut f = ui.begin(&mut text, &mut list, &press);
        f.slider(
            Slider::new("gain", ROW, 0.0, 100.0)
                .label("Gain")
                .decimals(3),
            &mut value,
        );
        f.end();

        for i in 0..8 {
            list.clear();
            let x = if i % 2 == 0 {
                ROW.min.x + 20.0
            } else {
                ROW.max.x - 20.0
            };
            let input = hover_at(x, mid_y, true);
            let mut f = ui.begin(&mut text, &mut list, &input);
            f.slider(
                Slider::new("gain", ROW, 0.0, 100.0)
                    .label("Gain")
                    .decimals(3),
                &mut value,
            );
            f.end();
        }
        let warm_cap = ui.scratch.text.capacity();
        let warm_ptr = ui.scratch.text.as_ptr();
        assert!(warm_cap > 0);

        for i in 0..8 {
            list.clear();
            let x = if i % 2 == 0 {
                ROW.min.x + 50.0
            } else {
                ROW.max.x - 50.0
            };
            let input = hover_at(x, mid_y, true);
            let mut f = ui.begin(&mut text, &mut list, &input);
            assert!(
                f.slider(
                    Slider::new("gain", ROW, 0.0, 100.0)
                        .label("Gain")
                        .decimals(3),
                    &mut value,
                )
            );
            f.end();
        }
        assert_eq!(ui.scratch.text.capacity(), warm_cap);
        assert_eq!(ui.scratch.text.as_ptr(), warm_ptr);
    }
}
