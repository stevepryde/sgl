//! Browser rumble. gilrs-core's `wasm32` force feedback does nothing, so
//! rumble drives the Gamepad API's `vibrationActuator` here.
use std::collections::HashSet;

use js_sys::{Array, Function, Object, Promise, Reflect};
use wasm_bindgen::prelude::{Closure, JsCast, JsValue};

use crate::{Drive, GamepadId};

pub(crate) struct Rumble {
    /// The browser's gamepad index for each gilrs id, or `None` where it
    /// could not be told.
    indices: Vec<Option<u32>>,
    /// One past the highest gilrs id reported connected.
    seen: usize,
    /// Pads sent a rumble and not since stopped or disconnected.
    playing: HashSet<GamepadId>,
    /// Takes the rejection of a `playEffect` promise (a hidden page, a pad
    /// unplugged mid-effect) so it is not logged as unhandled.
    ignore: Closure<dyn FnMut(JsValue)>,
}
impl Rumble {
    pub(crate) fn new() -> Self {
        Self {
            indices: Vec::new(),
            seen: 0,
            playing: HashSet::new(),
            ignore: Closure::new(|_| {}),
        }
    }

    /// gilrs reported `id` connected.
    pub(crate) fn connected(&mut self, id: GamepadId) {
        self.seen = self.seen.max(id.0 + 1);
    }

    pub(crate) fn disconnected(&mut self, id: GamepadId) {
        self.playing.remove(&id);
    }

    /// At the end of a poll, find the browser indices of the pads gilrs first
    /// reported in it.
    pub(crate) fn learn(&mut self) {
        let new = self.seen.saturating_sub(self.indices.len());
        if new > 0 {
            let present = gamepads()
                .iter()
                .flat_map(Array::iter)
                .filter_map(|pad| index(&pad))
                .collect();
            let new = new_indices(&self.indices, present, new);
            self.indices.extend(new);
        }
    }

    /// Replace the rumble `id` is playing with `drive`, or stop it. `false`
    /// for a pad the browser does not show connected or that has no
    /// dual-rumble actuator.
    pub(crate) fn set(&mut self, id: GamepadId, drive: Option<Drive>) -> bool {
        let Some(actuator) = self.actuator(id) else {
            return false;
        };
        let Some(drive) = drive else {
            self.playing.remove(&id);
            return call(&actuator, "reset", &[]).is_some();
        };
        let played = play(&actuator, drive, &self.ignore);
        if played {
            self.playing.insert(id);
        }
        played
    }

    /// The dual-rumble actuator of the connected pad gilrs calls `id`.
    fn actuator(&self, id: GamepadId) -> Option<JsValue> {
        let at = (*self.indices.get(id.0)?)?;
        let pad = gamepads()?.get(at);
        if index(&pad) != Some(at) || !get(&pad, "connected")?.is_truthy() {
            return None;
        }
        let actuator = get(&pad, "vibrationActuator")?;
        // `effects` lists what an actuator plays; older browsers name their
        // one effect in `type`.
        let dual_rumble = get(&actuator, "effects")
            .and_then(|effects| effects.dyn_into::<Array>().ok())
            .is_some_and(|effects| effects.includes(&"dual-rumble".into(), 0))
            || get(&actuator, "type").is_some_and(|kind| kind == "dual-rumble");
        dual_rumble.then_some(actuator)
    }
}
impl Drop for Rumble {
    fn drop(&mut self) {
        for &id in &self.playing {
            if let Some(actuator) = self.actuator(id) {
                call(&actuator, "reset", &[]);
            }
        }
    }
}

/// The browser indices gilrs gives its next `new` ids, in id order, from the
/// indices of the gamepads `present` in `navigator.getGamepads()` order.
///
/// gilrs-core's `wasm32` backend matches a gamepad to an id it already gave
/// by browser index, for good, and has no accessor for that index. Each poll
/// it takes the present gamepads in order, `swap_remove`s those of its known
/// ids in id order, and gives what is left the next ids. This follows it. A
/// pad whose index is unknown, or a count that differs from gilrs's (the
/// browser's list changed between its read and this one), leaves the new pads
/// unknown, so they refuse rumble instead of shaking another pad.
fn new_indices(known: &[Option<u32>], mut present: Vec<u32>, new: usize) -> Vec<Option<u32>> {
    for index in known.iter().flatten() {
        if let Some(at) = present.iter().position(|other| other == index) {
            present.swap_remove(at);
        }
    }
    if present.len() == new {
        present.into_iter().map(Some).collect()
    } else {
        vec![None; new]
    }
}

/// `navigator.getGamepads()`, where the page has a Gamepad API.
fn gamepads() -> Option<Array> {
    let navigator = get(&js_sys::global(), "navigator")?;
    call(&navigator, "getGamepads", &[])?.dyn_into().ok()
}

/// A gamepad's `index`; `None` for the empty slots of the gamepad list.
fn index(pad: &JsValue) -> Option<u32> {
    let index = get(pad, "index")?.as_f64()?;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a gamepad index is a small non-negative integer"
    )]
    let index = index as u32;
    Some(index)
}

/// `actuator.playEffect("dual-rumble", …)`; whether the browser took the call.
fn play(actuator: &JsValue, drive: Drive, ignore: &Closure<dyn FnMut(JsValue)>) -> bool {
    let effect = Object::new();
    for (name, value) in [
        ("startDelay", 0.0),
        ("duration", drive.duration.as_secs_f64() * 1000.0),
        ("strongMagnitude", f64::from(drive.strong)),
        ("weakMagnitude", f64::from(drive.weak)),
    ] {
        if Reflect::set(&effect, &name.into(), &value.into()).is_err() {
            return false;
        }
    }
    let Some(result) = call(
        actuator,
        "playEffect",
        &["dual-rumble".into(), effect.into()],
    ) else {
        return false;
    };
    if let Ok(result) = result.dyn_into::<Promise>() {
        let _ = result.catch(ignore);
    }
    true
}

/// A property of a JS value that is neither `null` nor `undefined`.
fn get(target: &JsValue, name: &str) -> Option<JsValue> {
    Reflect::get(target, &name.into())
        .ok()
        .filter(|value| !value.is_null() && !value.is_undefined())
}

/// Call `target.name(...arguments)`; `None` when it is not a function or it
/// throws.
fn call(target: &JsValue, name: &str, arguments: &[JsValue]) -> Option<JsValue> {
    let function: Function = get(target, name)?.dyn_into().ok()?;
    function
        .apply(target, &arguments.iter().collect::<Array>())
        .ok()
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::time::Duration;

    use wasm_bindgen_test::wasm_bindgen_test;

    use super::*;

    /// #1070: gilrs ids follow the order pads were first seen, not the
    /// browser's indices. Expectations are worked by hand from gilrs-core
    /// 0.6.8's `wasm32` `next_event`.
    #[wasm_bindgen_test]
    fn new_pads_take_the_browser_indices_gilrs_gives_them() {
        let known = |known: &[u32]| known.iter().copied().map(Some).collect::<Vec<_>>();
        // Only the second of two pads is in use: gilrs id 0 is index 1.
        assert_eq!(new_indices(&[], vec![1], 1), known(&[1]));
        // Pads first seen together take ids in list order.
        assert_eq!(new_indices(&[], vec![0, 2], 2), known(&[0, 2]));
        // Removing known pad 0 swaps the last pad into its place.
        assert_eq!(new_indices(&known(&[0]), vec![0, 1, 2], 2), known(&[2, 1]));
        // A known pad that is unplugged claims nothing.
        assert_eq!(new_indices(&known(&[3]), vec![0], 1), known(&[0]));
        // The list changed since gilrs read it, or holds a pad whose index
        // is unknown: the new pads stay unknown.
        assert_eq!(new_indices(&known(&[0]), vec![0, 1, 2], 1), [None]);
        assert_eq!(new_indices(&[None], vec![0, 1], 1), [None]);
    }

    #[derive(Debug, PartialEq)]
    enum Call {
        /// `playEffect`'s effect type, then `startDelay`, `duration`,
        /// `strongMagnitude` and `weakMagnitude`.
        Play(u32, String, [f64; 4]),
        /// A rejection handler given to the promise `playEffect` returned.
        Caught(u32),
        Reset(u32),
    }
    type Calls = Rc<RefCell<Vec<Call>>>;

    fn set(target: &Object, name: &str, value: &JsValue) {
        Reflect::set(target, &name.into(), value).unwrap();
    }

    /// A gamepad as the Gamepad specification describes one, recording the
    /// calls its actuator receives and the rejection handler given to the
    /// promise `playEffect` returns.
    fn pad(index: u32, connected: bool, effects: Option<&[&str]>, calls: &Calls) -> JsValue {
        let pad = Object::new();
        set(&pad, "index", &index.into());
        set(&pad, "connected", &connected.into());
        let Some(effects) = effects else {
            set(&pad, "vibrationActuator", &JsValue::NULL);
            return pad.into();
        };
        let actuator = Object::new();
        let effects: Array = effects
            .iter()
            .map(|&effect| JsValue::from(effect))
            .collect();
        set(&actuator, "effects", &effects);
        let played = Rc::clone(calls);
        let play = Closure::<dyn FnMut(JsValue, JsValue) -> JsValue>::new(
            move |kind: JsValue, effect: JsValue| {
                let number = |name: &str| {
                    Reflect::get(&effect, &name.into())
                        .unwrap()
                        .as_f64()
                        .unwrap_or(f64::NAN)
                };
                played.borrow_mut().push(Call::Play(
                    index,
                    kind.as_string().unwrap_or_default(),
                    ["startDelay", "duration", "strongMagnitude", "weakMagnitude"].map(number),
                ));
                let promise = Promise::resolve(&JsValue::UNDEFINED);
                let caught = Rc::clone(&played);
                let catch = Closure::<dyn FnMut(JsValue)>::new(move |handler: JsValue| {
                    if handler.is_function() {
                        caught.borrow_mut().push(Call::Caught(index));
                    }
                });
                Reflect::set(&promise, &"catch".into(), &catch.into_js_value()).unwrap();
                promise.into()
            },
        );
        set(&actuator, "playEffect", &play.into_js_value());
        let reset = Rc::clone(calls);
        let reset =
            Closure::<dyn FnMut()>::new(move || reset.borrow_mut().push(Call::Reset(index)));
        set(&actuator, "reset", &reset.into_js_value());
        set(&pad, "vibrationActuator", &actuator);
        pad.into()
    }

    /// Make `navigator.getGamepads()` return `pads`.
    fn show(pads: &[JsValue]) {
        let global = js_sys::global();
        let navigator = get(&global, "navigator").unwrap_or_else(|| {
            let navigator = Object::new();
            set(&global, "navigator", &navigator);
            navigator.into()
        });
        let pads: Array = pads.iter().collect();
        let list = Closure::<dyn FnMut() -> JsValue>::new(move || pads.clone().into());
        Reflect::set(&navigator, &"getGamepads".into(), &list.into_js_value()).unwrap();
    }

    /// A poll in which gilrs first reports ids `0..pads` connected.
    fn connect(rumble: &mut Rumble, pads: usize) {
        for id in 0..pads {
            rumble.connected(GamepadId(id));
        }
        rumble.learn();
    }

    const DRIVE: Drive = Drive {
        strong: 0.75,
        weak: 0.25,
        duration: Duration::from_millis(250),
    };

    /// #1070: a rumble reaches the actuator of the pad at its browser index
    /// (gilrs id 0 at index 1 here) as a `dual-rumble` effect with the
    /// specification's parameter names and milliseconds, with a handler for
    /// the returned promise's rejection (a browser rejects it on a hidden
    /// page, and logs a rejection nothing handles), and a stop resets it.
    #[wasm_bindgen_test]
    fn a_rumble_plays_on_its_pads_actuator_and_a_stop_resets_it() {
        let calls = Calls::default();
        show(&[JsValue::NULL, pad(1, true, Some(&["dual-rumble"]), &calls)]);
        let mut rumble = Rumble::new();
        connect(&mut rumble, 1);

        assert!(rumble.set(GamepadId(0), Some(DRIVE)));
        assert!(rumble.set(GamepadId(0), None));
        assert_eq!(
            *calls.borrow(),
            [
                Call::Play(1, "dual-rumble".into(), [0.0, 250.0, 0.75, 0.25]),
                Call::Caught(1),
                Call::Reset(1),
            ]
        );
    }

    /// #1070: a pad with no actuator, an actuator without `dual-rumble`, a
    /// pad the browser shows disconnected and an id gilrs never reported all
    /// refuse a rumble and a stop, and nothing is called.
    #[wasm_bindgen_test]
    fn pads_that_cannot_rumble_refuse() {
        let calls = Calls::default();
        show(&[
            pad(0, true, None, &calls),
            pad(1, true, Some(&["trigger-rumble"]), &calls),
            pad(2, false, Some(&["dual-rumble"]), &calls),
        ]);
        let mut rumble = Rumble::new();
        connect(&mut rumble, 3);

        for id in 0..4 {
            assert!(!rumble.set(GamepadId(id), Some(DRIVE)), "pad {id}");
            assert!(!rumble.set(GamepadId(id), None), "pad {id}");
        }
        assert_eq!(*calls.borrow(), []);
    }

    /// #1070: dropping the owner resets the pads still rumbling, and not one
    /// already stopped or disconnected.
    #[wasm_bindgen_test]
    fn dropping_the_owner_resets_the_pads_still_rumbling() {
        let calls = Calls::default();
        let dual = |index| pad(index, true, Some(&["dual-rumble"]), &calls);
        show(&[dual(0), dual(1), dual(2)]);
        let mut rumble = Rumble::new();
        connect(&mut rumble, 3);
        for id in 0..3 {
            assert!(rumble.set(GamepadId(id), Some(DRIVE)));
        }
        assert!(rumble.set(GamepadId(0), None));
        rumble.disconnected(GamepadId(2));
        calls.borrow_mut().clear();

        drop(rumble);
        assert_eq!(*calls.borrow(), [Call::Reset(1)]);
    }
}
