//! Rumble through a controller's `GCDeviceHaptics` and Core Haptics, called
//! only by the main-thread `Backend`.
//!
//! `objc2-game-controller` binds `createEngineWithLocality:` and the Core
//! Haptics types for iOS only, though macOS 11 has both. The few Core Haptics
//! classes, selectors and constants used here are declared by hand from the
//! macOS SDK's `CoreHaptics` headers.
use std::time::Duration;

use block2::Block;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObject};
use objc2::{AllocAnyThread, extern_class, msg_send};
use objc2_foundation::{NSArray, NSError, NSString};
use objc2_game_controller::{
    GCController, GCDeviceHaptics, GCHapticsLocalityDefault, GCHapticsLocalityLeftHandle,
    GCHapticsLocalityRightHandle,
};

use crate::Drive;

#[link(name = "CoreHaptics", kind = "framework")]
unsafe extern "C" {
    static CHHapticEventTypeHapticContinuous: &'static NSString;
    static CHHapticEventParameterIDHapticIntensity: &'static NSString;
}

extern_class!(
    #[unsafe(super(NSObject))]
    struct CHHapticEngine;
);
extern_class!(
    #[unsafe(super(NSObject))]
    struct CHHapticPattern;
);
extern_class!(
    #[unsafe(super(NSObject))]
    struct CHHapticEvent;
);
extern_class!(
    #[unsafe(super(NSObject))]
    struct CHHapticEventParameter;
);

/// `CHHapticTimeImmediate`: as soon as possible.
const IMMEDIATE: f64 = 0.0;

/// One continuous haptic event of `intensity` (`0.0..=1.0`) lasting
/// `duration`, which the system ends by itself.
fn pattern(intensity: f32, duration: Duration) -> Option<Retained<CHHapticPattern>> {
    // SAFETY: The selectors and argument types are those of
    // `CHHapticEventParameter`, `CHHapticEvent` and `CHHapticPattern` in the
    // SDK headers: `float` value, `NSTimeInterval` (`double`) times, typed
    // arrays and an `NSError **`. The constants are immutable framework
    // strings.
    unsafe {
        let parameter: Option<Retained<CHHapticEventParameter>> = msg_send![
            CHHapticEventParameter::alloc(),
            initWithParameterID: CHHapticEventParameterIDHapticIntensity,
            value: intensity,
        ];
        let event: Option<Retained<CHHapticEvent>> = msg_send![
            CHHapticEvent::alloc(),
            initWithEventType: CHHapticEventTypeHapticContinuous,
            parameters: &*NSArray::from_retained_slice(&[parameter?]),
            relativeTime: 0.0_f64,
            duration: duration.as_secs_f64(),
        ];
        // No `CHHapticDynamicParameter`s.
        let dynamic = NSArray::<NSObject>::new();
        let pattern: Result<Retained<CHHapticPattern>, Retained<NSError>> = msg_send![
            CHHapticPattern::alloc(),
            initWithEvents: &*NSArray::from_retained_slice(&[event?]),
            parameters: &*dynamic,
            error: _,
        ];
        pattern.ok()
    }
}

/// One haptic engine of a controller and the player it last started.
pub(super) struct Motor {
    engine: Retained<CHHapticEngine>,
    /// An `id<CHHapticPatternPlayer>`.
    player: Option<Retained<AnyObject>>,
}
impl Motor {
    /// A started engine over `locality`, one of the controller's supported
    /// localities.
    fn new(haptics: &GCDeviceHaptics, locality: &NSString) -> Option<Self> {
        // SAFETY: `createEngineWithLocality:` takes a `GCHapticsLocality`
        // string and returns a nullable `CHHapticEngine` on macOS 11+.
        let engine: Option<Retained<CHHapticEngine>> =
            unsafe { msg_send![haptics, createEngineWithLocality: locality] };
        let motor = Self {
            engine: engine?,
            player: None,
        };
        motor.start_engine().then_some(motor)
    }

    fn start_engine(&self) -> bool {
        // SAFETY: `startAndReturnError:` returns `BOOL` with an `NSError **`.
        let started: Result<(), Retained<NSError>> =
            unsafe { msg_send![&self.engine, startAndReturnError: _] };
        started.is_ok()
    }

    /// Replace what is playing with `intensity` for `duration`. An intensity
    /// of `0.0` only stops.
    fn play(&mut self, intensity: f32, duration: Duration) -> bool {
        self.stop();
        if intensity == 0.0 {
            return true;
        }
        let Some(pattern) = pattern(intensity, duration) else {
            return false;
        };
        // An engine the system stopped or reset refuses players until it is
        // started again.
        self.player = self
            .start(&pattern)
            .or_else(|| self.start_engine().then(|| self.start(&pattern)).flatten());
        self.player.is_some()
    }

    fn start(&self, pattern: &CHHapticPattern) -> Option<Retained<AnyObject>> {
        // SAFETY: `createPlayerWithPattern:error:` returns a nullable
        // `id<CHHapticPatternPlayer>`, whose `startAtTime:error:` takes an
        // `NSTimeInterval` and returns `BOOL`.
        unsafe {
            let player: Result<Retained<AnyObject>, Retained<NSError>> =
                msg_send![&self.engine, createPlayerWithPattern: pattern, error: _];
            let player = player.ok()?;
            let started: Result<(), Retained<NSError>> =
                msg_send![&player, startAtTime: IMMEDIATE, error: _];
            started.ok().map(|()| player)
        }
    }

    fn stop(&mut self) {
        if let Some(player) = self.player.take() {
            // SAFETY: `stopAtTime:error:` mirrors `startAtTime:error:`. A
            // player that already finished reports an error, which is moot.
            let _: Result<(), Retained<NSError>> =
                unsafe { msg_send![&player, stopAtTime: IMMEDIATE, error: _] };
        }
    }
}
impl Drop for Motor {
    fn drop(&mut self) {
        self.stop();
        let no_handler: Option<&Block<dyn Fn(*mut NSError)>> = None;
        // SAFETY: `stopWithCompletionHandler:` takes a nullable
        // `void (^)(NSError *)`.
        let (): () = unsafe { msg_send![&self.engine, stopWithCompletionHandler: no_handler] };
    }
}

/// A controller's rumble motors. Dropping them stops the rumble.
pub(super) enum Motors {
    /// The low-frequency motor in the left handle and the high-frequency one
    /// in the right.
    Handles { strong: Motor, weak: Motor },
    /// A controller that does not offer its handles separately plays the
    /// greater of the two magnitudes over all of them.
    Whole(Motor),
}
impl Motors {
    /// The motors of a controller with haptics, or `None` when it has none
    /// or its engines will not start.
    pub(super) fn new(controller: &GCController) -> Option<Self> {
        // SAFETY: Main-thread reads of a retained controller's properties.
        let haptics = unsafe { controller.haptics() }?;
        // SAFETY: The localities are immutable framework strings.
        let (handles, [left, right, whole]) = unsafe {
            let supported = haptics.supportedLocalities();
            (
                supported.containsObject(GCHapticsLocalityLeftHandle)
                    && supported.containsObject(GCHapticsLocalityRightHandle),
                [
                    GCHapticsLocalityLeftHandle,
                    GCHapticsLocalityRightHandle,
                    GCHapticsLocalityDefault,
                ],
            )
        };
        handles
            .then(|| {
                Some(Self::Handles {
                    strong: Motor::new(&haptics, left)?,
                    weak: Motor::new(&haptics, right)?,
                })
            })
            .flatten()
            .or_else(|| Motor::new(&haptics, whole).map(Self::Whole))
    }

    /// Whether `controller` can rumble at all.
    pub(super) fn supported(controller: &GCController) -> bool {
        // SAFETY: Main-thread read of a retained controller's property.
        unsafe { controller.haptics() }.is_some()
    }

    /// Replace what is playing with `drive`, or stop.
    pub(super) fn set(&mut self, drive: Option<Drive>) -> bool {
        let (strong, weak, duration) = drive.map_or((0.0, 0.0, Duration::ZERO), |drive| {
            (drive.strong, drive.weak, drive.duration)
        });
        match self {
            Self::Handles {
                strong: low,
                weak: high,
            } => {
                let low = low.play(strong, duration);
                high.play(weak, duration) && low
            }
            Self::Whole(motor) => motor.play(strong.max(weak), duration),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2::runtime::Bool;
    use objc2::{ClassType, sel};
    use objc2_foundation::ns_string;

    /// #1070: this macOS has every engine selector rumble sends, with the
    /// argument and return types rumble sends them with, though
    /// `objc2-game-controller` offers `createEngineWithLocality:` on iOS
    /// only. No controller is needed: the Objective-C runtime holds the
    /// method signatures. A player is a private class behind a protocol, so
    /// its two selectors are not covered.
    #[test]
    fn macos_has_the_engine_selectors_rumble_sends() {
        type Error = *mut *mut NSError;
        let verified = [
            GCDeviceHaptics::class()
                .verify_sel::<(&NSString,), *mut CHHapticEngine>(sel!(createEngineWithLocality:)),
            CHHapticEngine::class().verify_sel::<(Error,), Bool>(sel!(startAndReturnError:)),
            CHHapticEngine::class().verify_sel::<(&CHHapticPattern, Error), *mut AnyObject>(sel!(
                createPlayerWithPattern:error:
            )),
            CHHapticEngine::class().verify_sel::<(Option<&Block<dyn Fn(*mut NSError)>>,), ()>(
                sel!(stopWithCompletionHandler:),
            ),
        ];
        for result in verified {
            result.expect("a selector of the macOS SDK headers");
        }
    }

    /// #1070: Core Haptics accepts the rumble pattern and reads it as one
    /// continuous haptic event of the requested intensity and length. The
    /// oracle is the framework's own export of the pattern in its documented
    /// AHAP dictionary form, read with key-value coding.
    #[test]
    fn core_haptics_reads_a_rumble_pattern_as_one_continuous_event() {
        let pattern = pattern(0.25, Duration::from_millis(1500)).expect("a valid pattern");
        // SAFETY: `duration` is an `NSTimeInterval` property,
        // `exportDictionaryAndReturnError:` returns a nullable dictionary
        // with an `NSError **`, and `valueForKeyPath:` over the exported
        // arrays yields arrays of the leaf values.
        unsafe {
            let length: f64 = msg_send![&pattern, duration];
            assert!((length - 1.5).abs() < 1e-9, "{length}");

            let exported: Result<Retained<AnyObject>, Retained<NSError>> =
                msg_send![&pattern, exportDictionaryAndReturnError: _];
            let exported = exported.expect("an exportable pattern");
            let leaf = |path: &NSString, depth: usize| {
                let mut value: Retained<AnyObject> = msg_send![&exported, valueForKeyPath: path];
                for _ in 0..depth {
                    let count: usize = msg_send![&value, count];
                    assert_eq!(count, 1, "{path}");
                    value = msg_send![&value, firstObject];
                }
                value
            };
            let same = |value: &AnyObject, expected: &NSString| -> bool {
                msg_send![value, isEqual: expected]
            };

            let events = leaf(ns_string!("Pattern.Event"), 0);
            let count: usize = msg_send![&events, count];
            assert_eq!(count, 1);
            assert!(same(
                &leaf(ns_string!("Pattern.Event.EventType"), 1),
                ns_string!("HapticContinuous")
            ));
            let time: f64 = msg_send![&leaf(ns_string!("Pattern.Event.Time"), 1), doubleValue];
            assert!(time.abs() < 1e-9, "{time}");
            let event_length: f64 = msg_send![
                &leaf(ns_string!("Pattern.Event.EventDuration"), 1),
                doubleValue
            ];
            assert!((event_length - 1.5).abs() < 1e-9, "{event_length}");
            assert!(same(
                &leaf(ns_string!("Pattern.Event.EventParameters.ParameterID"), 2),
                ns_string!("HapticIntensity")
            ));
            let intensity: f32 = msg_send![
                &leaf(
                    ns_string!("Pattern.Event.EventParameters.ParameterValue"),
                    2
                ),
                floatValue
            ];
            assert!((intensity - 0.25).abs() < 1e-6, "{intensity}");
        }
    }
}
