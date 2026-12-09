//! Run `cargo run -p sgl-input-examples --example controllers` and focus the window.
//! Press buttons / move sticks, disconnect and reconnect. Events are printed
//! without requiring a renderer, Steam, or game-specific mappings. With the
//! window focused, the South face button rumbles its controller briefly.
use sgl_input::{Button, EventType, GamepadId, Gamepads, Rumble};
use std::time::Duration;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

#[derive(Default)]
struct Demo {
    window: Option<Window>,
    input: Option<Gamepads>,
    focused: bool,
    /// Controllers to rumble once a poll's events are read; reused each frame.
    rumble: Vec<GamepadId>,
}
impl ApplicationHandler for Demo {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.window.is_none() {
            self.window = Some(
                events
                    .create_window(Window::default_attributes().with_title("SGL controller input"))
                    .unwrap(),
            );
            self.input = Some(Gamepads::new().expect("initialize controller input"));
        }
    }
    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Focused(focused) => self.focused = focused,
            _ => {}
        }
    }
    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        if let (Some(input), Some(window)) = (&mut self.input, &self.window) {
            for &event in input.poll() {
                println!("{event:?}");
                window.set_title(&format!("SGL controller input: {:?}", event.event));
                if self.focused && event.event == EventType::ButtonPressed(Button::South) {
                    self.rumble.push(event.id);
                }
            }
            // The events borrow the owner, so rumble follows the loop.
            for id in self.rumble.drain(..) {
                let rumble = Rumble::new(1.0, 0.5, Duration::from_millis(300));
                println!("rumble accepted: {}", input.set_rumble(id, rumble));
            }
        }
        events.set_control_flow(ControlFlow::wait_duration(Duration::from_millis(16)));
    }
}
fn main() {
    EventLoop::new()
        .unwrap()
        .run_app(&mut Demo::default())
        .unwrap();
}
