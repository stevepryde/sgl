# Developing 3D games with SGL

Use Rust/wgpu through `sgl-3d` for new 3D clients, native or in the browser
(WASM + WebGPU); both are first-class targets. The
[SGL3D contract](../specs/sgl3d.md) owns the requirements; its
[package README](../crates/sgl-3d/README.md) describes resource and frame use.
SGL3D is part of SGL, with the game owning composition. It needs no editor,
ECS, scene authoring application, or gameplay language.

## Composition

The game owns its executable, window or canvas and events, input, simulation
and networking clocks, camera behavior, UI, content, and save schema. It loads or builds CPU
assets and supplies the renderer with final presentation transforms, lighting,
environment maps, and settings. SGL3D retains GPU resources and encodes rendering
into the game's command encoder. It neither creates a window nor handles input;
use game-owned winit or another compatible window integration, or in the
browser a canvas surface on the page's WebGPU device, from an instance
`sgl_webgpu::instance` creates. Request the device with
`graphics_device::limits` and `graphics_device::features` on either; an
`sgl-2d` HUD shares that device
([UI and HUDs](../crates/sgl-2d/README.md#ui-and-huds)). A
native game that opts in to hardware ray tracing also requests
`graphics_device::ray_tracing_features` with wgpu's experimental token and
turns `Settings::hardware_ray_tracing` on, and `Settings::ray_traced_shadows`
for ray-traced shadows.
In the browser, fetch asset bytes and await
`asset::load_slice_in_browser(&bytes, options)`, which has the browser
decode the images off the page's thread, pass the measured frame time in
`FrameInput::frame_time_ms`, and await readbacks, which WebGPU cannot block
on: `Renderer::capture_specular_probe_async` captures a specular probe with
a `View`'s shadow maps, as
`capture_specular_probe` does natively.

Keep metres, +Y up, and a right-handed camera looking along local -Z. Adapt
source conventions once at the game boundary. Use `sgl_3d::glam` for renderer
matrices. The 2D and 3D crates share the workspace glam types; matching
vectors and matrices can cross the UI/3D boundary directly. Use the wgpu
dependency specified by the [workspace manifest](../Cargo.toml) when sharing
the game-owned device and queue. All dependency versions live in that manifest;
package manifests select features. Linear light values and HDR buffers must remain
linear until final presentation conversion. `View::new` writes float
composition textures in display-referred linear sRGB on either platform;
`View::new_surface` takes the actual surface configuration and capabilities for direct
window/canvas presentation. Configure an SDR surface in its non-sRGB 8-bit
format (`Bgra8Unorm` or `Rgba8Unorm`), natively as a browser canvas is, so
SGL3D writes the exact sRGB encoding and dither itself. Choose `Settings::tone_mapping` independently
of the quality preset: Khronos PBR Neutral is the default, with ACES Filmic
and AgX also available.

Load geometry and textures once per scene through `asset::load` or
`asset::load_slice`. Select named rigid parts with `LoadOptions::nodes`;
keep naming conventions in the game predicate. Skinned and morphed assets
bring their rig and clips as plain data (`Asset::rig`); the game samples and
blends them with `animation::Pose` at its own times and weights, and poses
each deforming instance every frame with `Scene::set_instance_deformation`.
Do not maintain a second glTF decoder for embedded models or portraits. Portraits can compose the same
imported assets with a `Scene`, a `Renderer` and a `View` under a game-owned studio camera.
Matching Blender images also requires matching lighting and color management.

Each rendered frame, follow [SGL3D's frame workflow](../crates/sgl-3d/docs/README.md#a-frame):
update retained instances, call `View::resize` per view, call `Renderer::render`
once with all `ViewFrame`s (primary view first), submit, and call
`Renderer::finish_frame`. Set `FrameInput::camera_cut` on cuts; never advance
simulation from the renderer. For gameplay queries (chase-camera ball `cast`,
sight-line `ray`, vehicle `ground_under`, or character `move_and_slide`), build
an `sgl-physics` `TriangleSet` from `CpuMesh` positions and indices or a
`HeightField` ([Physics](README.md#physics)).

Persist `settings::Settings` inside the game's own settings record. Keep an
explicit value separate from `Preset` and resolve it without rewriting the saved
choice. Switching presets or rendering on an adapter with fewer capabilities
must preserve explicit quality, reflection, and precision choices. Present the
effective capability honestly and leave the highest implemented fidelity
selectable. Check the package's current limits before promising platform or
asset support.

For rendering changes, follow the
[SGL3D rendering development rules and roadmap](../specs/sgl3d.md#rendering-development):
build foundations first, port proven permissively licensed code, delete what it
supersedes, and measure per-pass GPU time. Changes to SGL3D itself keep to the
[SGL3D architecture](../specs/sgl3d-architecture.md). Use captures from representative
scenes or the consuming game to iterate; the owner judges the look.
