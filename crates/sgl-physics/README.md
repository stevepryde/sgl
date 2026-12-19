# sgl-physics

Deterministic kinematic physics for 2D and 3D games. Bodies move because the game tells them to; SGL resolves contacts, slides, ledges, triggers, and spatial queries. No rigid bodies, forces, joints, solver, or hidden state—call directly inside your fixed step. Depends only on `sgl-core` (runs on headless servers and `wasm32`).

All core APIs are generic over `Vector` (`sgl_core::math::Vec2` and `Vec3`).

## Function router

| Task | API |
| --- | --- |
| Character movement (slide, floor, step-up, ledge guard, drop-through, push-out) | [`move_and_slide`](src/mover.rs) |
| Move until first contact (projectiles, custom bounces) | [`move_and_collide`](src/query.rs) |
| Low-level slide / keep grounded across seams & steps | [`slide`](src/slide.rs), [`snap_to_ground`](src/slide.rs) |
| Find climbable ledge hang/stand positions | [`find_ledge`](src/ledge.rs) |
| Overlap & trigger enter/exit tracking | [`overlaps`](src/query.rs), [`sensors_at`, `sensor_events`](src/sensor.rs) |
| Swept shape cast, ray hit, distance | [`cast`](src/query.rs), [`ray`](src/query.rs), [`distance`](src/query.rs) |
| Cursor/crosshair picking (surface touches & inside starts) | [`ray_spans`](src/span.rs) |
| Spatial-hashed dynamic collider set (by game `u64` id) | [`ColliderSet`](src/collider_set.rs) |
| On-demand tile map / voxel grid world | [`CellWorld`](src/cell_world.rs) |
| Ad-hoc slice or combined worlds `(A, B)` | [`World`](src/world.rs) |
| 2D planar vehicle/prop bumps with spin & impulses | [`planar::advance`](src/planar/advance.rs), [`time_of_impact`](src/planar/toi.rs), [`manifold`](src/planar/manifold.rs), [`bump`](src/planar/bump.rs) |
| 3D static mesh triangles, height fields & wheel ground probe | [`TriangleSet`](src/triangle_set.rs), [`HeightField`](src/height_field.rs), [`ground_under`](src/ground.rs) |

## Shapes, colliders & worlds

- **Shapes (`Shape`):** `Box { half }`, `Ball { radius }`, `Capsule { half_axis, radius }` (segment `±half_axis` inflated by `radius`), and `Convex` (`Convex::polygon` up to 8 2D verts, `Convex::hull` up to 16 3D points, rotated by caller). Every shape works as both body and collider.
- **Colliders (`Collider`):** wrap a shape with game-owned `id: u64`, `ColliderKind::{Solid, OneWay, Sensor}`, layer bitmask (queries filter by `mask`, or `ALL_LAYERS`), optional `velocity`, and optional `Push::Soft(limit)`. Boxes support a single plane cut (`with_cut(Cut::new(normal, offset))` keeping `normal · (p - centre) <= offset`; 3D cut normal must have one zero component; `OneWay` must be an uncut box).
- **Worlds:**
  - `ColliderSet::new(cell_size)` — spatial hash (`insert` replaces same `id`, `set_position`/`set_velocity`/`remove`). Moving queries traverse only cells along the motion.
  - `CellWorld` — callback-driven grid in `[0, 1]` cell-local units; colliders stay inside their cell; capped at `MAX_QUERY_CELLS` (4096) per query (returns `Unanswered` if exceeded).
  - `TriangleSet::new(positions, indices, ids)` — 3D static BVH (max `MAX_TRIANGLES` = `2^20`, depth `MAX_TREE_DEPTH` = 64, query cap `MAX_QUERY_TRIANGLES` = 4096; degenerate triangles dropped and counted). Knows triangle neighbors so `move_and_slide` crosses floor seams smoothly. Build from `sgl_3d::CpuMesh` data in world coordinates.
  - `HeightField::new(heights, cols, rows, cell, origin, ids)` — 3D XZ grid (max `MAX_HEIGHT_SAMPLES` = `2^22`, query cap `MAX_QUERY_CELLS`). Use `ground_under(point, max_height, depth, &world, mask)` for wheels/hoverers/placement.
  - Pair any two `World`s as `(static_world, dynamic_set)`.

## Character mover (`move_and_slide`)

```rust
use sgl_core::math::Vec2;
use sgl_physics::{Collider, ColliderSet, MoverConfig, MoverOptions, MoverSettings, MoverState, Shape, move_and_slide};

let mut level = ColliderSet::new(2.0);
level.insert(Collider::new(1, Shape::Box { half: Vec2::new(8.0, 0.5) }, Vec2::new(0.0, -0.5)));
let config = MoverConfig::new(MoverSettings { up: Vec2::Y, skin: 0.01, snap_distance: 0.1, normal_threshold: 0.7, block_epsilon: 1e-4 });
let body = Shape::Box { half: Vec2::new(0.4, 0.5) };
let mut state = MoverState { position: Vec2::new(0.0, 0.55), velocity: Vec2::new(3.0, -9.8), floor: None };

let contacts = move_and_slide(&mut state, &body, 1.0 / 60.0, &level, &config, &MoverOptions::default()).unwrap();
assert!(contacts.floor && contacts.last_floor_id == Some(1));
```

- **`MoverConfig` (no defaults):** `up` (e.g., `Vec2::Y`, `Vec2::NEG_Y`, `Vec3::Y`), `skin` (contact gap, must exceed local `f32` ulp spacing), `snap_distance`, `normal_threshold` (`normal · up` floor cutoff in `(0, 1)`), `block_epsilon`. Slides up to `MAX_SLIDES_2D` (3) / `MAX_SLIDES_3D` (4) times.
- **`MoverOptions` (per call):** `step_height` (max auto-climb; sets `Contacts::stepped`), `ledge_drop: Option<f32>` (crouch ledge guard), `drop_through: bool` (pass `OneWay`), `mask`.
- **Moving colliders & crowds:** update moving colliders' `position` and `velocity` (`delta / dt`) in `ColliderSet` before stepping bodies in ascending `id` order. `move_and_slide` carries floor riders (`carried_by`, preserving platform velocity on leave), pushes trapped bodies (`pushed_out`, `pushed_by`) or reports `crushed` if pinned, and applies `Push::Soft(limit)` nudges for crowds. Track trigger enter/exit by diffing `sensors_at` lists with `sensor_events(&before, &after)`.
- **Push-out & safety:** bodies starting overlapping a solid push out up to their own extent or report `stuck`; non-finite inputs or out-of-`f32`-range moves leave `state` unchanged.

## Picking, convex kernel & planar vehicle bumps

- **Picking (`ray_spans`):** returns all touched colliders (including sensors, tangent hits, shared faces in id order, and inside starts with `enter == 0.0, enter_normal: None`) nearest-first as `RaySpan`. Supports boxes, ramps, balls, capsules, and 2D polygons (use `ray` for 3D hulls/triangles).
- **Precision & slop:** box-box and rays vs balls/capsules/2D polygons/3D triangles are exact closed-form. Other convex pairs use a Box2D/Box3D-derived kernel ([PROVENANCE.md](PROVENANCE.md)) stopping `1..1.25×` slop before contact (query slop = `1%` smaller extent, capped at `25%` smaller radius; mover slop = `skin / 16`), scale-invariant across sizes.
- **Planar bumps (`sgl_physics::planar`):** step a `&mut [planar::Body]` (`id`, 2D `Shape`, `position`, `heading`, `velocity`, `spin`, `inverse_mass`, `inverse_inertia` via `box_inverse_inertia`/`disc_inverse_inertia`) with `planar::advance(&mut bodies, dt, &settings, collide_filter)`. Runs earliest-TOI impacts up to `MAX_IMPACTS` (64), separates residual overlap, and returns ordered impacts. Keep overlapping bodies `> 1e-6` units across.

## Determinism, serialization & networking

- Bit-identical across native and `wasm32`, independent of world iteration order (ties break by lowest `id`, then position), computed body-relative (split ultra-long colliders to preserve precision).
- Enable `serde` feature to serialize plain types; each exposes `MAX_POSTCARD_BYTES` (e.g., 24 3D `MoverState`s fit one `sgl-net` `MAX_LATEST_STATE_BYTES` packet) and implements `sgl_core::CanonicalWrite` for desync digests.

## Examples, contract & checks

- Examples: [platformer.rs](../../examples/sgl-physics/examples/platformer.rs) · [net_mover.rs](../../examples/sgl-physics/examples/net_mover.rs)
- Contract: [specs/physics.md](../../specs/physics.md) · Choosing physics: [docs/README.md#physics](../../docs/README.md#physics)
- Checks: `cargo test -p sgl-physics -p sgl-physics-tests`
