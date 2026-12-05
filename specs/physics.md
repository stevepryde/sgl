# Physics

`sgl-physics` is SGL's kinematic physics for 2D and 3D games
([D-94](decisions.md)): bodies move because the game says so, and SGL finds
what they hit and where they end up. It has no rigid bodies, forces, joints
or solver, holds no loop, and keeps no state the game does not own. A game
whose play is stacking, joints or rag dolls adds Rapier itself.

This slice gives box bodies against box colliders, whole or cut by one
plane into ramps (#915), the mover step (#916), round bodies (balls and
capsules) and convex colliders met through a convex kernel ported from
Box2D and Box3D (#919, 19), planar bumps for vehicles (#921, 20), moving
colliders: platforms that carry and push, bodies that block or nudge each
other, and triggers (#920, 21), 3D surfaces for sight, ground, and
walking on `TriangleSet` meshes: triangles, height fields and
`ground_under` (#923, #922, 22), and picking by a ray's closed spans
(#930, 15). Active-edge seam handling for walking directly on a
`HeightField` is not built until a game needs it.

## Requirements

1. **Boundary.** `sgl-physics` depends on `sgl-core` and no other SGL crate,
   with an optional `serde` feature. It has no I/O, clocks or threads, runs
   on the CPU, and builds the same for native, `wasm32` and a headless
   server, without wgpu or winit.
2. **Pure and plain.** Every function's result depends only on its arguments
   and on what the world answers. Every value a game keeps between steps is
   plain data the game owns: `Copy`, with no handle into SGL and no cache
   behind it. Restoring an earlier value and repeating the same calls
   repeats the same results.
3. **Near is as good as far.** A query is computed relative to the body, so
   its accuracy depends on the sizes of the shapes and the distance between
   them, not on how far they are from the origin (a driving game's route runs
   for kilometres). A body pushed out of a solid (17) is placed relative to
   where it starts too: the same scene shifted by a power of two that keeps
   every difference exact is pushed out to the place it is near the origin,
   rounded at the far coordinate (within a unit in the last place there).
   The one exception is a rounding allowance (10) that grows with the
   distance: a place inside a collider by no more than that collider's
   allowance is touching far out and inside near the origin, so a body that
   starts, or would end, that close to a surface may be freed differently.
4. **The same on every target.** The crate uses only IEEE-754 add, subtract,
   multiply, divide, square root, comparison, minimum, maximum and floor, in
   a fixed order, with no fused multiply-add and no platform maths function.
   A value's magnitude and the power of two at or below it are read from
   its bits, which no target rounds.
   Iterative routines run a fixed number of steps or stop on a comparison of
   such values. Equal inputs give bit-equal results on native and `wasm32`.
5. **Ready for the network.** State types serialise with the `serde` feature
   and each documents its largest postcard size (`MAX_POSTCARD_BYTES`), so a
   game can see what fits `sgl-net`'s `MAX_LATEST_STATE_BYTES`. They
   implement `CanonicalWrite`, so a client and a server compare one digest to
   find a desync. Nothing in the crate knows about `sgl-net`. A
   `MoverConfig` serialises as the `MoverSettings` it was built from and is
   validated again, to the same bits, when deserialised.
6. **Order never shows.** A result never depends on the order a world visits
   colliders in, or on the order a set was built in: contacts at the same
   instant resolve to the lowest id, then the lowest position, compared
   component by component (then the normal, the shape and the cut, so the
   order is total). A list of colliders is in a fixed order (id, position,
   shape, kind, layers, cut, velocity, push) and holds each collider once,
   however many times a world visited it. A set is derived data: a game may
   keep it and update it by id, or rebuild it from its own state at any
   step, in any order, and get the same results.
7. **One implementation for each pair of shapes,** and one mover for every
   body shape, generic over the sealed `Vector` trait for `Vec2` and `Vec3`:
   no 2D-only or 3D-only copy of an algorithm. Box against box, whole or
   cut, is the closed-form sweep and is exact, and so is a point (a box
   with no extent, as `ray` casts) against a ball, a capsule, a 2D polygon
   or a 3D triangle (15, Rays). Every other pair goes through the convex
   kernel (19), on one dispatch on the pair, in `sweep.rs`; nothing else in
   the crate assumes a body is a box beyond the
   bounding half-extents the worlds use. For those pairs a query's
   tolerance scales with the sizes of the two shapes, and the mover's
   tolerances derive from the game's `skin`; never a fixed length. `cast`,
   `ray`, `ray_spans`, `overlaps` and `distance` take no length. Among box
   pairs, a 3D
   query with no motion along z, among colliders that span the body on z,
   gives bit-equal x and y to the 2D query; the kernel's two dimensions are
   different solvers, so a pair through it agrees between them only to its
   tolerance.
8. **Bounded work.** No query walks a range the caller's data can make
   unbounded; a query over a cap answers `Unanswered` and the caller moves
   nothing.
9. **Colliders.** A `Collider` is a `Shape` (`Box { half }`, `Ball {
   radius }`, `Capsule { half_axis, radius }` or `Convex`, 19) at a
   position (its centre), a `ColliderKind` (`Solid`, `OneWay` or
   `Sensor`), `layers: u32`, `id: u64`, an optional `Cut` (16, Ramps), a
   `velocity` (zero by default) and a `push` (`Push::Rigid` by default, or
   `Push::Soft(limit)`), which only the mover reads (21).
   The id is the game's: SGL carries it into results and uses it to break
   ties, and hands out no handles.
   Within one `ColliderSet` an id is unique, and inserting an id already
   present replaces that collider; in a slice, a cell world or a pair, ids
   may repeat. A query takes a mask and meets a collider when
   `layers & mask != 0`. A sensor never blocks; a one-way platform blocks
   only motion into a floor-classified face (one within `normal_threshold`
   of the configured up axis). A collider with a negative half-extent or
   radius, or a position, half-extent, radius or axis that is not finite,
   occupies nothing: every query skips it, through every world. So does a
   cut collider whose cut leaves nothing of its box, a cut on a shape that
   is not a box, and a one-way platform that is not a whole box (cut, or
   not a box); `Collider::with_cut` and `with_kind` refuse to build them.
10. **Worlds.** A query reaches colliders only through the `World` trait.
    `colliders_near` visits every collider that may overlap a closed region;
    `colliders_along`, which the moving queries (`cast`, `ray`, `ray_spans`,
    `slide`, `snap_to_ground`, `move_and_collide`) use, visits every collider that may
    overlap a closed box swept by a motion, and defaults to
    `colliders_near` over the box enclosing the start and the end. Either
    may visit more, in any order and more than once, or answer
    `Unanswered`. A world offers every collider whose box, grown on each
    axis by the collider's rounding allowance `4ε(|position| + half)` (`ε`
    is `f32::EPSILON`), meets the region: a face computed relative to the
    body may lie that far from where it lies in world coordinates. It is
    implemented for a slice (every collider), `ColliderSet`, `CellWorld`, a
    pair `(A, B)` (both; unanswered when either is), the 3D surfaces
    `TriangleSet` and `HeightField` (22) and references to them.
    - `ColliderSet` buckets colliders in a uniform grid of the game's cell
      size. An insert buckets at most a fixed number of cells (1024) and
      keeps a larger collider apart; a move within the cells a collider
      already meets touches no bucket. It buckets each collider by its box
      grown by its rounding allowance. Along a motion it walks the cells as
      `CellWorld` does, in the same steps, each step's box grown by the
      rounding of the sweep's largest coordinate (`8ε` of it, which covers
      the rounding of the steps' ends) and held to the box enclosing the
      sweep, so a long ray or sweep is offered what lies along it. A query
      offers each collider once and allocates nothing. It asks at most an
      eighth as many cells as the set holds colliders; a region or a walk
      of more scans the colliders instead, against the box enclosing the
      region or the sweep, since asking a cell costs about what scanning
      eight colliders does ([D-111](decisions.md)). An inverted or
      non-finite box addresses no cells. It never refuses a query.
    - `CellWorld` is a tile or voxel grid the game answers cell by cell: a
      cell size and a function from an integer cell to that cell's
      colliders in cell-local units (the cell runs from 0 to 1), converted
      by SGL as `(cell + local) * cell_size`, its velocity (cells per
      second) and a soft push's limit scaled by the cell size. A cell's colliders lie within
      it, so it grows the region by `8ε(largest coordinate + cell_size)`,
      which covers their rounding allowance, and walks every cell the grown
      region meets, a cell whose upper face the region starts on included.
      Along a motion it cuts the motion into as many equal steps as it
      crosses cells along its longest axis and walks, step by step, the
      cells each step's swept box meets that the step before did not, each
      cell once. It walks at most `MAX_QUERY_CELLS` (4096) cells for one
      query, counting only the cells it walks; past that, or past the `i32`
      grid, it answers `Unanswered` without asking about any cell. An
      unloaded cell is the game's policy: it emits a full box or nothing.
    - A query pads its region by a rounding allowance that scales with its
      own coordinates (`8ε` of the largest), and a world covers the
      collider's, so a collider reached exactly at the end of a motion is
      offered by any world. Padding only adds candidates.
    - Worlds find every shape by its bounding half-extents, centred on its
      position: a ball's radius, a capsule's axis plus radius on each axis,
      a convex shape's largest coordinate on each axis. A kernel pair makes
      contact a slop apart (19), so the kernel could find one with a
      collider just outside the region a world offers. A query therefore
      meets a collider through the kernel only when the collider's box,
      grown by its rounding allowance, meets the body's box swept by the
      motion (or, for `overlaps`, its box) padded by half the query's pad:
      a test every world's offer covers, so the result never depends on the
      world, and the allowances above need not grow. A collider it leaves
      out the body never reaches; it may end within the slop of one without
      contact.
11. **Sweep.** Between boxes, the sweep is a closed-form slab test in the
    body's frame, returning `t ∈ [0, 1]` and a unit normal pointing from the surface
    toward the body, from the last axis to enter: axis-aligned, or a cut's
    normal. Boxes that touch enter at exactly `t = 0`, read from the same
    edges as the overlap test, and touching is not overlap. An exact tie between entering axes
    resolves, for `slide` and `snap_to_ground`, to the axis most
    along `up` (on equal lengths y, then x, then z), then the others y, x,
    z; `cast` and `ray`, which have no up, resolve it y, then x, then z. A
    cut's axis comes after every cardinal axis: it decides only when it
    enters strictly last.
    Already overlapping, moving away, and zero or non-finite motion give no
    contact. A box with no extent sweeps as a ray. A point against a ball,
    a capsule, a polygon or a triangle is swept exactly (15, Rays); every
    other pair by the kernel (19).
12. **Mover settings.** `MoverConfig` is constructed only through `new`,
    from a `MoverSettings` whose public fields name each value; its own
    fields are private with read-only accessors, so callers cannot bypass
    validation or change the normalised up axis. `new` refuses an
    `up` that is zero or not finite, a `normal_threshold` outside
    `(0, 1)`, and a negative or non-finite `skin`, `snap_distance` or
    `block_epsilon`. Every other `up` is a direction, however short or
    long: the crate normalises every direction (`up`, a cut's normal, a
    convex shape's rotation, a separation's normal, a planar body's
    heading and its turns) by one routine that
    divides by the largest absolute component before squaring, so neither
    underflow nor overflow occurs and the result is unit to within a few
    units in the last place. It names the up axis, skin, snap distance, floor
    threshold and blocked tolerance in the game's units, with no defaults.
    Results mirror exactly between y-up and y-down worlds.
    A stated limit: `skin` must be larger than the spacing of `f32` values
    at the body's distance from the origin (about the coordinate times
    2^-23); below that a body can end a rounding step or two inside a
    solid. At 65,536 units, where the spacing is 1/128, a skin of 0.01 is
    too small.
13. **Move and slide.** `slide` slides a body against a world,
    sweeps every finite nonzero remainder without an absolute motion cutoff,
    slides at most a fixed number of times (`MAX_SLIDES_2D`, 3: a floor, a
    ramp and a wall; `MAX_SLIDES_3D`, 4: a floor, a ramp and the two walls
    of a corner; raised by one each for ramps, #915), and never moves the
    body more than a rounding step into a solid collider. A body that starts inside one
    may move out or along it, and its least penetration depth never grows.
    The way out meets any motion into it, however little, so a slide lifts
    its turn along that face out of it by what rounding left going in: by
    doubling nudges from a unit in the last place of the motion's largest
    component, on the axis the face's normal is largest along, until the
    motion goes no deeper in exact arithmetic, at most 4,095 such units
    (D-142). Rounding never stops such a body or takes it deeper.
    A round or convex body inside a collider through the kernel may move
    where a way out is known and is otherwise not moved (19).
    `slide` does not push bodies out; `move_and_slide` does (17). Skin back-off
    shortens the whole swept motion to leave the configured gap along the
    contact normal, never reversing it or moving off the tested segment.
    The motion left after a contact is everything the pass did not apply,
    the skin back-off included: after a wall or ceiling contact, sliding
    projects it onto the face, removing only its part into the face, so a
    body pushed into a wall keeps its whole fall and its whole run along
    the wall; after a floor contact, it turns it along the face (16,
    Ramps). `snap_to_ground` probes `snap_distance` along `-up`, grounds
    on a floor-classified face met first, and backs off along its probe.
    A steeper face met first (a slope too steep to stand on, or the nose
    of a step met on a round bottom) leaves the body where it is: a snap
    never moves a body into such a face or past it, and never grounds one
    on a floor further down a slope under it. The body is then on the
    ground, without moving, only where that face is beside it: where it
    already rests on a floor, one its probe would touch within twice
    `skin` along the floor's normal (a body at the foot of a steep slope,
    or beside a step); or where the face is the edge of a floor face (a
    step's nose is the edge of its top, which a whole box reports, 19)
    and a floor lies under the body within `snap_distance` (a body held
    at a step's nose over the foot of a ramp). A cut box, a round or
    convex collider and a surface's ridge report no such edge, and ground
    a body beside them only where it rests. A
    one-way platform blocks a body within `skin` (plus rounding) below its
    floor face, never a body deeper inside it. A motion, position or body
    size that is not finite moves nothing and reports no contact, and so
    does a finite position and motion whose sum `f32` cannot hold (a
    `snap_to_ground` probe included): a finite body never moves to an
    infinite place.
14. **Contacts.** `Contacts` records the floor, wall and ceiling contacts of
    a move, the last floor, ceiling and wall normals, the ids of the last
    floor, wall and ceiling met, the motion asked for and applied, and
    whether motion against or along `up` was asked for and not achieved by
    more than `block_epsilon`. The motion applied is measured relative to
    the body, as the sum of the translations the move applied, never as a
    difference of absolute positions, so `effective` and the blocked flags
    read the same near the origin and far from it (3). A `move_and_slide` step also reports whether
    it climbed a step (`stepped`), its ledge guard shortened the move
    (`ledge_guarded`), it pushed the body out (`pushed_out`) or the body is
    `stuck` or `crushed`, and the ids of the moving collider that carried
    the body (`carried_by`) and of the collider that pushed it
    (`pushed_by`, 21). The last-contact fields report; the mover's velocity rule
    reads every face met (17), not them.
15. **Queries.** `overlaps` lists every collider on the masked layers the
    body's shape overlaps, sensors included, in the fixed order, each once.
    A cut collider is met as the shape it is: a ray, a cast or an overlap
    passes through the part its cut removed. Touching is not overlap for
    box pairs and for shapes with a radius; two radius-less shapes met
    through the kernel that touch exactly may read either way.
    `cast` reports the first non-sensor collider a moving shape meets (`t`,
    normal and id), meeting a one-way platform as a whole box. A body
    overlapping a collider by no more than the collider's rounding allowance
    on one axis, moving into that face, meets it at `t = 0`: in world
    coordinates it touches; through the kernel, by no more than its slop. A
    collider the body overlaps more deeply at the start is passed. For a
    kernel pair `t` is where the shapes come within the contact band (19),
    before they touch. `ray` is a cast of a box with no extent.
    - **Rays.** A ray is exact against every shape but a 3D hull of four or
      more points: against a box or a cut box by the sweep (11), and
      against a ball, a capsule, a 2D polygon and a 3D triangle (a convex
      shape of exactly three points) by a closed form of its own, ported
      from Box2D's and Box3D's ray casts (`PROVENANCE.md`): the ball's and
      the capsule's crossings measured from the ray's closest approach, the
      polygon clipped against its edges' half-planes, the triangle crossed
      from either side. `t` and the point it gives are the true crossing to
      a few units in the last place of the coordinates involved (the
      shape's position relative to the ray's start, its size and the ray's
      length; 3), with no slop; near a tangent the crossing along the ray
      is ill-conditioned, but the point still lies on the surface to that
      bound. The normal is the surface's there: along the radius of a ball
      or a capsule, the edge's of a polygon (at a corner, the edge the ray
      enters by last), a triangle's own plane normal, from its corners
      alone, turned against the ray. A ray starting on a ball, a capsule or
      a polygon and moving in meets it at `t = 0`, as does one starting
      inside by no more than the collider's rounding allowance; one starting
      deeper inside passes it, as for a box. A triangle has no inside: a ray
      starting on its plane (within eight units in the last place of its
      largest corner coordinate relative to the ray), where the plane lies
      in the triangle, and leaving the plane meets it at once, to whichever
      side it goes; one moving in the plane meets nothing, from on the
      triangle or not (a graze). A ray passing within that rounding of a
      triangle's edge meets the triangle, so a seam between two triangles
      has no gap; at a shared edge or corner the tie rule (6) picks one,
      and coplanar neighbours give the same normal (to the bit where their
      corners' cross products are exact). A graze, a hit whose normal the
      ray does not approach (tangent to a ball or a capsule, along a
      polygon's edge, moving in a triangle's plane), is no contact. A 3D
      hull of four or more points stores no faces to cross, so a ray meets
      it through the kernel, a slop short (19), as it meets a capsule of no
      radius (a segment, met where the ray crosses it) and a three-point
      hull with no area. A ball of no radius is a point, and a ray, which
      has no extent either, never meets it: the kernel makes no contact
      between two shapes with no extent. A body with extent
      (`cast` with a ball, say) keeps its pairs: every one but box against
      box is met through the kernel, within its band.
    - **Spans.** `ray_spans` answers a different question from `ray`
      ([D-97](decisions.md)): not what stops a point, but what a pointer, a
      crosshair or an aimed tool is over. It lists every collider on the
      masked layers whose closed solid the ray touches, each as a
      `RaySpan`: `enter` and `exit`, the
      fractions of the motion between which the ray is in the solid
      (`0 <= enter <= exit <= 1`), the outward unit normal of the surface
      crossed at each, and the collider's id. The surface is part of the
      solid, so everything `ray` passes as a graze or a start inside is a
      span: a ray lying in a box's face or along its edge, one through a
      corner or tangent to a ball or a capsule (`enter == exit`), one along
      a polygon's edge or in a ramp's plane, and a ray starting inside.
      Nothing is grown to make that so: no radius, margin or allowance.
      Each decision is one comparison of the values the contact ray
      computes, relative to the ray's start (3), so a ray beside a solid
      by any amount `f32` holds there has no span, and a start or a
      tangent within the rounding of those values may read either way.
      `enter_normal` is `None` when the ray starts in the solid without
      entering it there (inside it, or on its surface and leaving), and
      then `enter` is 0; `exit_normal` is `None` when the ray ends in the
      solid, and then `exit` is 1. What a game does with a collider its
      ray starts in, and which of two colliders sharing a face owns a ray
      lying in it (both are listed), is the game's rule.
      Colliders of every kind are listed, sensors included and a one-way
      platform whole, as `overlaps` lists them, each where it stands; the
      mask selects among them. The list is ordered by `enter`, then by the
      fixed order of colliders (6), and holds a collider once however many
      times a world visited it. A zero or non-finite motion and a
      non-finite origin list nothing.
      A box's normals are axis-aligned, by the last axis to let the ray in
      and the first to let it out, a tie resolving y, then x, then z; a
      cut's plane gives its normal only when it lets the ray in strictly
      last or out strictly first (11). The kernels are the contact ray's:
      the slabs and the cut's plane of the box sweep, both roots of the
      ball's line crossing, the polygon's half-plane clip. A capsule is
      its two end balls and the side between them, the side in a closed
      form of its own (`PROVENANCE.md`, departure 35); its normal is the
      direction from the nearest point of its segment. It reads a box,
      whole or cut, a ball, a capsule and a 2D polygon. A 3D convex shape
      has no span and is never listed: a triangle is a surface with no
      solid, which `ray` already meets from either side, and a hull
      stores no faces. Nor is a ball or a capsule of no radius. So a
      `TriangleSet` or a `HeightField` lists nothing.
    `distance` measures a shape at a position against one collider, of any
    kind or layer: the gap between their surfaces and the unit normal from
    the collider toward the shape, zero and no normal when they touch or
    overlap, and `None` when the collider occupies nothing or the shape or
    position is not sound. Two whole boxes are measured in closed form,
    every other pair by the kernel's GJK, a cut box as the solid part its
    plane leaves.
    `move_and_collide` (Godot's name and meaning) moves a shape by a delta
    until the first collider that blocks it as it would block `slide`,
    stops a `skin` short along its path, and returns the translation and
    the contact; it does not slide. A body stopped so and moved along the
    face is not blocked by it. Like `slide`, it moves nothing and reports
    no contact for a motion, position or body size that is not finite, or
    a finite position and motion whose sum `f32` cannot hold.
16. **Ramps.** A collider may be cut by one plane through its box; its solid
    part is the box on the plane's inner side. In 3D the plane's normal has
    one zero component. The sweep against a cut box is exact, and a contact
    on the cut reports the plane's normal.
    - `Cut` is a unit `normal` and an `offset` from the box's centre: the
      solid part is the box where `normal · (p − position) ≤ offset`. Its
      constructor normalises the normal (the ramp's only square root) as
      `up` is normalised (12), so a normal however short or long, its
      squared length underflowing or overflowing `f32`, comes out unit, and
      refuses a zero or non-finite normal, a non-finite offset, and, in 3D,
      a normal with no zero component; `Collider::with_cut` and
      `with_kind` refuse a one-way platform with a cut. A cut serialises as
      the normal it was built from and its offset, and is validated again,
      to the same bits, when deserialised. A `CellWorld` scales a cut's
      offset with its box; every world offers a cut collider by its box.
    - The sweep is the slab test on the cardinal axes, by the solid part's
      extent along each, and on the cut's normal, by the plane: a box and a
      cut box are separated on one of those axes exactly when the normal
      has a zero component in 3D. A body that overlaps a cut box may leave
      it or move along it, never deeper, its axis of least penetration
      chosen among those axes.
    - Motion left after a contact with a floor-classified face turns along
      that face and keeps its horizontal length, so a walkable slope does
      not slow a body. Motion left after any other contact is projected onto
      the face (13), except that a face tilted toward `up` and too
      steep to stand on (or the nose of a step a round body meets on its
      curve) gives it no height it did not already have. A motion that
      falls and is pushed across `up` into such a face is taken in two
      parts (D-141): the push is stopped as a wall stops it, keeping only
      its part level along the face, and the fall is projected onto the
      face, so a body falling onto such a slope slides down it whatever
      the push, and gains speed down it as it falls. A body pushed into
      such a face while resting on a floor (one a probe along `-up` that
      only a floor stops meets within twice `skin` along the floor's
      normal, as in 13) meets that floor too, at once, which takes the
      fall: a body pushed at the foot of such a slope stops there and
      holds still, whichever face its move meets first, and the slide
      reports the floor. A slide never moves a body into a face it has
      already touched in the same move: between two such faces the
      remaining motion follows their crease, and among three it stops. A
      face met again is one face: normals whose dot product is over
      `1 - 1e-4` (under 0.81° apart, well over the rounding between two
      readings of a face) are one face's, and what rounding leaves of the
      motion along a face it was just slid along is not motion into it.
      The sweep that reads the face next holds to that: a motion with no
      more than a hundred-thousandth of its length into a face runs along
      it, for a body within the contact band of a round or convex pair
      (19) as on a surface's triangle (22).
    - "Motion left" after a floor is everything the pass did not apply,
      the skin back-off included, so a body walking or landing on any floor
      covers exactly its motion across `up` when nothing else stops it. Its
      part across `up` is kept whole, direction included, and only its part
      along `up` changes to keep it on the face. In 2D two faces that are not
      parallel meet at a point, so their crease stops the motion; faces
      parallel to one already met add no constraint.
17. **Mover.** `move_and_slide` (Godot's name and meaning) is one fixed
    step of a character over a `MoverState { position, velocity, floor }`
    the game owns: plain `Copy` data, `floor` the normal and id of the
    floor it stands on or `None`, serialised and hashed like the other
    state types. It takes the game's `dt` and `MoverOptions { step_height,
    ledge_drop, drop_through, mask }` per call (lengths finite and
    non-negative, or it panics). A negative or non-finite `dt`, a
    non-finite velocity, a state whose position or body shape is not
    finite, and finite inputs whose sum `f32` cannot hold (a position plus
    the motion a stage would apply) change nothing in the state and report
    no contact. The step keeps what it applies as a translation from where
    the body started: each stage starts from the translation so far, never
    from a rounded absolute position, `effective` and the blocked flags
    read it (14), and the position written back is the start plus it. In
    order, it:
    - carries a body standing on a moving collider as it moved (21); the
      push-out reads the body at the place the carry left it;
    - pushes a body inside a rigid solid collider out (one that a moving
      collider moved into is pressed the way it moved first, 21) the shortest
      way that frees it, at most its own size along each axis: the body's
      full extent on that axis (twice its half-extent). It tries at
      most `MAX_PUSH_OUT_PLANES` (8) distances per axis, each putting the
      body's box a `skin` from a face of a collider's box (a round or
      convex collider offers the faces of the box that encloses it) or
      from a ramp's plane; a ramp's distance on one axis is worked out
      from the distances on the others (one ramp's plane per place), one
      more place moves the body along each ramp's normal a `skin` out of
      its plane, and one more along the normal out of each kernel overlap
      whose cores are apart, a `skin` clear of the collider's own surface
      (19). When more
      distances than the cap are in reach on an axis, it keeps the nearest
      (staying put, zero, among them), and of two equally near the negative
      one. The nearest free place wins; of two equally near, the one most
      along `up`, then the lowest component by component, x first. Whether
      a place is free is decided by each collider's real shape, cut
      included (`overlaps`), less its rounding allowance (10): a place
      inside one by no more than that touches it. Near and far from the
      origin it frees a body alike, but for that allowance (3). One it
      cannot free stays untouched and reports
      `stuck` (or `crushed`, 21), its velocity and floor untouched.
      One-way colliders, soft colliders and sensors never push;
    - moves by `velocity * dt` with one `slide`, whose floor rule (16)
      keeps a walk's motion across `up` whole, on flat floors and ramps; a
      walking body is one on a floor at the start and not rising along
      `up`;
    - climbs a step when a walking body is stopped by a wall and
      `step_height` is not zero: lift by up to `step_height` (a ceiling
      shortens it), the same move across `up` and no further, settle by
      the lift plus `snap_distance`; kept only if it ends on a floor (a
      ramp's included) and gains more than `block_epsilon` and the gap
      below of distance along the requested direction across `up` over
      the plain move. So a body carried over a sill lands where it was
      asked to move, at whatever height, and no step moves a body further
      across `up` than it asked, but for the move on below.

      A lifted move can end with the body not yet over the step. The
      plain move stops short of the step's face, so a lifted move that
      ends short of the face too sets the body down beside it, on the
      floor it left, in that gap. And a body with a radius (a ball, a
      capsule) has its lowest point a radius behind its leading surface:
      lifted over a step's edge by a short move, it comes down on the edge
      along a normal leaning off the floor and slides back off it. Neither
      is a step: the gain must exceed `block_epsilon` by the gap, which
      is `skin * 65 / 64` for a box or a convex body, the most the plain
      move keeps from a face (19), and two skins for a round body. The
      body then moves on, still lifted, from where the requested
      move left it, across what stands in its way: the first face its
      settle met, when that is not a floor and faces back along the
      requested direction, or else every wall the plain move met that
      does. The move is against each one's normal across `up`, by
      `radius * (1 - sqrt(1 - normal_threshold²)) + 2 * skin`: the skin
      the body was stopped at and a skin to spare (all of it for a box,
      which has no radius), and what brings a round body's lowest point
      far enough past an edge for the edge to be a floor under it. It
      settles again, and the step is kept if it ends on a floor, gains
      more than `block_epsilon` along the requested direction, and ends
      more than `block_epsilon` and the gap on from the plain move along
      the move on. The move on has no part along a wall, so one that still
      stands in the way of the lifted body (a wall, a pillar, or a slope
      too steep to stand on, taller than the lift) turns none of it into a
      run: a body sliding along one moves as it does with no step height,
      whatever the room above it. A step met at any angle is climbed, and
      the body advances along its edge by the requested move only. So
      `stepped` is reported only by a step-up that carries the body past
      the face that stopped it, once for each step climbed, and a body
      creeping at a step, by less than a skin or than `block_epsilon` a
      step, climbs it in the step its move first reaches the face;
    - with `ledge_drop` set, guards a walking body whose move ends with no
      floor within `ledge_drop` or `snap_distance`, whichever is further
      (plus `skin`), below it, so the ground a walker follows down a ramp
      is never a ledge: the move across
      `up` is made again one world axis at a time, each ending at the last
      supported point, found by halving `LEDGE_SEARCH_STEPS` (16) times;
      the body may overhang until its trailing edge reaches the edge, and
      motion along the edge is kept;
    - nudges a body off the soft colliders it overlaps (21);
    - snaps a walking body to the ground where it ends (13). A walking
      body that ends a move beside a face it cannot stand on, inside its
      skin and having touched nothing, keeps the floor under it, so its
      next step meets that face as a wall and may climb it;
    - removes from `velocity`, for every face the step met in the order
      met, the part that points into it, by the rules `slide` applies to
      the motion it has left (13, 16): a floor removes the part against
      `up`; a wall or a ceiling projects it onto the face; a slope too
      steep to stand on does too and gives it no height, a fall pushed into
      it sliding down it as the motion's does (16) unless the step met a
      floor, which takes the fall; and a later face
      never turns it into an earlier one (a floor counting as `up`), so it
      follows their crease or stops. A body wedged between faces, or
      pinned in a corner, keeps no velocity into any of them. A carried body
      that leaves its platform keeps the platform's velocity (21);
    - sets `floor`: for a walking body, the floor the snap finds under it
      where it ends, or `None` once it has walked off one, whatever it
      touched on the way; for any other body, the last floor it met, so a
      landing sets it.

    A body standing on a walkable ramp under gravity stays where it is:
    the floor rule takes the fall out of the motion and the velocity
    alike, and leaves no part across `up` to slide down the slope with.
    A resting body stays where it is to within the skin: on its first
    steps it may close up to `skin` of its gap along `-up`, and once a
    step leaves it where it was its position is bit-equal step to step.

    `drop_through` passes every one-way collider for the step. Any
    `Unanswered` query leaves the state exactly as it was and returns
    `Unanswered`. Nothing is cached between calls. Gravity, jumping,
    speeds, flying and water are the game's: how it sets the velocity.
18. **Ledges.** `find_ledge` finds the top edge of the wall a body is
    pressed against (within twice `skin` along a direction across `up`)
    when that edge lies within `reach` of the body's top, above or below,
    and returns where the body would hang (beside the wall, its top level
    with the edge plus `skin`), where it would stand (a `skin` above the
    top and past the edge) and the id of what it would stand on. It
    refuses a ledge with anything solid where the body would hang, beside
    the wall as it rises, or where it would move to stand, and a one-way
    collider's side is never a wall. Hanging and climbing are the game's.
19. **Round and convex shapes.** `Shape::Ball { radius }` (a circle, a
    sphere), `Shape::Capsule { half_axis, radius }` (the segment from
    `-half_axis` to `half_axis` grown by `radius`) and `Shape::Convex`, a
    convex polygon of up to 8 vertices in 2D and the convex hull of up to
    16 points in 3D, are bodies and colliders for every query and for the
    mover. A `Convex` is built by `Convex::polygon(points, cos, sin)` (2D)
    or `Convex::hull(points, quaternion)` (3D) from the game's points about
    the shape's centre and a rotation the game supplies (normalised first,
    as `up` is (12); the crate calls no trigonometric function); it stores the turned
    points inline, so `Shape` stays `Copy`, and refuses non-finite points,
    too many or too few (3 to 8 in 2D, 1 to 16 in 3D), and in 2D vertices
    that are not strictly convex and counter-clockwise. It serialises as
    its turned points and is validated again, to the same bits, when
    deserialised. Its largest postcard size is `Convex::MAX_POSTCARD_BYTES`
    (193 in 3D, 65 in 2D); `Shape::MAX_POSTCARD_BYTES` grows to that plus
    a tag (194, 66) and `Collider::MAX_POSTCARD_BYTES` with it (256, 116,
    with its velocity and push, 21).
    - **The kernel.** Every pair but box against box and a ray's exact
      pairs (15, Rays) goes through `crate::convex`, GJK distance and the
      conservative-advancement shape
      cast ported from Box2D 3.2 and Box3D 0.1 (`PROVENANCE.md`): each
      shape is a proxy, a few points grown by a radius (a ball one point, a
      capsule two, a box its corners, a cut box the corners and plane
      crossings of its solid part, a convex shape its points), in the
      body's frame.
    - **Any size.** The kernel takes every product of two lengths at unit
      size, in both dimensions: the points it multiplies, times the power
      of two that brings their largest component to about 1, which changes
      no digit of them. A pair is therefore measured, cast and moved to
      within the rounding of `f32` at its own size, whatever that size is
      (a planet measured in metres, or shapes a trillionth of a unit
      across), and a pair scaled by a power of two gives the same answer to
      the bit, where lengths multiplied out at the pair's size read every
      pair beyond a few million units, or under a millionth of one, as
      overlapping (D-135, D-138). The 2D time of impact (20) is timed the
      same way, and `Convex::polygon`'s convexity test is taken at unit
      size too, so a polygon is convex or not whatever its size.
    - **The slop.** The kernel cannot tell radius-less shapes that touch
      from shapes that overlap a little, so a kernel pair makes contact
      when the shapes come within a small length, the slop, of each other:
      a cast stops the body between `slop` and `1.25 * slop` short of the
      target and never past it (the kernel's target between the cores is
      `max(slop, radii - slop)`, reached within a quarter slop, so the
      crate grows the moving proxy by twice the slop to make it the radii
      plus one slop). A query's slop is a hundredth of the smaller shape's
      extent (its largest half-extent), a contact error no game sees at
      play scale, and at most a quarter of the smaller radius, which keeps
      a contact on a round surface within a third of a radius of where the
      surfaces touch; a shape with no extent (a ray) or no radius does not
      count. The mover's slop (`slide`, `snap_to_ground`,
      `move_and_collide`, `move_and_slide`, `find_ledge`) is a sixteenth of
      `skin`, or the query's when the skin is zero. Either is at least 32
      units in the last place of the largest coordinate the cast meets,
      eight times the rounding of the distance the cast must land within a
      quarter slop of, so `f32` can reach it.
    - **Within the band.** A move stops only where the shapes would
      touch, so it can end with the body inside the band of a collider it
      did not meet. From there the collider is met at `t = 0` by a motion
      that goes into the normal between them by more than a
      hundred-thousandth of its length, or by as much as the gap between
      them; any other motion meets nothing (D-140). Less than that share
      is motion along the face (16): what rounding leaves along the normal
      of a motion a slide just turned along that face, after a floor
      under a millionth of its length. The plane between two convex
      shapes stays between them while the body moves less than their gap
      toward it, so a motion along the face never brings them together,
      however long it is. So a push into the face stops the body where it
      stands, a slide's turn along the face moves it, on a step's nose and
      a ramp as on a wall, and `move_and_collide` and `cast` pass a motion
      along the face from inside the band as they do from a skin away.
    - **The resting gap.** The mover reports a kernel contact where the
      body would touch: the kernel's fraction plus the slop (no more than
      the skin) over the approach speed along the contact normal. The skin
      back-off then leaves the body between `skin` and `skin + slop / 4`
      (`skin * 65 / 64`) from a flat face, measured to the face's plane, the
      same as a box to within a sixty-fourth of the skin. The back-off
      retraces the motion, so it can carry the body beside the face's edge,
      past the face's end: its gap to the face's plane is the same, and its
      nearest point on the collider is then the edge, at least as far. It
      rests at least `skin` from an edge or a corner (the distance between
      convex shapes along a straight motion
      is convex, so stepping back along the motion opens it at least as
      fast as along the normal). With a zero skin it rests between `slop`
      and `1.25 * slop` away. A query (`cast`, and `ray` against a hull)
      reports the kernel's own fraction, so a projectile stepped to a hit
      is a slop clear of the
      surface and its next cast meets it at `t = 0` when moving in.
    - **Never a clear path.** A cast that reaches the kernel's iteration
      cap, or whose result `f32` cannot tell from overlap, stops the body
      where it gave up (the shapes are still apart there), against the
      last normal found when the motion approaches it and otherwise against
      the motion itself. A hit whose normal the motion does not approach
      (a graze) is no contact.
    - **Overlapping bodies.** Through the kernel, a body overlaps a
      collider when their cores overlap or their surfaces do by any amount.
      When the cores are apart, the normal between them is a way out. When
      they overlap (a ball whose centre is inside a box), the body stepped
      back along its motion by the slop is tried; if the cores are apart
      there, that normal is the way out, and otherwise none is known.
      `slide`, `snap_to_ground` and `move_and_collide` let an overlapping
      body move along or out of a way out and block motion into it; with
      none known they block every motion, so the body does not move. A
      slide's turn along a way out is lifted out of it (13), so rounding
      does not stop it; `move_and_collide` turns nothing, and a motion a
      game turns along the face itself is blocked if any of it goes in. A
      cast passes a collider the body overlaps by more than the slop
      measured back along its motion. `move_and_slide` pushes a body out
      (17), the kernel's way out among its candidates. Guaranteed: a body
      that starts clear of every collider never ends inside one by more
      than rounding, and one that starts overlapping is never moved deeper
      along a known way out and not moved at all without one. Not
      guaranteed: the kernel measures no depth for overlapping cores, so a
      body deep inside a round or convex collider is freed only by the
      push-out's candidates, and is `stuck` when none frees it.
    - **One-way platforms.** A one-way platform is a whole box. A kernel
      contact with it lies on one or more of its faces; it blocks when its
      normal is a floor and the motion goes into it, or when it lies on a
      floor-classified face (edges and corners included) and the motion
      goes into that face. A ball or capsule meeting the platform's edge
      while falling lands on it, or, where the edge's normal leans past the
      floor threshold, is turned off it as a solid box would turn it, and
      never passes into it; rising through it passes.
    - **Normals.** A kernel contact's normal is the kernel's, not
      axis-aligned at an edge or a corner, so a round body slides around
      an outside corner and over seams between flush colliders; ties
      between contacts at one instant break as for boxes (6).

20. **Planar bumps.** `sgl_physics::planar` collides vehicles in a plane
    (#921): when two moving bodies first touch, how two overlapping ones
    separate, what a bump leaves them with, and several bodies advanced
    together through a step. 2D only: a 3D game uses it in its ground
    plane and keeps height to itself (a banked track, a waterline, a
    bridge above). It is not part of the mover, holds no state and has no
    world: what a vehicle does next, its handling, is the game's.
    - **Bodies.** A `planar::Body` is plain `Copy` data the game owns: the
      game's `id: u64`, a 2D `Shape` in its own frame (box, ball, capsule
      or convex polygon), a `position` (its centre of mass and the point it
      turns about), a `heading` (the cosine and sine of its angle,
      normalised before use), a `velocity`, a `spin` (radians per second,
      counter-clockwise positive), and an `inverse_mass` and
      `inverse_inertia`, zero for something a bump never moves or turns.
      `box_inverse_inertia` and `disc_inverse_inertia` give a uniform
      body's from its mass (zero for an infinite one). It serialises,
      implements `CanonicalWrite` and its largest postcard size is
      `Body::MAX_POSTCARD_BYTES` (112). A body with a non-finite number, a
      negative inverse mass or inertia, a heading with no direction or a
      shape that occupies nothing (9) occupies nothing: every planar
      function leaves it as it is and meets nothing with it. Every planar
      function answers finitely for finite inputs: a body whose own step
      `f32` cannot hold (its position plus its motion, its turn, or its
      velocity, spin or end after a bump) is left exactly as it was for that
      step and takes no further part in it, a bump whose result `f32` cannot
      hold changes nothing, and no other body is made non-finite by it.
    - **Turning.** The crate calls no trigonometric function. A turn of
      `angle` radians (a `Motion`'s `turn`, or `spin * dt`) is Box2D's
      normalised first-order step (`b2IntegrateRotation`): the heading
      turns by `atan(angle)`, short of `angle` by about a third of its
      square as a share (one per cent at a little over a tenth of a radian
      a step). The turned pair is normalised by the crate's one routine
      (12), which cannot overflow, so a heading stays a unit direction for
      any finite spin and step. Over a motion the heading is the normalised
      blend of its start and end values. A game that needs an exact angle
      keeps it and sets the heading from it.
    - **The slop and the contact gap.** A pair's slop is the query rule of
      19: a hundredth of the smaller shape's extent, at most a quarter of
      the smaller radius, at least 32 units in the last place of the
      largest coordinate met. `time_of_impact(a, motion_a, b, motion_b)`
      (`b2ComputeTimeOfImpact`, each shape grown by the slop so its target
      is the radii plus one slop) reports contact when the surfaces come
      within three quarters to one and a quarter slops of each other:
      `Toi::Hit { fraction, contact }` leaves them that far apart, and
      bodies already within a slop and a quarter hit at zero, approaching
      or not. A motion is a translation and a turn; the centre moves
      straight and the shape turns about it, so a spinning car's corner
      does not pass through another car.
    - **Never a clear path.** The outcome is typed: `Separated`, `Hit`,
      `Overlapping` (the cores overlap at the start, or the surfaces do by
      any amount) or `Failed { fraction, contact }`, clear only up to
      `fraction`. Box2D's search can pass over a contact that begins and
      ends within the motion when the shapes turn (its documented limit:
      a car clipping another's corner at speed); the answer is checked for
      one by the gap along the closest points' axis at the start of each
      stretch of the motion, which no translation can close unseen (it is
      concave in time), less how far turning can move the surfaces
      (`2 tan(phi / 2)` per unit of fraction for a blend of headings `phi`
      apart, times the reach), halving stretches that do not clear half a
      slop, at most 32 distance queries (`MAX_GAP_CHECKS`): a contact
      deeper than half a slop is found and searched to, and a check that
      cannot settle answers `Failed` where it stopped. A hit's contact is
      the manifold's at that instant: its normal, and the middle of its two
      points when their separations are within a slop (faces meeting
      flat), or else its closer point (a corner first).
    - **The manifold.** `manifold(a, b)` is Box2D 3.2's contact manifold
      (`b2CollidePolygons` and the circle and capsule functions of
      `src/manifold.c`, through the pair order of its contact registry; two
      capsules go through `b2CollidePolygons` as two-sided polygons): the
      unit normal from `a` toward `b`, up to two points midway between the
      surfaces, and the `depth` at the deepest point, negative (the gap)
      for shapes within four slops (Box2D's speculative distance) and
      `None` further apart. Moving `b` by the depth along the normal leaves
      them touching and not overlapping. Two balls whose centres coincide,
      or a ball centred on a capsule's segment, have no direction between
      them, and `manifold` gives them a zero normal. Unlike the kernel
      (19, Any size), the manifold compares lengths with Box2D's
      `FLT_EPSILON` and squares them at the pair's size: bodies under about
      a millionth of a unit across can be given a neighbouring feature's
      normal, and bodies beyond about `1e19` units are not answered
      (#1013).
    - **The bump.** `bump(a, b, contact, restitution, friction)` is Box2D's
      single-pair sequential impulse applied once, without warm starting:
      a normal impulse that reverses `restitution` of the approach, then
      friction clamped to `friction` times it, then a last normal impulse
      that removes any approach the friction left through the spins. It
      returns the new velocities and spins and the impulses (`Bump`); the
      game applies, scales or ignores them. Momentum and angular momentum
      are kept; kinetic energy is kept at restitution 1 without friction
      and never grows for restitution at most 1; the pair is never left
      approaching along the normal; a pair already parting, and a body with
      zero inverse mass and inertia, are unchanged. Restitution and
      friction are finite and not negative, or it panics.
    - **`advance(bodies, dt, settings, collide)`.** Several bodies moved
      together through `dt`: the earliest time of impact among the pairs,
      every body advanced to it, that pair bumped, and on with the time
      left, at most `settings.max_impacts` (`MAX_IMPACTS`, 64) times; the
      rest of the step then moves without impacts. A pair counts when it
      approaches at the contact faster than 64 units in the last place of
      its speeds there and can respond along the normal; a pair touching
      at the start that is parting is passed; a pair that overlaps, at the
      start of the step or where an earlier impact of it left the bodies
      (spawned so, landing on another as `collide` turns true, left so by
      a cap), is bumped where it stands, at that instant, at its
      manifold's contact (its normal, and the point a hit takes) when it
      approaches there (D-107); a failed time of impact
      stops the pair where it is clear when it approaches there. An impact
      elsewhere leaves a body's own motion as it was. Then whatever
      overlaps is pushed apart along its manifold to a slop apart, split
      by inverse mass, pair by pair, in passes, at most
      `settings.max_separation_passes` (`MAX_SEPARATION_PASSES`, 16),
      stopping after a pass that pushed nothing; a pair with no direction
      between them (20, The manifold) is pushed apart along +x, the one
      first in body order toward −x, by how far they overlap along x, and a
      push `f32` cannot hold leaves its pair where it is. It returns the
      `Impact`s in time order: the two ids (lower first), when (a fraction
      of the step), where, the normal and the normal impulse. `Settings {
      restitution,
      friction, max_impacts, max_separation_passes }` (`Settings::new`
      sets the caps at their most) is checked, or `advance` panics. A
      `dt` that is not positive and finite changes nothing.
    - **Height is the game's.** `collide(a, b)` says whether a pair can
      collide at all: a bridge over a road, an airborne car clearing a low
      prop. It is called with the bodies as they were at the start of the
      step, perhaps several times a pair, and must answer the same.
    - **Order, place and bounds.** Bodies are processed in id order (then
      their numbers), and ties between impacts at one instant go to the
      pair first in that order, so a shuffled slice gives the same bodies
      and impacts, bit for bit. Every pair is computed relative to its
      first body's position at the start of the step: a scene shifted by a
      power of two on a coarse grid gives bit-equal impacts (but for their
      points), velocities, spins and headings, and positions within a unit
      in the last place of the far coordinate; any other shift gives the
      same result to within the contact band, half a slop, and that
      rounding. Every pair is tested, which suits the tens of bodies a
      race has: a step runs at most `(max_impacts + 1) n (n - 1) / 2` times
      of impact and `max_separation_passes n (n - 1) / 2` manifolds for `n`
      bodies. A pair's answer (when it meets, where, and whether it
      approaches) depends on its two bodies alone, so after a step's first
      impact each answer is kept for as long as neither body has moved,
      turned or been bumped, to the bit, and read where searching again
      would give the same: the impacts of a pile-up that come at one
      instant search only the pairs of the two bodies just bumped (D-107).
      A step allocates for the bodies, the impacts and, once it has an
      impact, one answer a pair.
    - **Guaranteed and not.** Guaranteed: impacts in time order; a body
      with zero inverse mass moves only by its own velocity; and when the
      separation ends before its cap, no pair overlaps by more than
      rounding. Not guaranteed: stacking, joints or resting contact (a pair
      pressed together is bumped once a step and pushed apart when it
      sinks in), a pair the caps or a failed time of impact leave
      overlapping, and a body that starts a step more than half way
      through another: its manifold's normal then leads out the far side,
      so it is not approaching along it and is pushed out there.
21. **Moving colliders.** A game moves its colliders itself, each step,
    before it steps the bodies near them: it sets a collider's `position`
    and its `velocity`, in world units per second, so `velocity * dt` is
    what it moved this step. It updates a `ColliderSet` by the collider's
    own id (`insert`, which replaces a present id, `set_position`,
    `set_velocity` and `remove`, each returning whether the id was
    present; SGL hands out no handle), or rebuilds it from its own state;
    results never depend on the order of inserts, moves or removals (6). A
    velocity that is not finite moves nothing. Only `move_and_slide` reads
    a velocity: `slide`, `snap_to_ground`, `move_and_collide`, `cast`,
    `ray`, `overlaps`, `distance` and `find_ledge` take every collider
    where it stands.
    - **Carry.** A body whose `floor` names a collider that moves this step
      is first moved as it moved, by its `velocity * dt`, through
      everything but that collider, stopped a `skin` short of what blocks
      it as `move_and_collide` stops: a carry that would press the body
      into a wall, or through a shaft's rim beside the platform, stops
      there. The step reports `carried_by`. It finds the floor by its id,
      on the body's layers and not a sensor, the lowest in the fixed order
      where ids repeat, among the colliders whose box meets the body's box
      swept down where the ground probe looks (the snap distance, or the
      skin if that is longer) or, when none does there, as far again below
      as the body is tall: a platform that dropped away by its own motion
      this step is still found, so a descending lift keeps its rider. The
      first search is the ground probe's own query, so a world that
      answered the probe that left the body there answers it. When the
      floor is not there, nothing is carried. A one-way platform carries; a
      sensor never does. The carry comes before the body's own move, so the
      ground probe after it finds the platform where it moved to.
    - **Leaving.** A carried body that ends the step on no floor and
      touching no wall (it jumped, or walked off the platform's edge) has
      the platform's velocity added to its velocity, as Godot's
      `CharacterBody` does by default (`PLATFORM_ON_LEAVE_ADD_VELOCITY`).
      The game sees it in the state and keeps or clears it.
    - **Push and crushed.** A rigid solid collider that moved into a body is
      a solid the body is inside, and the push-out (17) frees it. When a
      collider the body is inside moved this step, the body is first
      pressed the way that collider moved: by as much of its motion as puts
      the body a `skin` clear of where it now is, read by sweeping the body
      back along that motion against it where it was, and no more than it
      moved; of several, the one that presses furthest. The press is swept
      through everything but those colliders and stops a `skin` short of
      what blocks it. When it leaves the body free, the push-out ends there
      (`pushed_out`, `pushed_by`). Otherwise the push-out's nearest free
      place is taken, never one against a moving collider's motion, so a
      body is never pushed back through the collider that pushes it. When
      none frees it, the body is held between a moving collider and
      something else: it stays where the press left it, inside nothing but
      the colliders that hold it, its velocity and floor as they were, and
      the step reports `crushed` and the collider in `pushed_by` and moves
      it no further. A collider that was already inside the body before it
      moved has no way it came in by: the push-out's nearest free place
      frees the body, or it is `crushed`. Guaranteed: a body free at the
      start of a step never ends it inside a rigid solid by more than
      rounding, unless the step reports `crushed`, and then only inside
      the moving colliders that hold it. Not guaranteed: a collider that
      moves further than the body's size in one step can pass through it.
    - **Soft contact.** A solid collider with `Push::Soft(limit)` never
      stops a body the mover steps: the sweeps of `slide`, `snap_to_ground`,
      `move_and_collide` and `move_and_slide` pass it, it is never a floor,
      and `find_ledge` does not count it. After its move, step-up and ledge
      guard, before the snap, a body overlapping soft colliders is
      displaced away from each along a plane: the normal and depth between
      their cores where the kernel knows one (19), otherwise the axis along
      which the boxes enclosing the two shapes overlap least, out of the
      side the collider is not on, ties going to the axis most along `up`,
      then y, x, z. A plane solve ported from Box2D v3.2.0's
      `b2SolvePlanes` (`PROVENANCE.md`) places the body: at most
      `MAX_PLANE_ITERATIONS` (20) passes over the planes in the fixed order,
      each plane's accumulated push held within `0..=limit`, aiming a
      `skin` clear of each and stopping when a pass pushes less than the
      skin in all. So each soft collider nudges a body by at most its limit
      a step, and two bodies that walk into each other faster than their
      limits pass through each other. The displacement is swept and stops
      a `skin` short of any rigid solid. When nothing moving pushed the body
      and the displacement moves it, `pushed_by` names, of the soft
      colliders that pushed, the one along whose normal the displacement
      applied to the body moves it furthest (the lowest in the fixed order
      of equals); when the soft pushes cancel, or a rigid solid blocks them,
      so the body does not move, it is `None`. Soft contact takes nothing
      from the
      velocity, as Box2D's soft planes do not clip it. `with_push` refuses
      a negative or non-finite limit, and the mover nudges nothing by one.
      A `push` is read only for a solid collider; `cast`, `ray`, `overlaps`
      and `distance` meet a soft one as any solid.
    - **Bodies against bodies** are the game's composition. It keeps the
      other bodies' shapes as colliders in a set (rigid to block, soft to
      nudge, with their velocities, so a body standing on another rides it)
      and steps its bodies in ascending id: each is stepped against the
      others as they stand at that moment, its own collider taken out of
      the set for its step and put back where it ended. SGL holds no body
      list and hides no order.
    - **Triggers.** `sensors_at(shape, position, world, mask)` lists the
      ids of the sensors the shape overlaps (touching is not overlap, 15),
      ascending, each once, as a `Vec`: a body may stand in any number of
      sensors, and a list never drops one. `sensor_events(before, after)`
      gives the ids entered and left between two such lists, each
      ascending, whatever the order or repeats of its inputs, as Box2D's
      sensor begin and end events. The game keeps the lists, so they roll
      back with the rest of its state.
    - **Not offered.** Rotating platforms (a turning platform neither turns
      nor swings its rider), conveyors that move a rider while standing
      still (a surface velocity), carrying by a wall the body leans on
      (Godot's `platform_wall_layers`), a mover that pushes the bodies it
      walks into (Box2D's `PushBodies`), and Box2D's `b2ClipVector`.
22. **Surfaces (3D).** Two worlds hold geometry a game gives once, from
    positions and indices it supplies (never GPU data), immutable once
    built: what a ray, a cast, an overlap or `ground_under` meets, and
    what a body walks on. `move_and_slide`, `slide`, `snap_to_ground` and
    `move_and_collide` meet each triangle as the solid convex collider it
    is offered as, through the kernel, and every step returns finite state,
    or is `Unanswered` and leaves the state as it was. A triangle has no
    inside, so a body overlapping one is pushed out to the nearer side,
    beneath the surface when its centre is below it; a mesh with a hole is
    a hole in the world.
    - **Edges (`TriangleSet`).** The set finds each triangle's neighbour
      along each edge: the triangle sharing both its corners to the bit,
      as a model's triangles sharing its vertices do. Seen from one side,
      an edge is the triangle's face when the neighbour carries the plane
      on within 5 degrees (a seam in a floor, terrain gently rolling), or
      bends toward that side (a valley: the crease at a wall's foot, seen
      from the floor); it is a ridge when the neighbour bends away beyond
      that (a ledge's top, a step's nose) and, from both sides, when it has
      no neighbour or more than one, or its neighbour folds back onto it.
      The reading is of directions alone: each vector is divided by its
      largest component before it is squared or dotted, so a mesh's seams
      are read the same at every size its triangles have area at.
      A mover's contact lies on the triangle's corners furthest along the
      kernel's normal (within a thousandth of its least altitude, so a
      sliver's corner off a ridge never reads as on it): three are the
      face, two an edge, one a corner, which is the face when both its edges
      are. A contact the kernel answered blind (no known way out: the body
      stays put) is left as it is. A contact on the face is taken with the face's own normal,
      toward the body, and blocks only motion into it by more than a
      hundred-thousandth of the motion's length (a slide turned along a
      floor it is a rounding step inside goes along it); one on a ridge
      stands as the kernel found it, as at a box's edge. So a body crosses
      a floor of many triangles of any shape, touching it or a rounding step
      inside it, as it crosses one face, and climbs a step's nose as it
      climbs a box's (Jolt's active edges; `Box3D`'s triangle edge flags).
      A `HeightField`'s triangles carry no edges: every contact stands as
      the kernel found it, and a body can catch on a seam between its
      cells. A ray and a cast meet triangles as before.
    - **Triangles as colliders.** Each triangle is offered to a query as a
      solid convex collider of its three corners on every layer
      (`Shape::Convex`), carrying the game's id, so it is met by the same
      pairs as any convex collider: exactly by a ray (15, Rays), through the
      kernel (19) by every other shape. Its position is
      the centre of the box enclosing it and its points its corners about
      that, in a fixed order (by coordinates), so a triangle wound either
      way or started from any corner is the same collider to the bit, and
      the collider's box is the triangle's. Triangles are two-sided. A ray
      or `ground_under` meets a triangle where it is, to rounding, with the
      triangle's own normal: coplanar neighbours give one normal across
      their seam, a ray on a seam meets one of them, and a ball cast meets
      a triangle within the kernel's band.
    - **`TriangleSet::new(positions, indices, ids)`** takes three indices a
      triangle and one id per triangle or one for all, and refuses
      (`SurfaceError`) a non-finite position, an index count that is not a
      multiple of three, an index naming no position, an id count that is
      neither, and more than `MAX_TRIANGLES` (2^20). A triangle with no area
      to `f32` (its edge cross product within `4ε` of the product of its
      edge lengths) or whose edges, or their products, overflow `f32` (no
      ray could cross it) is dropped and counted
      (`degenerate`), not refused. The set keeps its triangles in a fixed
      order (id, then corners) and builds a bounding-volume tree from it
      once (Box3D's median split, `PROVENANCE.md`), so neither the tree nor
      a result depends on the order the triangles were given in. Each
      triangle's box is grown by twice its rounding allowance, so the set
      offers every triangle whose box grown once meets a region (10). The
      build halves its runs once a path is 44 nodes deep, so no path is
      deeper than `MAX_TREE_DEPTH` (64), the walk's fixed stack. A region
      walks the nodes it meets; a motion walks the nodes, and each
      triangle's box, its swept box meets (bounds and the segment-box
      separating axes), so a long ray offers only what lies along it. One
      query is offered at most `MAX_QUERY_TRIANGLES` (4096) triangles,
      counting only triangles whose own box meets the region or the sweep,
      so the count depends on the geometry alone; past it, or for a region
      that is not finite, the query is `Unanswered`.
    - **`HeightField::new(heights, columns, rows, cell, origin, ids)`** is
      `columns` by `rows` samples (at least 2 x 2, at most
      `MAX_HEIGHT_SAMPLES`, 2^22) on the xz plane, y up: sample `(column,
      row)` is `heights[row * columns + column]` at `origin + (column *
      cell, height, row * cell)`. Each cell is two triangles, split from its
      `(column + 1, row)` corner to its `(column, row + 1)` corner (Box3D's
      and parry's split), with one id per cell (`row * (columns - 1) +
      column`) or one for all. It refuses non-finite numbers, a cell that is
      not positive, cells too small to tell apart at the origin, and a grid
      that reaches further along x and z together than `f32` holds
      (`|origin.x| + |origin.z| + (columns + rows) cell`, whose rounding a
      walk grows its region by: no query of such a field could be
      answered). It
      answers a region by cell lookup and a motion by the walk `CellWorld`
      makes (10), over its own cells only, with the region grown by the
      rounding of the grid's coordinates; at most `MAX_QUERY_CELLS` cells,
      past which the query is `Unanswered`. Outside the grid there is no
      ground. A cell triangle with no area to `f32` (a cliff far steeper
      than the cell is wide) is left out.
    - **`ground_under(point, max_height, depth, world, mask)`** is the
      highest surface on a masked layer straight down (`-y`, SGL3D's up
      being `+y`) through `point`, from `max_height` above it to `depth`
      below it: a `ray` from `point + max_height` down by `max_height +
      depth`, through any `World<Vec3>`, so a deck higher than `max_height`
      over a vehicle is not its floor. `Ground { height, normal, id }` is
      the y the ray stopped at, the contact normal (pointing up, whichever
      way a triangle is wound) and the collider's id; a surface the ray
      starts inside is passed. Its tolerance is the ray's (15, Rays): exact
      on boxes, ramps, balls, capsules and triangles (so on a height field
      too), the contact band on a 3D hull of four or more points. `None`
      when nothing is there or the inputs are not finite,
      negative or both zero.

## Acceptance

- The frozen fixtures in `tests/sgl-physics/tests/parity.rs`, seeded walks
  through a fixed 2D and a fixed 3D level hashed every step, with `slide`
  and with `move_and_slide` (steps, a guarded stretch, drop-through and a
  push-out), for a box body and for a round one (a ball in 2D, a capsule in
  3D, the levels gaining a ball, a capsule and a convex collider), produce
  identical values on native and `wasm32`.
- The property tests in `tests/sgl-physics/tests/properties.rs` hold: a move
  never ends inside a solid through any world; the same level as a slice, a
  set, a cell world or sets built in two orders, large colliders and motions
  ending exactly on their faces included, moves bit-equal; a long cast
  through a cell world matches the slice; a scene translated by 2^17 moves
  bit-equal; a cast from exactly on a face meets it; among boxes, a 3D move
  with no z motion matches the 2D move bit for bit.
- The set's tests in `src/collider_set.rs` hold: a ray along a lattice's
  diagonal is offered exactly the boxes in the cells its steps meet, worked
  by hand in 2D and 3D; seeded sweeps through dense lattices, at the origin
  and 2^14 units out, are offered every collider they meet, each once, and
  none further than two cells from the sweep, by a slab test in `f64`; a
  step's end that `f32` rounds across a cell's corner loses nothing; long
  casts and ray spans through a set, scanned or walked, with an oversized
  collider, match the slice to the bit; a move within its cells rewrites
  no bucket, and a set moved by id 2000 times offers what one rebuilt
  does; a sweep longer than any walk is answered by scanning.
- The round-body tests in `tests/sgl-physics/tests/round.rs` hold: every
  new pair, in each dimension, meets where hand-worked geometry puts it
  within the contact band (a ray, exactly), and the mover rests within its
  stated gap;
  `overlaps` and `distance` read the shapes themselves; random balls and
  capsules never end inside a box, slab, ramp, ball, capsule or convex
  collider, by the shapes' own definitions sampled, and move bit-equal
  through a slice, a set and a cell world; a ball crosses flush tiles and
  voxel seams as it crosses one long box, and goes around an outside
  corner keeping its speed; a ball lands on a one-way platform's edges and
  rises through it; a capsule walker lands, crosses ramps at its
  flat-ground speed, climbs a step, stops at a guarded ledge and is pushed
  out of a crate; beams and swept balls stop at the first thing on their
  layers; a projectile stepped to each hit never passes a wall; a ball or
  a capsule inside the contact band of a floor, a ramp or a wall is moved
  by its motion's part along the face, worked in `f64`, walks a ramp at
  its speed, and meets the face at once exactly when its motion goes into
  it by the stated share or by the gap.
- The kernel answers alike at any size, in each dimension
  (`src/convex/d2/tests.rs`, `src/convex/d3/tests.rs`):
  seeded pairs of balls, capsules and turned boxes, near, overlapping and
  far apart, give the same distance, cast and search, and in 2D the same
  time of impact while they turn, to the bit at powers
  of two from `2^-90` to `2^90`; triangles are as far apart, and a ball
  cast at one stops at its target, as their definitions worked in `f64`
  say, to within four units in the last place of the largest coordinate,
  at sizes from `1e-30` to `1e30`; a grain beside the corner of a box a
  million times its size, and in 2D a point beside a side of a triangle a
  billionth of its length, is measured to the rounding of its own size; in
  2D two balls and a turning box are timed where geometry worked by hand
  puts them at those sizes. A
  ball over a mesh's crease (`tests/sgl-physics/tests/audit_surfaces.rs`)
  and one over a polygon's corner
  (`tests/sgl-physics/tests/audit_round.rs`) are
  measured, cast and moved as the geometry in `f64` and the slop and skin
  of 19 say, at every power of ten from `1e-12` to `1e10`; at those sizes
  planar bodies first touch within the band of 20
  (`tests/sgl-physics/tests/planar.rs`), and a polygon is accepted or
  refused alike from `1e-30` to `1e30`.
- The kernel agrees with a second engine, parry, over thousands of seeded
  pairs in each dimension, and rays against balls, capsules, boxes,
  polygons and triangles meet them where parry's ray casts do, to
  rounding beyond parry's own precision
  (`tests/sgl-physics/tests/oracle_parry.rs`, native only), and so do the
  planar time of impact, against parry's nonlinear one over turning
  motions, and manifold, against its contact
  (`tests/sgl-physics/tests/oracle_parry_planar.rs`).
- Rays against a ball, a capsule, a polygon and a triangle meet them where
  hand-worked closed forms do, grazes, starts on the surface and starts
  inside included, and a ray starting on any of them at a seeded point
  moving in meets it at once (`src/sweep/ray.rs`).
- The span tests in `src/span.rs` hold: a ray lying in a box's face, along
  its edge and through its corner, in a ramp's slope, tangent to a ball
  and to a capsule's side, along a capsule's side and a polygon's edge,
  and starting inside each, has the span hand-worked geometry gives it,
  and one just beside each has none; the points of 500 seeded rays that
  lie inside a box, a ramp, a ball, a capsule and a polygon, by the
  shapes' own definitions sampled, are in their spans and those outside
  are not; spans are listed nearest first, then by id, once each, sensors
  included, by the mask; a ray lying between two layers of voxels is over
  both through a slice, a set and a cell world alike.
- The planar tests in `tests/sgl-physics/tests/planar.rs` hold: times of
  impact worked by hand (head-on, glancing, a corner to a face, a miss,
  touching and overlapping, a bar that reaches a box only by turning, a
  contact that begins and ends within the step); manifolds worked by hand,
  and random overlapping pairs separated by their depth along their
  normal, by a separating-axis test written for the test; the bump against
  the physical laws; `advance` in time order, unmoved by a shuffled slice,
  far from the origin as near it, replayed bit-equal through postcard,
  never moving a body with zero inverse mass, and ending a pile-up of ten
  apart within its caps; and the vehicle scenarios of #924 (cars that meet
  only because one spins, a car scraping a wall, a bridge over a road).
  The parity fixtures include a seeded planar pile-up.
- A body state serialised with postcard and restored continues bit-equal to
  one that was not, and a `MoverState` restored and replayed through the
  same inputs is bit-equal to the forward run
  (`tests/sgl-physics/tests/state.rs`).
- The ramp tests in `tests/sgl-physics/tests/ramps.rs` hold: hand-worked
  sweeps against a 2D ramp and each kind of 3D ramp; a move never ends
  inside a cut box, by the box's own definition sampled; walking over ramps
  covers the same distance per step as flat ground and stays grounded down
  them; a ramp too steep to stand on holds a body still at its foot and
  gives a level push no height; a body in the
  crease of a ramp and a wall penetrates neither, and one wedged in a crease
  follows it; ramps mirror across each axis and between y-up and y-down;
  and a cell world of ramps moves bit-equal to the slice.
- The moving-collider requirements hold in 2D and 3D
  (`tests/sgl-physics/tests/moving.rs`): a rider keeps its place on a
  platform moving every way and leaves it only by walking or jumping, with
  the platform's velocity; a collider moved into a body pushes it clear the
  way it moved, and one that would crush it against a wall reports
  `crushed` and never leaves it in the wall; rigid bodies block each other
  and soft ones nudge each other by no more than the limit and separate
  when released; random worlds of moving colliders never leave a body
  inside a rigid solid unless `crushed`; a set kept and updated by id and
  one rebuilt shuffled step bit-equal; a restored scene replays bit-equal;
  and the game scenarios of a lift, a shaft's rim, a crusher, a door, a
  soft crowd, two boats and a pickup hold
  (`tests/sgl-physics/tests/scenarios_moving.rs`). The parity fixtures
  include a seeded walk among a lift, a door, soft bodies and a sensor.
- The step-up and ground-snap tests in
  `tests/sgl-physics/tests/step_up.rs` and `src/slide.rs` hold: a wall, a
  pillar or a steep slope is walked along as with no step height; a round
  body climbs a step met at any angle by the stated move; a box reports
  one step for each stair it climbs, at any speed, heading and start, and
  one creeping at a riser by less than a skin, or than `block_epsilon`, a
  step climbs it once; a ball resting
  beside a step's nose, or held at one within the snap distance of the
  ground, and a box resting at the foot of a steep slope stand on the
  ground without moving, and a body over a steep slope does not, however
  long the probe; capsules walking up low stairs, down a ramp into a
  low step and into the foot of a steep slope have a floor after every
  step, and every walk up low stairs reaches the landing; and a capsule
  left inside the contact band of a step's nose is turned along it by a
  slide, passed by `move_and_collide` along it, and walks on.
- The mover's requirements hold in 2D and 3D
  (`tests/sgl-physics/tests/mover.rs`), and so do the game scenarios of a
  voxel walker through a `CellWorld`, on ramps included, and a 2D platformer
  (`tests/sgl-physics/tests/scenarios.rs`).
- The surface tests in `tests/sgl-physics/tests/surfaces.rs` hold: rays
  and `ground_under` against a triangle box and ramp agree with the box and
  cut-box colliders to rounding, and ball casts within the band; under a
  bridge the ground is the road and on it the bridge; over a seam one
  answer in any order; height fields of a plane and a ridge give the
  analytic height and normal; under two 20 m triangles the ground is the
  plane's height to rounding with one normal across their seam, a kart's
  wheels rolling across a seam never jump, and a ray onto a seam never
  falls between its triangles;
  shuffled and rewound triangles, and a scene moved by 2^17, change no bit;
  each world answers as a slice of its own triangles and offers what lies
  within a triangle's rounding allowance; a long ray visits only what lies
  along it and a query over a cap is `Unanswered`; a kart's wheels, a chase
  camera and a line of sight get their answers. Rays agree with parry's
  `TriMesh` to rounding (against a height field, with a `TriMesh` of
  parry's own triangles of it, as parry's `HeightField` ray cast misses
  some rays its triangles meet) and ball casts with its `TriMesh` and
  `HeightField` within the band
  (`tests/sgl-physics/tests/oracle_parry_surfaces.rs`, native only), and a
  drive across surfaces joins the cross-target fixtures.
- Surfaces beside moving colliders and sensors hold
  (`tests/sgl-physics/tests/surfaces_moving.rs`): `ground_under` over
  terrain and a lift moved by id is the higher of the two within reach,
  wherever the lift is heading; a ray through triangles and a set meets
  the nearer, a moved door or a round one included, in either pair order;
  a triangle is never a trigger and a sensor beside a surface is still
  one, and `overlaps` and `distance` read the triangles a world offers;
  and the mover over triangles and terrain, from starts on, inside and
  under the surface and at a thousand units a second, returns finite
  state from every step.
