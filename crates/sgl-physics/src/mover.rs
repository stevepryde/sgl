//! The character step: Godot's `move_and_slide` over a plain state the game
//! owns, with a step-up, a ledge guard, one-way drop-through and push-out,
//! built on [`slide`](crate::slide) and [`snap_to_ground`].

use sgl_core::{CanonicalWrite, StateHasher};

use crate::config::MoverConfig;
use crate::contacts::Contacts;
use crate::plane::{self, Plane};
use crate::query::{Rule, first_contact, overlaps, pad, reaches};
use crate::shape::{ALL_LAYERS, Collider, ColliderKind, Shape};
use crate::slide::{Faces, back_off, clip_velocity, ground, lands, slide_faces};
use crate::space::{self, Vector};
use crate::sweep::{self, Tolerance};
use crate::world::{Unanswered, World};

/// Most distances along each axis the push-out tries, the nearest first, so
/// it tests at most `MAX_PUSH_OUT_PLANES` to the power of the number of axes
/// places (64 in 2D, 512 in 3D), and one more along each ramp's normal.
/// Eight covers both faces of three colliders within the body's reach on
/// one axis, a ramp's plane, and staying put.
pub const MAX_PUSH_OUT_PLANES: usize = 8;

/// How many times the ledge guard halves the stretch in which a body's
/// support ends: it then stops within `1/65536` of the motion along that
/// axis of the last supported point.
pub const LEDGE_SEARCH_STEPS: u32 = 16;

/// What a walking, flying or swimming body keeps between steps: plain data
/// the game owns, sends and restores.
///
/// The game sets `velocity` (gravity, jumping, speeds, flying and water are
/// its own); [`move_and_slide`] moves `position`, removes the part of
/// `velocity` that points into what it touched, and sets `floor`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MoverState<V> {
    /// The body's centre, in world units.
    pub position: V,
    /// World units per second.
    pub velocity: V,
    /// What the body stands on after the last step, or `None` when it is not
    /// on the ground.
    pub floor: Option<Floor<V>>,
}

impl<V: Vector> MoverState<V> {
    /// The largest postcard encoding: two vectors, an option tag and a
    /// [`Floor`] (47 bytes in 3D, 35 in 2D).
    pub const MAX_POSTCARD_BYTES: usize =
        2 * space::postcard_bytes::<V>() + 1 + Floor::<V>::MAX_POSTCARD_BYTES;
}

impl<V: Vector> CanonicalWrite for MoverState<V> {
    /// `position`'s and `velocity`'s bits in axis order, then a bool tag for
    /// `floor` followed, when present, by the floor.
    fn canonical_write(&self, out: &mut StateHasher) {
        space::write(out, self.position);
        space::write(out, self.velocity);
        out.bool(self.floor.is_some());
        if let Some(floor) = &self.floor {
            floor.canonical_write(out);
        }
    }
}

/// The floor a body stands on.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Floor<V> {
    /// Unit normal of the floor face, pointing toward the body.
    pub normal: V,
    /// The id of the floor's collider.
    pub id: u64,
}

impl<V: Vector> Floor<V> {
    /// The largest postcard encoding: the normal and a `u64` varint (22
    /// bytes in 3D, 18 in 2D).
    pub const MAX_POSTCARD_BYTES: usize = space::postcard_bytes::<V>() + 10;
}

impl<V: Vector> CanonicalWrite for Floor<V> {
    /// The normal's bits in axis order, then `id`.
    fn canonical_write(&self, out: &mut StateHasher) {
        space::write(out, self.normal);
        out.u64(self.id);
    }
}

/// How one [`move_and_slide`] step treats the world, chosen per call
/// because it changes with the body's state (crouching, a held key).
///
/// The default climbs nothing, guards no ledge, lands on one-way platforms
/// and meets every layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoverOptions {
    /// Tallest step a walking body climbs without a jump, in world units.
    /// `0` climbs nothing.
    pub step_height: f32,
    /// Keeps a walking body from leaving a floor that drops further than
    /// this, in world units: it stops over the edge, the way a crouching
    /// player does. A drop within the snap distance is never a ledge, so a
    /// guarded body still walks down ramps. `None` guards nothing.
    pub ledge_drop: Option<f32>,
    /// Passes through one-way platforms for this step: how a body drops
    /// through the platform it stands on.
    pub drop_through: bool,
    /// The layers the body collides with ([`ALL_LAYERS`] for every one).
    pub mask: u32,
}

impl Default for MoverOptions {
    fn default() -> Self {
        Self {
            step_height: 0.0,
            ledge_drop: None,
            drop_through: false,
            mask: ALL_LAYERS,
        }
    }
}

impl MoverOptions {
    /// Panics on a negative or non-finite length: an authoring error, as in
    /// [`MoverConfig::new`].
    fn validate(&self) {
        let lengths = [
            ("step height", self.step_height),
            ("ledge drop", self.ledge_drop.unwrap_or(0.0)),
        ];
        for (name, value) in lengths {
            assert!(
                value.is_finite() && value >= 0.0,
                "MoverOptions: {name} must be finite and non-negative, got {value}"
            );
        }
    }
}

/// One fixed step of a character: Godot's `move_and_slide`. Moves `state`'s
/// body by `velocity * dt`, sliding along what it meets, then removes from
/// `velocity` the part that points into what it touched and sets `floor`.
/// Returns what the step ran into.
///
/// Moving colliders (a lift, a door, another body) are the game's: it moves
/// them, setting each one's `position` and `velocity` (in world units per
/// second, over this `dt`), before it steps the bodies near them. A body is
/// stepped against them as they stand then.
///
/// In order:
///
/// 1. **Carry.** A body whose `floor` names a collider that moves this step
///    (found by its id under the body, where the ground probe looks or as
///    far again below as the body is tall) is first moved as that collider
///    moved, `velocity * dt`, until
///    anything else blocks it, stopping a `skin` short as
///    [`move_and_collide`](crate::move_and_collide) does (`carried_by`). A
///    sensor never carries; a one-way platform does.
/// 2. **Push-out.** A body inside a rigid solid collider is moved out and
///    the step goes on from there (`pushed_out`). When a collider that
///    moved this step is inside it, the body is first pressed the way that
///    collider moved, until it is a `skin` clear of it, swept so it enters
///    nothing else (`pushed_by`). Otherwise, or when that leaves it inside
///    something, it is moved the shortest way out, at most its own size
///    along each axis (its full extent on that axis), never against a
///    moving collider's motion. One that cannot be freed so stays where it
///    is, its velocity and floor untouched: `crushed` when a moving collider
///    holds it (it is left pressed as far as it went, inside nothing but
///    that collider), and `stuck` otherwise. What to do then is the game's.
///    One-way platforms, soft colliders and sensors never push. The search
///    tries at most [`MAX_PUSH_OUT_PLANES`] distances per axis, the nearest
///    (staying put among them, and of two equally near the negative one),
///    one of which may follow a ramp's plane, and a move along each ramp's
///    normal. Of two equally short ways out, the one most along `up` wins,
///    then the lowest component by component.
/// 3. **Move** with [`slide`](crate::slide), by `velocity * dt`. A walking
///    body is one on a floor at the start of the step and not rising. Soft
///    colliders ([`Push::Soft`](crate::Push::Soft)) never stop it.
/// 4. **Step-up.** When a walking body is stopped by a wall and `step_height` is not zero,
///    it lifts by up to `step_height` (a ceiling shortens the lift), makes
///    the same move across `up`, and settles back down by the lift plus
///    the snap distance. The climb is kept (`stepped`) only if it ends on
///    a floor and gains more than `block_epsilon` and `skin * 65 / 64`
///    (two skins for a ball or a capsule) of distance along the requested
///    direction across `up` over the plain move: more than the gap the
///    plain move keeps from the step's face, where a lifted move that ends
///    short of the face sets the body down again. A body it sets down
///    there, or a ball or a capsule it leaves on the step's edge with its
///    rounded bottom too far back to stand on it, then moves on straight
///    across the face (by two skins, and for a round body what brings the
///    edge under it) and settles again; that move has no part along a
///    wall, so a wall, a pillar or a slope it slides along is walked as
///    with no step height. So `stepped` is set once for each step climbed,
///    on the step that carries the body past its face.
/// 5. **Ledge guard.** When `ledge_drop` is set and a walking body's move
///    ends where no floor lies within `ledge_drop` below it (or within the
///    snap distance, if that is further: a drop the snap follows, such as
///    the ground falling away under a body walking down a ramp, is not a
///    ledge), the move is
///    made again across `up` one world axis at a time, each stopping at the
///    last point where a floor still does (`ledge_guarded`). The body may
///    overhang until its trailing edge reaches the edge, and motion along
///    the edge is kept. The search halves [`LEDGE_SEARCH_STEPS`] times.
/// 6. **Soft contact.** A body overlapping soft colliders is nudged away
///    from each along the way out of it, by at most that collider's limit
///    in all, to a `skin` clear when the limits allow, by `Box2D`'s plane
///    solver; the nudge is swept so it enters no rigid solid (`pushed_by`,
///    when nothing moving pushed it and the nudge moves it, names the soft
///    collider along whose push it moved furthest). Soft contact takes
///    nothing from the velocity.
/// 7. **Snap.** A walking body is snapped to the ground where it ends
///    ([`snap_to_ground`](crate::snap_to_ground)), so it follows seams and
///    small steps down. One that ends beside a face it cannot stand on (the
///    foot of a steep slope, the nose of a step lower than a round bottom's
///    centre) keeps the floor under it, and meets that face as a wall on
///    its next step.
/// 8. **Velocity.** Every face the step met, in the order met, removes the
///    part of `velocity` that points into it, by the rules
///    [`slide`](crate::slide) applies to the motion it has left: a floor removes the part against
///    `up` (a landing zeroes the fall, and a body standing on a ramp does
///    not slide down it); a wall or a ceiling projects it onto the face (a
///    slide keeps the part along the wall, a head-bump zeroes the rise); a
///    slope too steep to stand on does too, gaining no height, and a fall
///    pushed into it slides down it, building speed step to step, unless
///    the step met a floor, which takes the fall; and a later
///    face never turns it back into an earlier one, so in a corner or a
///    wedge it follows the crease or stops. A carried body that ends the
///    step on no floor and touching no wall (it jumped, or walked off its
///    platform) keeps the platform's velocity: it is added, as Godot's
///    `CharacterBody` adds it by default.
/// 9. **Floor.** A walking body's `floor` is the one the snap found under
///    it where it ends, or `None` when it has walked off its floor; any
///    other body's is the last floor it met, so a landing sets it.
///
/// `drop_through` passes every one-way platform for the step, landing and
/// snapping included. `Contacts::effective` is the whole step's
/// translation, push-out and snap included.
///
/// `dt` is the game's fixed step. A negative or non-finite `dt`, a position,
/// velocity or body size that is not finite, or a step that would carry the
/// body where `f32` cannot hold its position (a finite position and motion
/// whose sum is not finite), changes nothing and reports no contact.
///
/// The step keeps what it applies as a translation from where the body
/// started: each stage starts from the translation so far, and
/// `Contacts::effective` and the blocked flags read it, so they do not
/// depend on how far the body is from the world's origin. The position
/// written back is the start plus that translation.
///
/// [`Unanswered`] when the world will not walk a query's region: the state
/// is then left exactly as it was. Nothing is cached between calls, so the
/// same state and arguments give the same result.
///
/// # Panics
/// If `options.step_height` or `options.ledge_drop` is negative or not
/// finite.
pub fn move_and_slide<V: Vector, W: World<V> + ?Sized>(
    state: &mut MoverState<V>,
    body: &Shape<V>,
    dt: f32,
    world: &W,
    config: &MoverConfig<V>,
    options: &MoverOptions,
) -> Result<Contacts<V>, Unanswered> {
    options.validate();
    if !(dt.is_finite() && dt >= 0.0) {
        return Ok(Contacts::asked(V::ZERO));
    }
    let mover = Mover {
        body,
        world: Passable {
            world,
            drop_through: options.drop_through,
            skip: &[],
        },
        config,
        mask: options.mask,
    };
    match mover.step(*state, dt, options) {
        Ok((next, contacts)) => {
            *state = next;
            Ok(contacts)
        }
        Err(Halt::Unanswered) => Err(Unanswered),
        Err(Halt::Unsound) => Ok(Contacts::asked(state.velocity * dt)),
    }
}

/// Why a step stopped before its end, leaving the state as it was.
enum Halt {
    /// A query was [`Unanswered`].
    Unanswered,
    /// The body's place, size or motion is not finite, or a stage would
    /// carry it where `f32` cannot hold its position.
    Unsound,
}

impl From<Unanswered> for Halt {
    fn from(_: Unanswered) -> Self {
        Self::Unanswered
    }
}

/// The world as one step sees it: without its one-way platforms when the
/// body drops through them, and without the colliders in `skip` (a carried
/// body's platform, or the pushers a pressed body is inside, which move
/// with it).
struct Passable<'a, V: Vector, W: ?Sized> {
    world: &'a W,
    drop_through: bool,
    skip: &'a [Collider<V>],
}

impl<V: Vector, W: ?Sized> Passable<'_, V, W> {
    fn passes(&self, collider: &Collider<V>) -> bool {
        let dropped = self.drop_through && collider.kind == ColliderKind::OneWay;
        !dropped && !self.skip.iter().any(|skip| skip.order(collider).is_eq())
    }
}

impl<V: Vector, W: World<V> + ?Sized> World<V> for Passable<'_, V, W> {
    fn colliders_near(
        &self,
        min: V,
        max: V,
        visit: &mut dyn FnMut(&Collider<V>),
    ) -> Result<(), Unanswered> {
        self.world.colliders_near(min, max, &mut |collider| {
            if self.passes(collider) {
                visit(collider);
            }
        })
    }

    fn colliders_along(
        &self,
        min: V,
        max: V,
        motion: V,
        visit: &mut dyn FnMut(&Collider<V>),
    ) -> Result<(), Unanswered> {
        self.world
            .colliders_along(min, max, motion, &mut |collider| {
                if self.passes(collider) {
                    visit(collider);
                }
            })
    }
}

/// Where a push-out leaves the body.
enum Escape<V> {
    /// It is inside nothing solid.
    Free,
    /// It is out, after this translation, pushed by the moving collider
    /// with this id or by none.
    Moved { by: V, pusher: Option<u64> },
    /// Nothing within its own size frees it, and nothing moved into it.
    Stuck,
    /// A moving collider holds it against something else: pressed by this
    /// translation, as far as it goes, and still inside the collider with
    /// this id.
    Crushed { by: V, pusher: u64 },
}

/// A press along a pusher's motion: how far it moved the body, whether that
/// left the body free, and the pusher.
struct Pressed<V> {
    by: V,
    free: bool,
    pusher: u64,
}

/// A step that stops at its push-out (`stuck` or `crushed`): the body at
/// `at` from where it started, its velocity and floor as they were.
fn halted<V: Vector>(
    state: MoverState<V>,
    at: V,
    mut contacts: Contacts<V>,
    config: &MoverConfig<V>,
) -> Result<(MoverState<V>, Contacts<V>), Halt> {
    contacts.applied(at, config);
    let mut next = state;
    if at != V::ZERO {
        next.position = state.position + at;
        if !space::is_finite(next.position) {
            return Err(Halt::Unsound);
        }
    }
    Ok((next, contacts))
}

/// One body, world and configuration for the length of a step.
struct Mover<'a, V: Vector, W: ?Sized> {
    body: &'a Shape<V>,
    world: Passable<'a, V, W>,
    config: &'a MoverConfig<V>,
    mask: u32,
}

impl<V: Vector, W: World<V> + ?Sized> Mover<'_, V, W> {
    fn step(
        &self,
        state: MoverState<V>,
        dt: f32,
        options: &MoverOptions,
    ) -> Result<(MoverState<V>, Contacts<V>), Halt> {
        let config = self.config;
        let up = config.up();
        let delta = state.velocity * dt;
        let mut contacts = Contacts::asked(delta);
        let start = state.position;
        if !(space::is_finite(delta)
            && space::is_finite(start)
            && space::is_finite(self.body.half_extents()))
        {
            return Err(Halt::Unsound);
        }
        // Every stage below works in translations from `start`: `at` is
        // where the body is now, relative to it.
        let mut at = V::ZERO;
        let platform = match state.floor {
            Some(floor) => self.platform(start, floor.id, dt)?,
            None => None,
        };
        if let Some(platform) = &platform {
            at = self.carry(start, platform, dt)?;
            contacts.carried_by = Some(platform.id);
        }
        let carried = platform.is_some();
        let place = if carried { start + at } else { start };
        match self.push_out(start, at, place, dt)? {
            Escape::Free => {}
            Escape::Moved { by, pusher } => {
                at = if carried { at + by } else { by };
                contacts.pushed_out = true;
                contacts.pushed_by = pusher;
            }
            Escape::Stuck => {
                contacts.stuck = true;
                return halted(state, at, contacts, config);
            }
            Escape::Crushed { by, pusher } => {
                contacts.crushed = true;
                contacts.pushed_by = Some(pusher);
                return halted(state, at + by, contacts, config);
            }
        }

        let walking = state.floor.is_some() && space::dot(state.velocity, up) <= 0.0;
        let (moved, mut path) = self.slide(start, at, delta)?;
        let mut end = at + moved;
        if walking
            && options.step_height > 0.0
            && path.contacts.wall
            && let Some((stepped, climb)) =
                self.step_up(start, at, delta, (end, &path), options.step_height)?
        {
            (end, path) = (stepped, climb);
            contacts.stepped = true;
        }
        if let Some(drop) = options.ledge_drop {
            let depth = space::max(drop, config.snap_distance()) + config.skin();
            if walking && !self.floor_within(start, end, depth)? {
                let (guarded, along, shortened) = self.guarded(start, at, delta, depth)?;
                (end, path) = (guarded, along);
                contacts.ledge_guarded = shortened;
            }
        }
        contacts.absorb(&path.contacts);
        at = end;
        let (nudge, nudged_by) = self.soft(start, at)?;
        if nudge != V::ZERO {
            at = at + nudge;
            contacts.pushed_by = contacts.pushed_by.or(nudged_by);
        }
        // A walking body stands on what lies under it where it ends, not on
        // what it touched on the way; one that is not walking lands on the
        // last floor it met.
        let floor = if walking {
            let (snapped, ground) = self.ground(start, at, config)?;
            at = at + snapped;
            contacts.absorb(&ground);
            if ground.floor {
                path.faces.push(ground.last_floor_normal);
            }
            floor_of(&ground)
        } else {
            floor_of(&path.contacts)
        };

        let position = start + at;
        if !space::is_finite(position) {
            return Err(Halt::Unsound);
        }
        contacts.applied(at, config);
        let mut velocity = clip_velocity(state.velocity, path.faces.as_slice(), config);
        // A body that leaves a moving platform, by a jump or a walk off its
        // edge, keeps the platform's velocity, as Godot's `CharacterBody`
        // does by default.
        if let Some(platform) = &platform
            && floor.is_none()
            && !contacts.wall
        {
            velocity = velocity + platform.velocity;
        }
        let next = MoverState {
            position,
            velocity,
            floor,
        };
        Ok((next, contacts))
    }

    /// The moving collider the body stands on at `start`: the one with
    /// `id`, on its layers and not a sensor, whose box meets the body's box
    /// swept down where the ground probe looks (the snap distance, or the
    /// skin if that is longer) or, when none does, as far again below as
    /// the body is tall (a platform that dropped away by its own motion),
    /// the lowest in the fixed order where ids repeat; `None` when there is
    /// none or it does not move in `dt`. The first search is the ground
    /// probe's own query, so a world that answered the probe that left the
    /// body here answers it.
    fn platform(&self, start: V, id: u64, dt: f32) -> Result<Option<Collider<V>>, Unanswered> {
        let config = self.config;
        let up = config.up();
        let near = space::max(config.snap_distance(), config.skin());
        let mut found = self.floor_by_id(start, id, -up * near)?;
        if found.is_none() {
            let tall = 2.0 * space::reach(self.body.half_extents(), up);
            found = self.floor_by_id(start, id, -up * (near + tall))?;
        }
        Ok(found.filter(|platform| platform.motion(dt) != V::ZERO))
    }

    /// The collider with `id` that could carry the body at `start`, whose
    /// box, grown by its rounding allowance, meets the body's box swept by
    /// `sweep`: a test every world's offer covers, so the answer never
    /// depends on the world.
    fn floor_by_id(&self, start: V, id: u64, sweep: V) -> Result<Option<Collider<V>>, Unanswered> {
        let half = self.body.half_extents();
        let (min, max) = (start - half, start + half);
        let grow = pad(
            space::min_each(min, min + sweep),
            space::max_each(max, max + sweep),
        );
        let (lo, hi) = (min - grow * 0.5, max + grow * 0.5);
        let mut found: Option<Collider<V>> = None;
        self.world
            .colliders_along(min - grow, max + grow, sweep, &mut |collider| {
                if collider.id == id
                    && collider.kind.blocks()
                    && collider.layers & self.mask != 0
                    && collider.occupies()
                    && reaches(lo, hi, sweep, collider)
                    && found.is_none_or(|found| collider.order(&found).is_lt())
                {
                    found = Some(*collider);
                }
            })?;
        Ok(found)
    }

    /// The carry: the body at `start` moved as `platform` moved in `dt`,
    /// until the first collider other than the platform blocks it, a `skin`
    /// short of it along its path, as [`move_and_collide`](crate::move_and_collide)
    /// stops. The translation, relative to `start`.
    fn carry(&self, start: V, platform: &Collider<V>, dt: f32) -> Result<V, Halt> {
        let motion = platform.motion(dt);
        self.press_along(start, V::ZERO, motion, core::slice::from_ref(platform))
    }

    /// The body at `start + at` moved by `motion` through the world without
    /// `skip`, stopped a `skin` short of the first collider that blocks it
    /// along its path: the translation it makes.
    fn press_along(&self, start: V, at: V, motion: V, skip: &[Collider<V>]) -> Result<V, Halt> {
        if !lands(self.body, start, at, motion) {
            return Err(Halt::Unsound);
        }
        let world = Passable { skip, ..self.world };
        let rule = Rule::Move(self.config);
        let hit = first_contact(self.body, start, at, motion, &world, self.mask, rule)?;
        Ok(hit.map_or(motion, |hit| back_off(motion, &hit, self.config.skin())))
    }

    /// Soft contact: the body at `start + at` nudged away from every soft
    /// collider it overlaps, along the plane [`sweep::way_apart`] gives,
    /// each by at most its limit, by `Box2D`'s plane solver to a `skin` clear,
    /// then swept so it enters no solid. The translation and, of the soft
    /// colliders that pushed, the one along whose normal the translation
    /// moves the body furthest (the lowest in the fixed order of equals).
    fn soft(&self, start: V, at: V) -> Result<(V, Option<u64>), Halt> {
        let near = overlaps(self.body, start + at, &self.world, self.mask)?;
        let order = self.config.tie_order();
        let mut planes = Vec::new();
        let mut ids = Vec::new();
        for collider in &near {
            let Some(limit) = collider.soft() else {
                continue;
            };
            if !(limit > 0.0 && limit.is_finite()) {
                continue;
            }
            let rel = (collider.position - start) - at;
            let cut = collider.cut.as_ref();
            if let Some((normal, offset)) =
                sweep::way_apart(self.body, &collider.shape, cut, rel, order)
            {
                planes.push(Plane {
                    normal,
                    offset,
                    limit,
                    push: 0.0,
                });
                ids.push(collider.id);
            }
        }
        if planes.is_empty() {
            return Ok((V::ZERO, None));
        }
        let nudge = plane::solve(V::ZERO, &mut planes, self.config.skin());
        if nudge == V::ZERO {
            return Ok((V::ZERO, None));
        }
        let moved = self.press_along(start, at, nudge, &[])?;
        // The one whose push the body moved furthest along.
        let mut furthest: Option<(f32, u64)> = None;
        for (plane, &id) in planes.iter().zip(&ids) {
            let along = space::dot(moved, plane.normal);
            if plane.push > 0.0 && furthest.is_none_or(|(most, _)| along > most) {
                furthest = Some((along, id));
            }
        }
        Ok((moved, furthest.map(|(_, id)| id)))
    }

    /// [`slide`](crate::slide) of the body at `start + at` by `delta`.
    fn slide(&self, start: V, at: V, delta: V) -> Result<(V, Path<V>), Halt> {
        let world = &self.world;
        let (body, mask, config) = (self.body, self.mask, self.config);
        match slide_faces(body, start, at, delta, world, mask, config)? {
            Some((moved, contacts, faces)) => Ok((moved, Path { contacts, faces })),
            None => Err(Halt::Unsound),
        }
    }

    /// [`snap_to_ground`](crate::snap_to_ground) of the body at
    /// `start + at`, probing as `config` says.
    fn ground(&self, start: V, at: V, config: &MoverConfig<V>) -> Result<(V, Contacts<V>), Halt> {
        ground(self.body, start, at, &self.world, self.mask, config)?.ok_or(Halt::Unsound)
    }

    /// Whether a floor lies within `depth` below the body at `start + at`,
    /// as the ground snap finds one.
    fn floor_within(&self, start: V, at: V, depth: f32) -> Result<bool, Halt> {
        let probe = self.config.with_snap_distance(depth);
        let (_, ground) = self.ground(start, at, &probe)?;
        Ok(ground.floor)
    }

    /// The step-up from `start + at`: lift, the requested move across `up`,
    /// settle. A body whose settle leaves it no step (it came down in the
    /// gap the plain move keeps, or on an edge it slid back off) moves on
    /// across what stands in its way ([`Self::onward`]) and settles again
    /// (five slides, four of them in the path it keeps:
    /// `MAX_STAGE_SLIDES`). The end, relative to `start`, and its contacts
    /// when it lands on a floor further across `up` than the plain move,
    /// which ended at `plain` having met `met`.
    fn step_up(
        &self,
        start: V,
        at: V,
        delta: V,
        (plain, met): (V, &Path<V>),
        height: f32,
    ) -> Result<Option<(V, Path<V>)>, Halt> {
        let up = self.config.up();
        let across = space::reject(delta, up);
        let length = space::dot(across, across).sqrt();
        if length <= 0.0 {
            return Ok(None);
        }
        // The distance gained along the requested direction over the plain
        // move.
        let gain =
            |end: V| (space::dot(end - at, across) - space::dot(plain - at, across)) / length;
        let least = self.config.block_epsilon();
        // A lift lets a body into the gap the plain move keeps from the
        // face that stopped it, where it comes down on the floor it left:
        // only more than the widest such gap is a step. A round body may
        // also come down on a step's edge and slide back off it, and takes
        // two skins.
        let gap = if self.body.radius() > 0.0 {
            2.0 * self.config.skin()
        } else {
            sweep::resting_gap(self.config.skin())
        };
        let (lift, mut climb) = self.slide(start, at, up * height)?;
        let lifted = at + lift;
        let (forward, ahead) = self.slide(start, lifted, across)?;
        climb.absorb(&ahead);
        let over = lifted + forward;
        let settle = -up * (space::dot(lift, up) + self.config.snap_distance());
        let (down, landing) = self.slide(start, over, settle)?;
        if landing.contacts.floor && gain(over + down) > least + gap {
            climb.absorb(&landing);
            return Ok(Some((over + down, climb)));
        }
        let Some((onward, way)) = self.onward(&landing, met, across) else {
            return Ok(None);
        };
        let (further, beyond) = self.slide(start, over, onward)?;
        let past = over + further;
        let (down, landing) = self.slide(start, past, settle)?;
        let end = past + down;
        let moved_on = space::dot(end - plain, way);
        if !(landing.contacts.floor && gain(end) > least && moved_on > least + gap) {
            return Ok(None);
        }
        climb.absorb(&beyond);
        climb.absorb(&landing);
        Ok(Some((end, climb)))
    }

    /// The move that carries a lifted body on across the face or the edge
    /// of a step, and its unit direction, or `None` when nothing stands in
    /// its way. A lifted move that ends short of the step's face leaves
    /// the body beside it, in the gap the plain move keeps. And a round
    /// body (a ball, a capsule) has its lowest point a radius behind its
    /// leading surface, so lifted over a step's edge by a short move it
    /// comes down on the edge along a normal leaning off the floor and
    /// slides back off it.
    ///
    /// What stands in its way is the first face `settle` met, when that
    /// is not a floor and faces back along `across`, or else every wall
    /// the plain move met (`met`) that does. The move is against each
    /// one's normal across `up`, by enough for the step to be a floor under
    /// the body from wherever it was stopped at the step's face: the skin
    /// it was stopped at and a skin to spare, and for a round body
    /// `radius * (1 - sqrt(1 - normal_threshold²))` more, which brings an
    /// edge under its bottom. It has no part along a wall, so one that
    /// still stands in the way of the lifted body (a wall, a pillar or a
    /// slope taller than the lift) turns none of it into a run.
    fn onward(&self, settle: &Path<V>, met: &Path<V>, across: V) -> Option<(V, V)> {
        let radius = self.body.radius();
        let config = self.config;
        // A wall's unit normal across `up`, when it faces back along the
        // requested move.
        let facing = |normal: V| {
            if config.is_floor(normal) || config.is_ceiling(normal) {
                return None;
            }
            let (level, _) = space::direction(space::reject(normal, config.up()))?;
            (space::dot(level, across) < 0.0).then_some(level)
        };
        let caught = settle.faces.as_slice().first().copied().and_then(facing);
        let toward = caught.or_else(|| {
            let walls = met.faces.as_slice();
            let mut sum = None;
            for (index, &normal) in walls.iter().enumerate() {
                if walls[..index].contains(&normal) {
                    continue;
                }
                if let Some(level) = facing(normal) {
                    sum = Some(sum.map_or(level, |sum: V| sum + level));
                }
            }
            sum
        })?;
        let (way, _) = space::direction(-toward)?;
        let threshold = config.normal_threshold();
        let inset = radius * (1.0 - (1.0 - threshold * threshold).sqrt());
        Some((-toward * (inset + 2.0 * config.skin()), way))
    }

    /// The move across `up` from `start + at`, one world axis at a time
    /// (one slide's faces each, kept in its path: `MAX_STAGE_SLIDES`),
    /// each stopped at the last point where a floor lies within `depth`
    /// below the body. Returns the end, relative to `start`, its contacts,
    /// and whether any axis was shortened.
    fn guarded(&self, start: V, at: V, delta: V, depth: f32) -> Result<(V, Path<V>, bool), Halt> {
        let up = self.config.up();
        let across = space::reject(delta, up);
        let mut here = at;
        let mut path = Path::default();
        let mut shortened = false;
        for &axis in &self.config.tie_order()[..V::AXES] {
            let part = space::reject(space::unit::<V>(axis, true) * across[axis], up);
            if part == V::ZERO {
                continue;
            }
            let (moved, along) = self.slide(start, here, part)?;
            if self.floor_within(start, here + moved, depth)? {
                here = here + moved;
                path.absorb(&along);
                continue;
            }
            // The start is supported and the end is not: halve the stretch
            // between the last supported fraction and the first unsupported.
            shortened = true;
            let (mut supported, mut unsupported) = (0.0f32, 1.0f32);
            let mut kept = (V::ZERO, Path::default());
            for _ in 0..LEDGE_SEARCH_STEPS {
                let mid = (supported + unsupported) * 0.5;
                let (moved, along) = self.slide(start, here, part * mid)?;
                if self.floor_within(start, here + moved, depth)? {
                    supported = mid;
                    kept = (moved, along);
                } else {
                    unsupported = mid;
                }
            }
            here = here + kept.0;
            path.absorb(&kept.1);
        }
        Ok((here, path, shortened))
    }

    /// Moves a body that starts inside a rigid solid collider out by the
    /// shortest translation, at most its own size along each axis, that
    /// leaves it inside none. Candidates put the body a `skin` from a face of
    /// a solid it could reach on each axis, or leave that axis alone; on one
    /// axis a candidate may instead put it a `skin` out of a ramp's plane, by
    /// however far that is given its other axes' distances; and one moves it
    /// along each ramp's normal a `skin` out of its plane, and one along the
    /// normal out of each round or convex overlap whose cores are apart a
    /// `skin` clear of it. The nearest free one wins, ties going to the one
    /// most along `up`, then the lowest component by component. Whether a
    /// place is free is decided by each collider's real shape, cut included,
    /// and a place `f32` cannot hold is none. Planes come from each
    /// collider's bounding box, so a round or convex collider offers the
    /// faces of the box that encloses it.
    ///
    /// A body inside a collider that moved this step (a pusher) is first
    /// pressed the way it moved ([`Self::press`]), and that wins when it
    /// leaves the body free; otherwise no candidate moves it against any
    /// pusher's motion, and when none frees it the body is crushed, pressed
    /// as far as it went.
    ///
    /// The body is at `at`, which is `start + offset`; the translation
    /// returned is from `at`.
    fn push_out(&self, start: V, offset: V, at: V, dt: f32) -> Result<Escape<V>, Halt> {
        let near = overlaps(self.body, at, &self.world, self.mask)?;
        let cores: Vec<Collider<V>> = near.iter().filter_map(solid_core).collect();
        if !self.inside(at, &cores)? {
            return Ok(Escape::Free);
        }
        let mut pushers = Vec::new();
        for collider in &near {
            if let Some(core) = solid_core(collider)
                && collider.motion(dt) != V::ZERO
                && self.inside(at, core::slice::from_ref(&core))?
            {
                pushers.push(*collider);
            }
        }
        let pressed = if pushers.is_empty() {
            None
        } else {
            self.press(start, offset, &pushers, dt)?
        };
        if let Some(pressed) = &pressed
            && pressed.free
        {
            return Ok(Escape::Moved {
                by: pressed.by,
                pusher: Some(pressed.pusher),
            });
        }
        let pusher = pressed
            .as_ref()
            .map(|pressed| pressed.pusher)
            .or_else(|| pushers.first().map(|first| first.id));
        let solids: Vec<Collider<V>> = near
            .iter()
            .filter(|collider| collider.rigid_solid())
            .copied()
            .collect();
        let (candidates, cores) = self.places(at, &solids)?;
        // A pusher never pushes a body back through itself.
        let along = |by: V| {
            pushers
                .iter()
                .all(|pusher| space::dot(by, pusher.motion(dt)) >= 0.0)
        };
        for by in candidates {
            if along(by) && !self.inside(at + by, &cores)? {
                return Ok(Escape::Moved { by, pusher });
            }
        }
        Ok(match pusher {
            Some(pusher) => Escape::Crushed {
                by: pressed.map_or(V::ZERO, |pressed| pressed.by),
                pusher,
            },
            None => Escape::Stuck,
        })
    }

    /// The places a push-out tries for the body at `at`, which overlaps the
    /// rigid solids `overlapped`, nearest first (see [`Self::push_out`]),
    /// and the cores of every rigid solid within its reach, which decide
    /// whether a place is free.
    fn places(
        &self,
        at: V,
        overlapped: &[Collider<V>],
    ) -> Result<(Vec<V>, Vec<Collider<V>>), Unanswered> {
        let outs = self.ways_out(at, overlapped);
        let skin = self.config.skin();

        // Everything the body could overlap anywhere within its reach.
        let half = self.body.half_extents();
        let reach = half * 2.0;
        let (min, max) = (at - half - reach, at + half + reach);
        let grow = pad(min, max);
        let mut solids = Vec::new();
        self.world
            .colliders_near(min - grow, max + grow, &mut |collider| {
                if collider.rigid_solid() && collider.layers & self.mask != 0 && collider.occupies()
                {
                    solids.push(*collider);
                }
            })?;
        solids.sort_by(Collider::order);
        solids.dedup_by(|a, b| a.order(b).is_eq());
        let cores: Vec<Collider<V>> = solids.iter().filter_map(solid_core).collect();

        // Each ramp's unit normal, and how far the body must move along it
        // for its deepest point to be a skin out of the plane.
        let ramps: Vec<(V, f32)> = solids
            .iter()
            .filter_map(|solid| {
                let cut = solid.cut?;
                let n = cut.normal();
                let depth = cut.offset() + skin + space::reach(half, n)
                    - space::dot(n, at - solid.position);
                Some((n, depth))
            })
            .collect();

        // The distances each axis tries, nearest first by how far each moves
        // the body when the other axes stay.
        let mut planes: [Vec<(f32, Offset)>; 3] = Default::default();
        for (axis, offsets) in planes.iter_mut().enumerate().take(V::AXES) {
            offsets.push((0.0, Offset::By(0.0)));
            for solid in &solids {
                let rel = solid.position[axis] - at[axis];
                let span = solid.shape.half_extents()[axis] + half[axis] + skin;
                for offset in [rel - span, rel + span] {
                    if offset.abs() <= reach[axis] {
                        offsets.push((offset, Offset::By(offset)));
                    }
                }
            }
            for (index, &(n, depth)) in ramps.iter().enumerate() {
                if n[axis] != 0.0 {
                    let offset = depth / n[axis];
                    if offset.abs() <= reach[axis] {
                        offsets.push((offset, Offset::Plane(index)));
                    }
                }
            }
            offsets.sort_by(|(a, _), (b, _)| a.abs().total_cmp(&b.abs()).then(a.total_cmp(b)));
            offsets.dedup_by(|(a, x), (b, y)| {
                matches!((x, y), (Offset::By(_), Offset::By(_))) && a.to_bits() == b.to_bits()
            });
            offsets.truncate(MAX_PUSH_OUT_PLANES);
        }

        let within = |by: V| (0..V::AXES).all(|axis| by[axis].abs() <= reach[axis]);
        let mut candidates = Vec::new();
        let mut push = |by: V| {
            if by != V::ZERO && within(by) && space::is_finite(at + by) {
                let distance = (0..V::AXES).fold(0.0, |sum, axis| sum + by[axis] * by[axis]);
                candidates.push((distance, by));
            }
        };
        let mut index = [0usize; 3];
        'all: loop {
            if let Some(by) = resolve(&planes, &index, &ramps) {
                push(by);
            }
            for axis in 0..V::AXES {
                index[axis] += 1;
                if index[axis] < planes[axis].len() {
                    continue 'all;
                }
                index[axis] = 0;
            }
            break;
        }
        for &(n, depth) in &ramps {
            push(n * depth);
        }
        for &out in &outs {
            push(out);
        }

        let up = self.config.up();
        candidates.sort_by(|(da, a), (db, b)| {
            da.total_cmp(db)
                .then_with(|| space::dot(*b, up).total_cmp(&space::dot(*a, up)))
                .then_with(|| space::compare(*a, *b))
        });
        Ok((candidates.into_iter().map(|(_, by)| by).collect(), cores))
    }

    /// Presses the body at `start + offset`, inside the moving `pushers`,
    /// the way one of them moved: by as much as puts the body a `skin`
    /// clear of where that pusher now is, had it been pushed from where the
    /// pusher was before it moved, and no more than the pusher moved. The
    /// pusher that would press it furthest decides (the lowest in the fixed
    /// order of equals). The press is swept through the world without the
    /// pushers and stops a `skin` short of whatever blocks it, so it never
    /// enters anything else. `None` when no pusher met the body on its way
    /// (it was inside the pusher before it moved).
    fn press(
        &self,
        start: V,
        offset: V,
        pushers: &[Collider<V>],
        dt: f32,
    ) -> Result<Option<Pressed<V>>, Halt> {
        let skin = self.config.skin();
        let order = self.config.tie_order();
        let mut best: Option<(f32, V, u64)> = None;
        for pusher in pushers {
            let motion = pusher.motion(dt);
            // Where it was, relative to the body.
            let was = ((pusher.position - start) - offset) - motion;
            let cut = pusher.cut.as_ref();
            let tolerance = Tolerance::Skin(skin);
            let Some(contact) = sweep::sweep(
                self.body,
                -motion,
                &pusher.shape,
                cut,
                was,
                order,
                tolerance,
            ) else {
                continue;
            };
            // The body, moving back along the pusher's motion, meets it at
            // `t`; pushed by the rest of the motion it would touch the
            // pusher, and the part a skin takes along the normal leaves the
            // gap.
            let approach = space::dot(motion, contact.normal).abs();
            let met = space::max(0.0, contact.t - skin / approach);
            let by = motion * (1.0 - met);
            let length = space::dot(by, by);
            if best.is_none_or(|(longest, _, _)| length > longest) {
                best = Some((length, by, pusher.id));
            }
        }
        let Some((_, by, pusher)) = best else {
            return Ok(None);
        };
        let by = self.press_along(start, offset, by, pushers)?;
        let free = !self.solid_at(start + (offset + by))?;
        Ok(Some(Pressed { by, free, pusher }))
    }

    /// Whether the body at `at` is inside any rigid solid on its layers.
    fn solid_at(&self, at: V) -> Result<bool, Unanswered> {
        let near = overlaps(self.body, at, &self.world, self.mask)?;
        let cores: Vec<Collider<V>> = near.iter().filter_map(solid_core).collect();
        self.inside(at, &cores)
    }

    /// For each of `colliders` the body at `at` overlaps through the kernel
    /// with their cores apart, the move along the normal between them that
    /// leaves it a `skin` clear of the collider's surface. It reads each
    /// collider's own shape, not its core less the rounding allowance: the
    /// allowance grows with the distance from the origin, and a way out
    /// measured from it would leave the body less than a skin clear far
    /// out, and a different place than near the origin (physics.md 3).
    fn ways_out(&self, at: V, colliders: &[Collider<V>]) -> Vec<V> {
        let skin = self.config.skin();
        colliders
            .iter()
            .filter_map(|collider| {
                let rel = collider.position - at;
                sweep::way_out(self.body, &collider.shape, collider.cut.as_ref(), rel)
            })
            .map(|(normal, depth)| normal * (depth + skin))
            .collect()
    }

    /// Whether the body at `at` is inside any of `cores`.
    fn inside(&self, at: V, cores: &[Collider<V>]) -> Result<bool, Unanswered> {
        Ok(!overlaps(self.body, at, cores, ALL_LAYERS)?.is_empty())
    }
}

/// One distance a push-out tries along one axis.
#[derive(Clone, Copy)]
enum Offset {
    /// This far.
    By(f32),
    /// However far puts the body a `skin` out of the plane of the ramp at
    /// this index, given the distances on the other axes.
    Plane(usize),
}

/// The push-out candidate that takes, on each axis, the distance at `index`
/// in `planes`: `None` when more than one axis follows a ramp's plane.
fn resolve<V: Vector>(
    planes: &[Vec<(f32, Offset)>; 3],
    index: &[usize; 3],
    ramps: &[(V, f32)],
) -> Option<V> {
    let mut by = V::ZERO;
    let mut plane = None;
    for axis in 0..V::AXES {
        match planes[axis][index[axis]].1 {
            Offset::By(offset) => by[axis] = offset,
            Offset::Plane(ramp) => {
                if plane.is_some() {
                    return None;
                }
                plane = Some((axis, ramp));
            }
        }
    }
    if let Some((axis, ramp)) = plane {
        let (n, depth) = ramps[ramp];
        let mut rest = depth;
        for other in 0..V::AXES {
            if other != axis {
                rest -= n[other] * by[other];
            }
        }
        by[axis] = rest / n[axis];
    }
    Some(by)
}

/// A rigid solid collider less its rounding allowance on each side, its
/// cut included, or `None` for a soft one and any other kind. A body whose
/// edge equals a face
/// in world coordinates can lie a rounding step inside it once taken
/// relative to the body: that is touching, and a push-out must neither
/// start from it nor count it against a place to move to. A ball or a
/// capsule loses the largest allowance from its radius; a convex shape is
/// kept whole, since the mover leaves a body a skin from one.
fn solid_core<V: Vector>(collider: &Collider<V>) -> Option<Collider<V>> {
    if !collider.rigid_solid() {
        return None;
    }
    let rounding = collider.rounding();
    let shape = match collider.shape {
        Shape::Box { half } => Shape::Box {
            half: half - rounding,
        },
        Shape::Ball { radius } => Shape::Ball {
            radius: radius - space::largest_abs(rounding),
        },
        Shape::Capsule { half_axis, radius } => Shape::Capsule {
            half_axis,
            radius: radius - space::largest_abs(rounding),
        },
        convex @ Shape::Convex(_) => convex,
    };
    let cut = collider
        .cut
        .map(|cut| cut.moved_in(space::reach(rounding, cut.normal())));
    Some(Collider {
        shape,
        cut,
        ..*collider
    })
}

/// The floor `contacts` last met, or `None`.
fn floor_of<V: Vector>(contacts: &Contacts<V>) -> Option<Floor<V>> {
    contacts
        .last_floor_id
        .filter(|_| contacts.floor)
        .map(|id| Floor {
            normal: contacts.last_floor_normal,
            id,
        })
}

/// What part of a step's move met: its contacts, and the faces it met in
/// order, which the velocity is clipped against.
#[derive(Clone, Copy)]
struct Path<V> {
    contacts: Contacts<V>,
    faces: Faces<V>,
}

impl<V: Vector> Default for Path<V> {
    fn default() -> Self {
        Self {
            contacts: Contacts::default(),
            faces: Faces::new(),
        }
    }
}

impl<V: Vector> Path<V> {
    /// Adds a later part of the same move.
    fn absorb(&mut self, later: &Self) {
        self.contacts.absorb(&later.contacts);
        self.faces.extend(&later.faces);
    }
}
