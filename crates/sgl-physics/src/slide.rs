//! Move-and-slide for a kinematic body, and the ground snap.

use crate::config::MoverConfig;
use crate::contacts::Contacts;
use crate::query::{Hit, Met, Rule, first_contact, first_met};
use crate::shape::Shape;
use crate::space::{self, Vector};
use crate::world::{Unanswered, World};

/// Most times a 2D [`slide`] slides: a floor, a ramp and a wall.
pub const MAX_SLIDES_2D: usize = 3;

/// Most times a 3D [`slide`] slides: a floor, a ramp and the two walls of
/// a corner.
pub const MAX_SLIDES_3D: usize = 4;

/// The slide budget of space `V`.
const fn max_slides<V: Vector>() -> usize {
    if V::AXES == 2 {
        MAX_SLIDES_2D
    } else {
        MAX_SLIDES_3D
    }
}

/// Sweeps `body` at `position` by `delta` through `world`, sliding along the
/// surfaces it meets, and returns the translation to apply to `position`
/// and what it touched. Only colliders on a layer in `mask` take part.
///
/// Each pass stops along the swept path a `skin` short of the earliest
/// contact (along its normal), then sweeps again with the motion it has
/// left: everything the pass did not apply, the skin back-off included.
/// After a floor (a face within `normal_threshold` of `up`), that motion
/// turns along the floor and keeps its part across `up`, so a walkable ramp
/// does not slow a body and a landing keeps its run. After a wall or a
/// ceiling, it is projected onto the face, which removes only its part into
/// the face, so a body pushed into a wall keeps all of its fall and all of
/// its run along the wall. A slope too steep to stand on is a wall that
/// leans: the slide along it gains no height the motion did not ask for. A
/// falling motion pushed into it is taken apart: the push stops there as at
/// a wall, keeping only its part level along the slope, and the fall
/// slides down the slope whatever the push. A body that rests on a floor
/// (one a probe along `-up` meets within twice `skin` along the floor's
/// normal, past the slope) meets that floor too, which takes the fall, so
/// a body pushed at the slope's foot stops there. A slide never moves the body into a
/// face it has already touched in the same move: between two such faces it
/// follows their crease (in 2D, where two faces meet at a point, it stops),
/// and among three it stops; a face met again counts once. A move slides at
/// most a fixed number of times:
/// [`MAX_SLIDES_2D`] in 2D, [`MAX_SLIDES_3D`] in 3D. Sensors and soft
/// colliders ([`Push::Soft`](crate::Push::Soft)) never block; a one-way
/// platform blocks only motion into its floor face. Every collider is taken
/// where it stands: its velocity is not read (only
/// [`move_and_slide`](crate::move_and_slide) reads it).
///
/// A body that starts inside a solid collider (a spawn, a moved collider, or
/// rounding at a contact) may move out of it or along it, never deeper; a
/// round or convex body whose way out the kernel does not know (a ball
/// whose centre is inside a box) does not move. The slide along the way
/// out is lifted out of it by what rounding left of the turn going in, so
/// it moves the body along the face rather than stopping it, and goes no
/// deeper in exact arithmetic. A body inside a one-way
/// platform is stopped only by a fall onto it from within `skin` (plus
/// rounding) of its top face. `slide` never pushes a body out;
/// [`move_and_slide`](crate::move_and_slide) does.
///
/// Any [`Shape`] is a body. A ball, a capsule or a convex shape meets what
/// it touches through the convex kernel and rests between `skin` and
/// `skin * 65 / 64` from a flat face's plane, as a box rests `skin` from
/// it.
///
/// Contacts at the same instant resolve to the lowest id, then the lowest
/// position, so the result never depends on the order the world visits its
/// colliders in. An exact tie between axes resolves to the axis most along
/// `up`, then y, x and z, and a ramp's plane after them all, so a body
/// arriving exactly at a ledge's corner lands. Every finite nonzero
/// remainder is swept, however small. A non-finite `delta`, position or
/// body size moves nothing and reports no contact, and so does a move whose
/// end `f32` cannot hold (a finite position and motion whose sum is not
/// finite).
///
/// [`Unanswered`] when the world will not walk a pass's region: the body
/// then moves nothing.
pub fn slide<V: Vector, W: World<V> + ?Sized>(
    body: &Shape<V>,
    position: V,
    delta: V,
    world: &W,
    mask: u32,
    config: &MoverConfig<V>,
) -> Result<(V, Contacts<V>), Unanswered> {
    Ok(
        match slide_faces(body, position, V::ZERO, delta, world, mask, config)? {
            Some((moved, contacts, _)) => (moved, contacts),
            None => (V::ZERO, Contacts::asked(delta)),
        },
    )
}

/// The faces a move met, by unit normal, in the order met: what the mover
/// clips a velocity against ([`clip_velocity`]). It holds every face one
/// mover step can meet ([`MAX_STEP_FACES`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Faces<V> {
    normals: [V; MAX_STEP_FACES],
    len: usize,
}

/// Most slides one stage of a mover step chains into its path: a step-up's
/// lift, move across, move on across an edge and settle, or a guarded
/// walk's one slide per axis (three in 3D). The plain move is one slide,
/// and each of those stages replaces its path rather than adding to it.
const MAX_STAGE_SLIDES: usize = 4;

/// Most faces one mover step meets: each pass of a slide meets at most one
/// face and the floor that holds a fall against it ([`along_face`]), so a
/// stage of [`MAX_STAGE_SLIDES`] slides of at most [`MAX_SLIDES_3D`] passes
/// each meets twice that many, and the ground under where it ends one more.
pub(crate) const MAX_STEP_FACES: usize = 2 * MAX_STAGE_SLIDES * MAX_SLIDES_3D + 1;

impl<V: Vector> Faces<V> {
    pub(crate) fn new() -> Self {
        Self {
            normals: [V::ZERO; MAX_STEP_FACES],
            len: 0,
        }
    }

    pub(crate) fn as_slice(&self) -> &[V] {
        &self.normals[..self.len]
    }

    /// Adds a face met after these. A step meets at most
    /// [`MAX_STEP_FACES`] faces, so this never writes past the list.
    pub(crate) fn push(&mut self, normal: V) {
        self.normals[self.len] = normal;
        self.len += 1;
    }

    /// Adds the faces of a later part of the same step.
    pub(crate) fn extend(&mut self, later: &Self) {
        for &normal in later.as_slice() {
            self.push(normal);
        }
    }
}

/// What [`slide_faces`] moved: the translation, the contacts and the faces
/// met.
pub(crate) type Slid<V> = (V, Contacts<V>, Faces<V>);

/// [`slide`] of a body at `origin + offset`, also returning the faces it
/// met, with every position taken relative to `origin`: the mover passes
/// its step's start and the translation it has applied so far, so nothing
/// it measures depends on how far the body is from the world's origin.
///
/// `None`, having moved nothing, when `delta`, the body's place or its size
/// is not finite, or a pass would end where `f32` cannot hold the body's
/// position ([`lands`]).
pub(crate) fn slide_faces<V: Vector, W: World<V> + ?Sized>(
    body: &Shape<V>,
    origin: V,
    offset: V,
    delta: V,
    world: &W,
    mask: u32,
    config: &MoverConfig<V>,
) -> Result<Option<Slid<V>>, Unanswered> {
    let mut contacts = Contacts::asked(delta);
    let mut faces = Faces::new();
    let mut remaining = delta;
    let mut total = V::ZERO;
    for _ in 0..max_slides::<V>() {
        if remaining == V::ZERO {
            break;
        }
        if !lands(body, origin, offset + total, remaining) {
            return Ok(None);
        }
        let rule = Rule::Move(config);
        let from = offset + total;
        let Some(met) = first_met(body, origin, from, remaining, world, mask, rule)? else {
            total = total + remaining;
            break;
        };
        let hit = met.hit;
        let applied = back_off(remaining, &hit, config.skin());
        total = total + applied;
        contacts.record(&hit, config);
        // Everything the pass did not apply, the skin back-off included.
        let unspent = remaining - applied;
        let up = config.up();
        let mut held = None;
        let slid = if config.is_floor(hit.normal) {
            along_floor(unspent, hit.normal, up)
        } else {
            // Only a fall pushed into a face tilted toward `up` asks
            // whether a floor holds it.
            if pushed_falling(unspent, hit.normal, up) {
                held = floor_rested_on(body, origin, offset + total, world, mask, config)?;
            }
            along_face(unspent, hit.normal, up, held.is_some())
        };
        remaining = leaving(clear_of(slid, hit.normal, faces.as_slice()), &met);
        faces.push(hit.normal);
        // The floor that holds the fall is met at once, after the face: it
        // turns what the face left along it.
        if let Some(floor) = held {
            contacts.record(&floor.hit, config);
            let slid = along_floor(remaining, floor.hit.normal, up);
            remaining = leaving(clear_of(slid, floor.hit.normal, faces.as_slice()), &floor);
            faces.push(floor.hit.normal);
        }
    }
    contacts.applied(total, config);
    Ok(Some((total, contacts, faces)))
}

/// Whether a body of `body`'s size at `origin + offset`, moved by `motion`,
/// ends where `f32` holds its position: its size, its place and the place
/// it would move to are all finite. A move that fails this moves nothing,
/// as a non-finite motion does, so a finite state never steps to an
/// infinite one.
pub(crate) fn lands<V: Vector>(body: &Shape<V>, origin: V, offset: V, motion: V) -> bool {
    space::is_finite(body.half_extents()) && space::is_finite(origin + offset + motion)
}

/// `velocity` less the parts that point into the faces of unit normals
/// `faces`, met in that order, by the rules a slide applies to the motion it
/// has left: a wall, a ceiling or a slope too steep to stand on projects it
/// onto the face when it points into it, gaining no height it did not have,
/// and a fall pushed into such a slope slides down it unless a floor among
/// `faces` holds it ([`along_face`]); a floor removes its part against
/// `up` and keeps its part across, so a body standing on a ramp does not
/// slide down it; and a later face never turns it into an earlier one,
/// following their crease ([`clear_of`]). For a floor the earlier face is
/// the level one its rule keeps the velocity out of, `up` itself.
pub(crate) fn clip_velocity<V: Vector>(velocity: V, faces: &[V], config: &MoverConfig<V>) -> V {
    let up = config.up();
    let held = faces.iter().any(|&normal| config.is_floor(normal));
    let mut velocity = velocity;
    let mut met = Faces::new();
    for &normal in faces {
        let (face, slid) = if config.is_floor(normal) {
            let slid = if space::dot(velocity, up) < 0.0 {
                space::reject(velocity, up)
            } else {
                velocity
            };
            (up, slid)
        } else if space::dot(velocity, normal) < 0.0 {
            (normal, along_face(velocity, normal, up, held))
        } else {
            (normal, velocity)
        };
        velocity = clear_of(slid, face, met.as_slice());
        met.push(face);
    }
    velocity
}

/// `motion` projected onto the face of unit `normal`, which removes its
/// part into the face, kept from climbing a face too steep to stand on.
///
/// A falling motion pushed into a face tilted toward `up` (a slope too
/// steep to stand on, or a step's nose met on a round bottom) is taken in
/// two parts: its part across `up`, the push, is stopped as a wall stops
/// it, keeping only what runs level along the face ([`without_climb`]);
/// and its part along `-up`, the fall, is projected onto the face, so it
/// slides down the slope whatever the push. The two results are orthogonal
/// and neither is longer than its part, so the motion never grows.
/// Projected whole, a push that outweighs the fall was turned into a climb,
/// and taking the climb back took the fall with it (#1012). When the body
/// is `held`, resting on a floor that takes its fall, only the stopped push
/// is left, for that floor's rule to turn: a body pushed at the foot of
/// such a slope stops there and holds still, whichever of the two faces
/// its move meets first.
///
/// Any other motion (rising or level, or falling and not pushed into the
/// face) and any other face is projected whole, gaining no height it did
/// not ask for: a fall alone slides down the slope, as a body's settle
/// after a step-up does.
fn along_face<V: Vector>(motion: V, normal: V, up: V, held: bool) -> V {
    if !pushed_falling(motion, normal, up) {
        return without_climb(space::reject(motion, normal), motion, normal, up);
    }
    let push = space::reject(motion, up);
    let stopped = without_climb(space::reject(push, normal), push, normal, up);
    if held {
        stopped
    } else {
        let height = space::dot(motion, up);
        stopped + space::reject(up * height, normal)
    }
}

/// Whether `motion` falls and is pushed across `up` into the face of unit
/// `normal`, a face tilted toward `up`: the motion [`along_face`] takes
/// apart.
fn pushed_falling<V: Vector>(motion: V, normal: V, up: V) -> bool {
    space::dot(motion, up) < 0.0
        && space::dot(normal, up) > 0.0
        && space::dot(space::reject(motion, up), normal) < 0.0
}

/// `motion` turned along the floor face of unit `normal`: its part across
/// `up` unchanged, and along `up` whatever keeps it on the face. A flat
/// floor (`normal` equal to `up`) simply drops the part along `up`. The
/// floor's `normal · up` exceeds the threshold, so the division is safe.
fn along_floor<V: Vector>(motion: V, normal: V, up: V) -> V {
    let across = space::reject(motion, up);
    let rise = space::dot(across, normal) / space::dot(up, normal);
    let mut out = across;
    for axis in 0..V::AXES {
        if up[axis] != 0.0 {
            out[axis] = across[axis] - up[axis] * rise;
        }
    }
    out
}

/// `slid`, the unspent motion projected onto a face that is not a floor,
/// kept from climbing it. A slope too steep to stand on turns a run into
/// height when the run is projected onto it, which would walk a body up a
/// cliff a little each step; here the slide gains no height the unspent
/// motion did not ask for, and what is left follows the face level. A wall
/// or a ceiling (a face not tilted toward `up`) is returned as it is.
fn without_climb<V: Vector>(slid: V, unspent: V, normal: V, up: V) -> V {
    let tilt = space::dot(normal, up);
    if tilt <= 0.0 {
        return slid;
    }
    let asked = space::max(space::dot(unspent, up), 0.0);
    let gained = space::dot(slid, up) - asked;
    if gained <= 0.0 {
        return slid;
    }
    let level = slid - up * gained;
    // Back onto the face along its level direction, which leaves the height
    // alone. The face is tilted and not flat, so `across` is not zero.
    let across = space::reject(normal, up);
    let facing = space::dot(across, normal);
    if facing <= 0.0 {
        return V::ZERO;
    }
    level - across * (space::dot(level, normal) / facing)
}

/// How far below one the dot product of two unit normals may fall for them
/// to be one face's. A face met again is read again: bit for bit the same
/// from a box, a ramp or `up`, and a unit in the last place off from the
/// convex kernel, which calls a normal unit when its squared length is
/// within `100 * f32::EPSILON` (1.2e-5) of one. This is eight times that,
/// and 0.81 degrees between two faces: a slide takes faces nearer than that
/// for one, and the sweep still stops the body at each.
const SAME_FACE: f32 = 1e-4;

/// Whether the unit normals `a` and `b` are one face's ([`SAME_FACE`]). A
/// face and one that faces it (a floor and a ceiling) are two.
fn same_face<V: Vector>(a: V, b: V) -> bool {
    space::dot(a, b) > 1.0 - SAME_FACE
}

/// `motion`, slid along the face of unit normal `latest`, kept out of the
/// faces met earlier in the move (`earlier`). Moving into one of them, it
/// follows that face's crease with `latest`; moving into two, or along a
/// crease into a third, it stops. A face met again ([`same_face`]: the same
/// floor twice, a wall before and after a ramp) adds no constraint: what
/// rounding leaves of `motion` along the normal it was just slid along is
/// not motion into that face, so an earlier copy of `latest` is never the
/// face `motion` turns from, and a copy of either face of a crease never
/// the third. Nor does a face opposite one already met (a floor and a
/// ceiling), whose crease is every line ([`crease`]).
fn clear_of<V: Vector>(motion: V, latest: V, earlier: &[V]) -> V {
    let Some(first) = earlier
        .iter()
        .position(|&n| !same_face(n, latest) && space::dot(motion, n) < 0.0)
    else {
        return motion;
    };
    let along = crease(motion, earlier[first], latest);
    let blocked = earlier.iter().any(|&n| {
        !same_face(n, earlier[first]) && !same_face(n, latest) && space::dot(along, n) < 0.0
    });
    if blocked { V::ZERO } else { along }
}

/// `motion` along the line two faces of unit normals `a` and `b` meet in:
/// its projection onto `a × b`. Parallel faces meet everywhere, and leave
/// `motion` as it is. In 2D two other faces meet at a point, and the
/// motion stops.
fn crease<V: Vector>(motion: V, a: V, b: V) -> V {
    if V::AXES == 2 {
        let turn = a[0] * b[1] - a[1] * b[0];
        return if turn == 0.0 { motion } else { V::ZERO };
    }
    let mut line = V::ZERO;
    line[0] = a[1] * b[2] - a[2] * b[1];
    line[1] = a[2] * b[0] - a[0] * b[2];
    line[2] = a[0] * b[1] - a[1] * b[0];
    let length = space::dot(line, line);
    if length == 0.0 {
        return motion;
    }
    line * (space::dot(motion, line) / length)
}

/// Most nudges [`leaving`] gives a motion: each doubles the last, from one
/// unit in the last place of the motion's largest component, so together
/// they reach 4,095 of them, under a two-thousandth of that component.
/// What rounding leaves of a turn along a face into its normal is a few
/// units in the last place of the motion turned, and the dot product's own
/// rounding a few more: one to four nudges lift nearly every turn, and
/// eight the hardest the crate's tests make (a turn that kept little of a
/// longer motion).
const LEAVING_NUDGES: u32 = 12;

/// `motion`, turned along the face of unit `normal` of `met`, made to go
/// out of that face or along it and never into it when the body overlaps
/// the collider met ([`Met::inside`]). The way out of an overlap lets no
/// motion deeper by any amount (`specs/physics.md` 13, 19), and what
/// rounding leaves of a turn along an oblique face (a ramp's plane, the
/// normal between round cores) points into the normal as often as out:
/// the next pass, from where the body stands, met it again at `t = 0`,
/// turned it again and applied nothing, every pass and every step
/// (#1014).
///
/// The motion is nudged out of the face along the axis its normal is
/// largest along, by doubling steps from one unit in the last place of
/// the motion's largest component, until it leaves the face by more than
/// its dot product with the normal can round by ([`goes_no_deeper`]): in
/// exact arithmetic, not only as rounded, it then goes no deeper. A motion
/// that already does, and every motion of a body that is not inside what
/// it met, is returned as it is. One that [`LEAVING_NUDGES`] do not lift
/// (a turn that kept a tiny part of the motion it came from) is returned
/// as it is too: the sweep then stops it where it stands, and the slide
/// turns what is left again.
fn leaving<V: Vector>(motion: V, met: &Met<V>) -> V {
    let normal = met.hit.normal;
    if !met.inside || goes_no_deeper(motion, normal) {
        return motion;
    }
    let axis = (0..V::AXES).fold(0, |best, axis| {
        if normal[axis].abs() > normal[best].abs() {
            axis
        } else {
            best
        }
    });
    let outward = if normal[axis] > 0.0 { 1.0 } else { -1.0 };
    let mut step = f32::EPSILON * space::largest_abs(motion);
    let mut out = motion;
    for _ in 0..LEAVING_NUDGES {
        out[axis] += outward * step;
        if goes_no_deeper(out, normal) {
            return out;
        }
        step *= 2.0;
    }
    motion
}

/// Whether `motion` goes out of the face of unit `normal` or along it in
/// exact arithmetic: its dot product with the normal, as `f32` sums it, is
/// at least twice `f32::EPSILON` times the sum of the products' sizes,
/// more than the sum of three products can round by (`1.5 ε` of it) while
/// none of them underflows.
fn goes_no_deeper<V: Vector>(motion: V, normal: V) -> bool {
    let size = (0..V::AXES).fold(0.0, |sum, axis| sum + (motion[axis] * normal[axis]).abs());
    space::dot(motion, normal) >= 2.0 * f32::EPSILON * size
}

/// Probes `snap_distance` along `-up` from `position` and returns the
/// translation that puts `body` back on the ground, or zero when no floor
/// is within reach. Only colliders on a layer in `mask` take part.
///
/// Only a floor-classified face grounds the body, so a body rising through a
/// one-way platform is never pulled back onto its underside. A soft
/// collider is never ground, and every collider is taken where it stands.
/// After a move that walked off a small lip or down a ramp, it keeps a body
/// on the ground across seams, down steps and down walkable slopes instead
/// of dropping it into a fall. It backs off `skin` along its probe, and
/// breaks ties between axes, as a move does.
///
/// The probe stops at whatever it meets first. When that is not a floor (a
/// slope too steep to stand on, or the nose of a step a round body meets on
/// its curve), the body does not move: a snap never takes a body into such
/// a face or past it. The body is then on the ground only where that face
/// is beside it and a floor is under it, which the contacts report without
/// a translation:
///
/// - it already rests on a floor, one its probe would touch within twice
///   `skin` along the floor's normal, as a body does at the foot of a steep
///   slope or beside a step; or
/// - the face is the edge of a floor face (a step's nose is the edge of its
///   top, which a whole box reports) and a floor lies within `snap_distance`
///   under the body, as under one held at a step's nose over the foot of a
///   ramp.
///
/// A body on a steep slope with a floor further down than it rests from is
/// not on the ground.
///
/// A position or body size that is not finite, or a probe whose end `f32`
/// cannot hold, moves nothing and reports no contact.
pub fn snap_to_ground<V: Vector, W: World<V> + ?Sized>(
    body: &Shape<V>,
    position: V,
    world: &W,
    mask: u32,
    config: &MoverConfig<V>,
) -> Result<(V, Contacts<V>), Unanswered> {
    let probe = -config.up() * config.snap_distance();
    Ok(ground(body, position, V::ZERO, world, mask, config)?
        .unwrap_or((V::ZERO, Contacts::asked(probe))))
}

/// [`snap_to_ground`] of a body at `origin + offset`, taken relative to
/// `origin` as [`slide_faces`] is. `None`, having moved nothing, when the
/// body's place or size, or the end of its probe, is not finite.
pub(crate) fn ground<V: Vector, W: World<V> + ?Sized>(
    body: &Shape<V>,
    origin: V,
    offset: V,
    world: &W,
    mask: u32,
    config: &MoverConfig<V>,
) -> Result<Option<(V, Contacts<V>)>, Unanswered> {
    let probe = -config.up() * config.snap_distance();
    if !lands(body, origin, offset, probe) {
        return Ok(None);
    }
    let mut contacts = Contacts::asked(probe);
    let rule = Rule::Move(config);
    let Some(met) = first_met(body, origin, offset, probe, world, mask, rule)? else {
        return Ok(Some((V::ZERO, contacts)));
    };
    let hit = met.hit;
    if config.is_floor(hit.normal) {
        let safe = back_off(probe, &hit, config.skin());
        contacts.effective = safe;
        contacts.record(&hit, config);
        return Ok(Some((safe, contacts)));
    }
    // A face that is not a floor stops the probe, and the body stays where
    // it is. It still stands on the floor under it when that face is beside
    // it: the edge of a floor face, or any face beside a body that already
    // rests on the floor.
    let rule = Rule::Floor(config);
    if let Some(floor) = first_contact(body, origin, offset, probe, world, mask, rule)?
        && (met.on_floor_face || rests_on(probe, &floor, config.skin()))
    {
        contacts.record(&floor, config);
    }
    Ok(Some((V::ZERO, contacts)))
}

/// Whether a body already rests on the floor its ground probe would touch
/// at `floor`: the probe reaches it within twice `skin` along the floor's
/// normal. A body rests a `skin` from a floor, less whatever of that gap a
/// move closed before it was stopped, and more by what a contact varies by
/// (a round body's by a share of its slop, `specs/physics.md` 19). Twice
/// the skin holds every one of them, and is the reach within which
/// [`find_ledge`](crate::find_ledge) takes a body to be pressed against a
/// wall.
fn rests_on<V: Vector>(probe: V, floor: &Hit<V>, skin: f32) -> bool {
    floor.t * space::dot(probe, floor.normal).abs() <= 2.0 * skin
}

/// The floor a body at `origin + offset` rests on ([`rests_on`]), looking
/// along `-up` past any face that is not one, or `None`. The probe reaches
/// twice `skin` along a floor at the steepest a floor may be. A probe whose
/// end `f32` cannot hold finds none.
fn floor_rested_on<V: Vector, W: World<V> + ?Sized>(
    body: &Shape<V>,
    origin: V,
    offset: V,
    world: &W,
    mask: u32,
    config: &MoverConfig<V>,
) -> Result<Option<Met<V>>, Unanswered> {
    let probe = -config.up() * (2.0 * config.skin() / config.normal_threshold());
    if probe == V::ZERO || !lands(body, origin, offset, probe) {
        return Ok(None);
    }
    let rule = Rule::Floor(config);
    Ok(first_met(body, origin, offset, probe, world, mask, rule)?
        .filter(|floor| rests_on(probe, &floor.hit, config.skin())))
}

/// Stops on the swept segment with a `skin` gap along the contact normal.
/// Shortening the whole motion keeps the body on the path the sweep cleared;
/// a contact within `skin` of the start yields zero, never reversed motion.
pub(crate) fn back_off<V: Vector>(delta: V, hit: &Hit<V>, skin: f32) -> V {
    // Every blocking contact has motion into its normal, embedded ones
    // included: they block only inward motion.
    let normal_motion = space::dot(delta, hit.normal).abs();
    delta * space::max(0.0, hit.t - skin / normal_motion)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collider_set::ColliderSet;
    use crate::config::MoverSettings;
    use crate::shape::{ALL_LAYERS, Collider, ColliderKind, Cut};
    use sgl_core::SplitMix64;
    use sgl_core::math::{Vec2, Vec3};
    use wasm_bindgen_test::wasm_bindgen_test;

    const SKIN: f32 = 0.01;
    /// 2 px in a 32 px-per-unit world, the shadow-sp ground probe.
    const SNAP: f32 = 2.0 / 32.0;

    /// A box by centre and half-extents, with the plain geometry the tests'
    /// oracles read: no crate code.
    #[derive(Debug, Clone, Copy)]
    struct Aabb {
        center: Vec2,
        half: Vec2,
    }

    impl Aabb {
        fn from_min_max(min: Vec2, max: Vec2) -> Self {
            Self {
                center: (min + max) * 0.5,
                half: (max - min) * 0.5,
            }
        }

        fn translated(self, by: Vec2) -> Self {
            Self {
                center: self.center + by,
                ..self
            }
        }

        fn overlaps(&self, other: &Self) -> bool {
            let (a_min, a_max) = (self.center - self.half, self.center + self.half);
            let (b_min, b_max) = (other.center - other.half, other.center + other.half);
            a_min.x < b_max.x && a_max.x > b_min.x && a_min.y < b_max.y && a_max.y > b_min.y
        }

        fn shape(self) -> Shape<Vec2> {
            Shape::Box { half: self.half }
        }

        fn collider(self, kind: ColliderKind) -> Collider<Vec2> {
            Collider::new(0, self.shape(), self.center).with_kind(kind)
        }
    }

    fn aabb(cx: f32, cy: f32, hx: f32, hy: f32) -> Aabb {
        Aabb {
            center: Vec2::new(cx, cy),
            half: Vec2::new(hx, hy),
        }
    }

    /// Mover settings from positional values, in `MoverSettings`' order.
    fn settings<V>(
        up: V,
        skin: f32,
        snap_distance: f32,
        normal_threshold: f32,
        block_epsilon: f32,
    ) -> MoverConfig<V>
    where
        V: Vector,
    {
        MoverConfig::new(MoverSettings {
            up,
            skin,
            snap_distance,
            normal_threshold,
            block_epsilon,
        })
    }

    fn config(up: Vec2) -> MoverConfig<Vec2> {
        settings(up, SKIN, SNAP, 0.7, 0.0001)
    }

    fn set_with(colliders: &[(Aabb, ColliderKind)]) -> ColliderSet<Vec2> {
        let mut set = ColliderSet::new(1.0);
        for (id, &(aabb, kind)) in (0u64..).zip(colliders) {
            set.insert(Collider {
                id,
                ..aabb.collider(kind)
            });
        }
        set
    }

    fn mv(
        body: Aabb,
        delta: Vec2,
        set: &ColliderSet<Vec2>,
        config: &MoverConfig<Vec2>,
    ) -> (Vec2, Contacts<Vec2>) {
        slide(&body.shape(), body.center, delta, set, ALL_LAYERS, config)
            .expect("a set always answers")
    }

    fn snap(
        body: Aabb,
        set: &ColliderSet<Vec2>,
        config: &MoverConfig<Vec2>,
    ) -> (Vec2, Contacts<Vec2>) {
        snap_to_ground(&body.shape(), body.center, set, ALL_LAYERS, config)
            .expect("a set always answers")
    }

    /// Tiny inward motion from an overlap must not escape the embedded-body
    /// response when multiplying the offset and motion would underflow.
    #[wasm_bindgen_test(unsupported = test)]
    fn tiny_embedded_motion_does_not_deepen_the_overlap() {
        for sign in [-1.0, 1.0] {
            let body = aabb(0.0, 0.0, 1e-24, 1e-24);
            let target = aabb(sign * 1e-24, 0.0, 1e-24, 1e-24);
            assert!(body.overlaps(&target));
            let mut set = ColliderSet::new(1e-24);
            set.insert(target.collider(ColliderKind::Solid));
            let config = settings(Vec2::Y, 0.0, 0.0, 0.7, 0.0);
            let (moved, contacts) = mv(body, Vec2::new(sign * 5e-25, 0.0), &set, &config);
            assert_eq!(moved, Vec2::ZERO, "inward motion deepened the overlap");
            assert!(contacts.wall);
        }
    }

    /// #707: sub-epsilon motion in empty space still reaches its destination,
    /// including at a jump apex with zero blocked-motion tolerance.
    #[wasm_bindgen_test(unsupported = test)]
    fn tiny_unobstructed_motion_is_not_reported_blocked() {
        let body = aabb(0.0, 0.0, 0.5, 0.5);
        let set = ColliderSet::new(1.0);
        let config = settings(Vec2::Y, 0.0, 0.1, 0.7, 0.0);
        for delta in [Vec2::new(0.0, -1e-8), Vec2::new(5e-8, 1e-8)] {
            let (moved, contacts) = mv(body, delta, &set, &config);
            assert_eq!(moved, delta, "empty space must allow the entire motion");
            assert!(!contacts.down_blocked);
            assert!(!contacts.up_blocked);
        }
    }

    /// Tiny motion still sweeps against geometry rather than tunnelling
    /// through it merely because it is below `f32::EPSILON` in world units.
    #[wasm_bindgen_test(unsupported = test)]
    fn tiny_motion_still_contacts_a_nearby_surface() {
        let body = aabb(0.0, 0.0, 1e-9, 1e-9);
        let floor = aabb(0.0, -5e-9, 1e-9, 1e-9);
        let mut set = ColliderSet::new(1e-8);
        set.insert(floor.collider(ColliderKind::Solid));
        let config = settings(Vec2::Y, 0.0, 0.0, 0.7, 0.0);
        let (moved, contacts) = mv(body, Vec2::new(0.0, -1e-8), &set, &config);
        assert!(contacts.floor);
        assert!(contacts.down_blocked);
        assert!((moved.y + 3e-9).abs() < 1e-15, "moved {moved:?}");
        assert!(!body.translated(moved).overlaps(&floor));
    }

    /// #706: a floor touched exactly at the end of the motion, on a grid-cell
    /// boundary, is still met, in either axis convention.
    #[wasm_bindgen_test(unsupported = test)]
    fn end_contact_on_a_cell_boundary_keeps_the_skin_gap() {
        for sign in [-1.0, 1.0] {
            let body = aabb(0.0, sign * 76.701_805, 0.5, 0.5);
            let floor = aabb(0.0, sign * 56.5, 50.0, 0.5);
            let delta = Vec2::new(0.0, -sign * 19.201_805);
            let config = settings(Vec2::new(0.0, sign), 0.01, 0.1, 0.7, 0.0);
            let set = set_with(&[(floor, ColliderKind::Solid)]);

            let (moved, contacts) = mv(body, delta, &set, &config);
            assert!(contacts.floor, "missed end contact with up={sign}");
            let gap = (body.translated(moved).center.y - floor.center.y).abs() - 1.0;
            assert!((gap - 0.01).abs() < 1e-5, "skin gap was {gap}");
        }
    }

    /// #249: the blocked flags compare requested against achieved motion
    /// along `up`; a move that lands exactly at its requested distance is
    /// not blocked, one that falls short by more than `block_epsilon` is.
    #[wasm_bindgen_test(unsupported = test)]
    fn blocked_flags_need_a_shortfall_beyond_the_epsilon() {
        let config = settings(Vec2::Y, 0.0, 0.1, 0.7, 0.0);
        // Floor top at y = -2, ceiling bottom at y = 2.
        let set = set_with(&[
            (aabb(0.0, -3.0, 1.0, 1.0), ColliderKind::Solid),
            (aabb(0.0, 3.0, 1.0, 1.0), ColliderKind::Solid),
        ]);
        let body = aabb(0.0, 0.0, 1.0, 1.0);
        let (moved, contacts) = mv(body, Vec2::new(0.0, -1.0), &set, &config);
        assert_eq!(moved, Vec2::new(0.0, -1.0));
        assert!(contacts.floor);
        assert!(!contacts.down_blocked, "landed exactly where asked");
        let (_, contacts) = mv(body, Vec2::new(0.0, -5.0), &set, &config);
        assert!(contacts.down_blocked);
        let (moved, contacts) = mv(body, Vec2::new(0.0, 1.0), &set, &config);
        assert_eq!(moved, Vec2::new(0.0, 1.0));
        assert!(contacts.ceiling);
        assert!(!contacts.up_blocked, "rose exactly as far as asked");
        let (_, contacts) = mv(body, Vec2::new(0.0, 5.0), &set, &config);
        assert!(contacts.up_blocked);
    }

    /// Falling onto a floor must stop the body exactly one skin above the
    /// surface and report both the floor contact and the blocked descent. A
    /// back-off on the wrong axis, or none at all, moves the resting height.
    #[wasm_bindgen_test(unsupported = test)]
    fn landing_rests_one_skin_above_the_floor() {
        let set = set_with(&[(aabb(0.0, 0.0, 5.0, 0.5), ColliderKind::Solid)]);
        let (effective, contacts) = mv(
            aabb(0.0, 2.0, 0.5, 0.5),
            Vec2::new(0.0, -3.0),
            &set,
            &config(Vec2::Y),
        );

        // Floor top 0.5 + body half 0.5 + skin.
        let rest = 2.0 + effective.y;
        assert!((rest - (1.0 + SKIN)).abs() < 1e-4, "rested at {rest}");
        assert!(contacts.floor && contacts.down_blocked);
        assert!(!contacts.ceiling && !contacts.wall);
        assert_eq!(contacts.last_floor_normal, Vec2::Y);
        assert_eq!(contacts.last_floor_id, Some(0));
    }

    /// Jumping into a ceiling must stop the body and report the head-bump. A
    /// normal signed the wrong way would classify this as a floor and leave
    /// the caller thinking it had landed.
    #[wasm_bindgen_test(unsupported = test)]
    fn head_bump_stops_below_the_ceiling() {
        let set = set_with(&[(aabb(0.0, 0.0, 5.0, 0.5), ColliderKind::Solid)]);
        let (effective, contacts) = mv(
            aabb(0.0, -2.0, 0.5, 0.5),
            Vec2::new(0.0, 3.0),
            &set,
            &config(Vec2::Y),
        );

        let rest = -2.0 + effective.y;
        assert!((rest - (-1.0 - SKIN)).abs() < 1e-4, "rested at {rest}");
        assert!(contacts.ceiling && contacts.up_blocked);
        assert!(!contacts.floor);
        assert_eq!(contacts.last_ceiling_normal, Vec2::NEG_Y);
        assert_eq!(contacts.last_ceiling_id, Some(0));
    }

    /// Walking diagonally into a wall must stop the horizontal motion a skin
    /// short and spend all of the vertical motion. Without the second pass
    /// the vertical motion is thrown away.
    #[wasm_bindgen_test(unsupported = test)]
    fn wall_blocks_one_axis_and_the_slide_keeps_the_other() {
        let set = set_with(&[(aabb(2.0, 0.0, 0.5, 5.0), ColliderKind::Solid)]);
        let (effective, contacts) = mv(
            aabb(0.0, 0.0, 0.5, 0.5),
            Vec2::new(3.0, 1.0),
            &set,
            &config(Vec2::Y),
        );

        // Body right edge 0.5 to wall left edge 1.5, less the skin.
        assert!((effective.x - 0.99).abs() < 1e-4, "x was {}", effective.x);
        // Contact at t = 1/3; backing off 0.01 in x applies (0.99, 0.33) and
        // leaves (2.01, 0.67), whose part along the wall, (0, 0.67), the
        // slide keeps: y = 0.33 + 0.67 = 1.
        assert!((effective.y - 1.0).abs() < 1e-4, "y was {}", effective.y);
        assert!(contacts.wall);
        assert_eq!(contacts.last_wall_id, Some(0));
        assert!(!contacts.floor && !contacts.ceiling);
    }

    /// #632: backing off a wall contact must stay on the tested diagonal.
    /// The ledge is cleared at x = 0.453125 before its top is reached at
    /// y = -0.46875. Backing off x alone instead embeds the body in it.
    #[wasm_bindgen_test(unsupported = test)]
    fn diagonal_skin_back_off_does_not_enter_a_ledge_the_sweep_cleared() {
        let body = aabb(0.0, 0.0, 0.5, 0.5);
        let wall = Aabb::from_min_max(Vec2::new(1.0, -2.0), Vec2::new(2.0, 2.0));
        let ledge = Aabb::from_min_max(Vec2::new(-2.0, -2.0), Vec2::new(-0.046_875, -0.96875));
        let set = set_with(&[(wall, ColliderKind::Solid), (ledge, ColliderKind::Solid)]);
        let config = settings(Vec2::Y, 0.125, 0.0, 0.7, 1e-4);

        let (effective, contacts) = mv(body, Vec2::new(1.0, -1.0), &set, &config);
        let moved = body.translated(effective);
        assert!(!moved.overlaps(&ledge), "ended inside ledge: {moved:?}");
        assert!(!moved.overlaps(&wall), "ended inside wall: {moved:?}");
        // Contact is at (0.5, -0.5), so leaving a 0.125 x-gap along the
        // diagonal stops at (0.375, -0.375). The slide then finds the ledge
        // only 0.09375 below the body's bottom, inside the skin: no advance.
        assert_eq!(effective, Vec2::new(0.375, -0.375));
        assert!(contacts.wall && contacts.floor);
    }

    /// #632: a diagonal ground probe must also remain on the swept segment.
    /// With diagonal `up`, the wall is floor-classified; backing off only x
    /// places the body below the ledge's top and inside its right edge.
    #[wasm_bindgen_test(unsupported = test)]
    fn diagonal_ground_snap_stays_clear_of_a_ledge_beside_its_probe() {
        let body = aabb(0.0, 0.0, 0.5, 0.5);
        let surface = Aabb::from_min_max(Vec2::new(1.0, -2.0), Vec2::new(2.0, 2.0));
        let ledge = Aabb::from_min_max(Vec2::new(-2.0, -2.0), Vec2::new(-0.046_875, -0.96875));
        let set = set_with(&[(surface, ColliderKind::Solid), (ledge, ColliderKind::Solid)]);
        let config = settings(Vec2::new(-1.0, 1.0), 0.125, 2.0f32.sqrt(), 0.7, 1e-4);

        let (snapped, contacts) = snap(body, &set, &config);
        let moved = body.translated(snapped);
        assert!(!moved.overlaps(&ledge), "snapped inside ledge: {moved:?}");
        assert!(snapped.abs_diff_eq(Vec2::new(0.375, -0.375), f32::EPSILON));
        assert!(contacts.floor);
    }

    /// Running down onto a floor keeps all of its horizontal travel: the
    /// motion the skin back-off did not apply turns along the floor too, so
    /// landing does not cost a running body distance (the floor rule, #915).
    /// The vertical travel stops a skin above the floor.
    #[wasm_bindgen_test(unsupported = test)]
    fn landing_while_running_keeps_all_its_horizontal_travel() {
        let set = set_with(&[(aabb(0.0, 0.0, 10.0, 0.5), ColliderKind::Solid)]);
        let (effective, contacts) = mv(
            aabb(0.0, 2.0, 0.5, 0.5),
            Vec2::new(2.0, -3.0),
            &set,
            &config(Vec2::Y),
        );

        assert!(contacts.floor);
        // Asked for 2 across; before the floor rule the back-off cost
        // 0.01 * 2/3 of it (x = 299/150).
        assert!((effective.x - 2.0).abs() < 1e-6, "x was {}", effective.x);
        // Floor top 0.5 + body half 0.5 + skin.
        assert!(
            (2.0 + effective.y - 1.01).abs() < 1e-6,
            "y was {}",
            effective.y
        );
    }

    /// Among several colliders the earliest contact wins, not the first one
    /// visited. The lower floor is inserted first, so a search that keeps its
    /// first hit drops the body straight through the upper one.
    #[wasm_bindgen_test(unsupported = test)]
    fn the_earliest_contact_wins_over_visit_order() {
        let set = set_with(&[
            (aabb(0.0, -4.0, 5.0, 0.5), ColliderKind::Solid),
            (aabb(0.0, 0.0, 5.0, 0.5), ColliderKind::Solid),
        ]);
        let (effective, contacts) = mv(
            aabb(0.0, 2.0, 0.5, 0.5),
            Vec2::new(0.0, -6.0),
            &set,
            &config(Vec2::Y),
        );

        let rest = 2.0 + effective.y;
        assert!((rest - (1.0 + SKIN)).abs() < 1e-4, "rested at {rest}");
        assert!(contacts.floor);
        assert_eq!(contacts.last_floor_id, Some(1));
    }

    /// A contact reached exactly at the end of the delta must still be
    /// reported. Seeding the search with `t = 1` instead of "no hit yet"
    /// leaves the body flush against the floor with no contact recorded.
    #[wasm_bindgen_test(unsupported = test)]
    fn contact_exactly_at_the_end_of_the_delta_is_reported() {
        let set = set_with(&[(aabb(0.0, 0.0, 5.0, 0.5), ColliderKind::Solid)]);
        // Contact happens when the body centre reaches y = 1: exactly t = 1.
        let (effective, contacts) = mv(
            aabb(0.0, 2.0, 0.5, 0.5),
            Vec2::new(0.0, -1.0),
            &set,
            &config(Vec2::Y),
        );

        assert!(contacts.floor && contacts.down_blocked);
        assert!(
            (effective.y - (-1.0 + SKIN)).abs() < 1e-4,
            "y was {}",
            effective.y
        );
    }

    /// Backing off must never push the body backwards. Moving 0.003 into a
    /// surface with a 0.01 skin leaves no room, so the move must collapse to
    /// zero rather than turning into motion away from the wall.
    #[wasm_bindgen_test(unsupported = test)]
    fn the_skin_back_off_never_reverses_the_move() {
        let set = set_with(&[(aabb(0.0, 0.0, 0.5, 0.5), ColliderKind::Solid)]);
        let (effective, contacts) = mv(
            aabb(-1.003, 0.0, 0.5, 0.5),
            Vec2::new(0.006, 0.0),
            &set,
            &config(Vec2::Y),
        );

        assert!(contacts.wall);
        assert!(effective.x >= 0.0, "moved backwards: {}", effective.x);
        assert!(effective.x <= 0.003, "moved past contact: {}", effective.x);
    }

    /// Sensors must never block, however squarely the body runs into them.
    #[wasm_bindgen_test(unsupported = test)]
    fn sensors_do_not_block() {
        let set = set_with(&[
            (aabb(0.0, 0.0, 5.0, 0.5), ColliderKind::Sensor),
            (aabb(0.0, -1.5, 5.0, 0.5), ColliderKind::Sensor),
        ]);
        let (effective, contacts) = mv(
            aabb(0.0, 2.0, 0.5, 0.5),
            Vec2::new(0.0, -3.0),
            &set,
            &config(Vec2::Y),
        );

        assert!((effective.y + 3.0).abs() < 1e-6, "y was {}", effective.y);
        assert!(!contacts.floor && !contacts.wall && !contacts.down_blocked);
    }

    /// A one-way platform blocks a landing on its top face and nothing else:
    /// a body rising through it must pass clean through.
    #[wasm_bindgen_test(unsupported = test)]
    fn one_way_blocks_only_a_landing_from_above() {
        let set = set_with(&[(aabb(0.0, 0.0, 5.0, 0.25), ColliderKind::OneWay)]);

        let (effective, contacts) = mv(
            aabb(0.0, -2.0, 0.5, 0.5),
            Vec2::new(0.0, 4.0),
            &set,
            &config(Vec2::Y),
        );
        assert!(!contacts.ceiling && !contacts.up_blocked);
        assert!((effective.y - 4.0).abs() < 1e-6, "y was {}", effective.y);

        let (_, contacts) = mv(
            aabb(0.0, 2.0, 0.5, 0.5),
            Vec2::new(0.0, -3.0),
            &set,
            &config(Vec2::Y),
        );
        assert!(contacts.floor && contacts.down_blocked);
    }

    /// A one-way platform blocks motion into its floor face, not motion
    /// against a tilted `up`. Here `(1, -0.1)` descends onto the top face
    /// while rising along `up`, and `(-1, 0)` from within the landing margin
    /// runs along the face while descending along `up`.
    #[wasm_bindgen_test(unsupported = test)]
    fn one_way_platforms_with_a_tilted_up_block_motion_into_the_top_face() {
        let platform = aabb(0.0, 0.0, 5.0, 0.25);
        let set = set_with(&[(platform, ColliderKind::OneWay)]);
        let config = config(Vec2::new(0.2, 1.0));

        let above = aabb(0.0, 0.8, 0.5, 0.5);
        let (effective, contacts) = mv(above, Vec2::new(1.0, -0.1), &set, &config);
        assert!(
            !above.translated(effective).overlaps(&platform),
            "fell into the platform: {effective:?}"
        );
        assert!(contacts.floor);

        // Within the skin of the top face, as a resolved landing leaves it.
        let resting = aabb(0.0, 0.745, 0.5, 0.5);
        let (effective, _) = mv(resting, Vec2::new(-1.0, 0.0), &set, &config);
        assert_eq!(effective, Vec2::new(-1.0, 0.0));
    }

    /// A non-finite delta must resolve to no motion at all. Passing it
    /// through asks the world for an unbounded region and hands the caller a
    /// NaN position.
    #[wasm_bindgen_test(unsupported = test)]
    fn non_finite_delta_moves_nothing() {
        let set = set_with(&[(aabb(0.0, 0.0, 5.0, 0.5), ColliderKind::Solid)]);
        for delta in [Vec2::new(f32::NAN, -1.0), Vec2::new(0.0, f32::NEG_INFINITY)] {
            let (effective, contacts) = mv(aabb(0.0, 2.0, 0.5, 0.5), delta, &set, &config(Vec2::Y));
            assert_eq!(effective, Vec2::ZERO);
            assert!(!contacts.floor && !contacts.down_blocked);
        }
    }

    /// The snap distance is a parameter, not a constant: the same 1 px gap
    /// must be bridged by a 2 px probe and missed by a half-pixel one.
    #[wasm_bindgen_test(unsupported = test)]
    fn snap_reaches_exactly_as_far_as_it_is_configured_to() {
        let set = set_with(&[(aabb(0.0, 0.0, 5.0, 0.5), ColliderKind::Solid)]);
        let body = aabb(0.0, 1.0 + 1.0 / 32.0, 0.5, 0.5);

        let (snapped, contacts) = snap(body, &set, &config(Vec2::Y));
        assert!(contacts.floor, "a 2 px probe must bridge a 1 px gap");
        assert!(snapped.y < 0.0, "snap pulls the body toward the floor");
        assert_eq!(contacts.last_floor_normal, Vec2::Y);

        let short = settings(Vec2::Y, SKIN, 0.5 / 32.0, 0.7, 0.0001);
        let (snapped, contacts) = snap(body, &set, &short);
        assert!(!contacts.floor, "a half-pixel probe must not reach");
        assert_eq!(snapped, Vec2::ZERO);
    }

    /// Snapping treats a one-way platform exactly like its landing face: it
    /// grounds a body hovering over the top, and grounds nothing when the
    /// body is under the platform.
    #[wasm_bindgen_test(unsupported = test)]
    fn snap_grounds_on_a_one_way_top_but_not_from_under_it() {
        let set = set_with(&[(aabb(0.0, 0.0, 5.0, 0.25), ColliderKind::OneWay)]);

        // Platform top 0.25 + body half 0.5, hovering a pixel above it.
        let (snapped, contacts) = snap(
            aabb(0.0, 0.75 + 1.0 / 32.0, 0.5, 0.5),
            &set,
            &config(Vec2::Y),
        );
        assert!(contacts.floor, "a one-way top still grounds a landing");
        assert!(snapped.y < 0.0);

        // Body top just below the platform: a downward probe meets no floor.
        let (snapped, contacts) = snap(aabb(0.0, -1.0, 0.5, 0.5), &set, &config(Vec2::Y));
        assert!(!contacts.floor);
        assert_eq!(snapped, Vec2::ZERO);
    }

    /// The same geometry mirrored into a y-down world must classify the same
    /// way. Anything that reads a raw `y` instead of projecting onto `up`
    /// swaps floor and ceiling here.
    #[wasm_bindgen_test(unsupported = test)]
    fn y_down_worlds_classify_floors_and_ceilings_the_same() {
        let config = config(Vec2::NEG_Y);
        let set = set_with(&[(aabb(0.0, 0.0, 5.0, 0.5), ColliderKind::Solid)]);

        // "Above" in a y-down world is smaller y; falling is +y.
        let (effective, contacts) = mv(
            aabb(0.0, -2.0, 0.5, 0.5),
            Vec2::new(0.0, 3.0),
            &set,
            &config,
        );
        let rest = -2.0 + effective.y;
        assert!((rest - (-1.0 - SKIN)).abs() < 1e-4, "rested at {rest}");
        assert!(contacts.floor && contacts.down_blocked);
        assert!(!contacts.ceiling && !contacts.up_blocked);
        assert_eq!(contacts.last_floor_normal, Vec2::NEG_Y);

        let (_, contacts) = mv(
            aabb(0.0, 2.0, 0.5, 0.5),
            Vec2::new(0.0, -3.0),
            &set,
            &config,
        );
        assert!(contacts.ceiling && contacts.up_blocked);
        assert!(!contacts.floor && !contacts.down_blocked);
        assert_eq!(contacts.last_ceiling_normal, Vec2::Y);
    }

    /// One-way platforms and ground snapping must mirror into a y-down world
    /// too: the passable side is the one facing away from `up`, and the probe
    /// runs along `-up`.
    #[wasm_bindgen_test(unsupported = test)]
    fn y_down_worlds_mirror_one_way_and_snapping() {
        let config = config(Vec2::NEG_Y);
        let set = set_with(&[(aabb(0.0, 0.0, 5.0, 0.25), ColliderKind::OneWay)]);

        let (effective, contacts) = mv(
            aabb(0.0, 2.0, 0.5, 0.5),
            Vec2::new(0.0, -4.0),
            &set,
            &config,
        );
        assert!(!contacts.ceiling);
        assert!((effective.y + 4.0).abs() < 1e-6, "y was {}", effective.y);

        let (_, contacts) = mv(
            aabb(0.0, -2.0, 0.5, 0.5),
            Vec2::new(0.0, 3.0),
            &set,
            &config,
        );
        assert!(contacts.floor && contacts.down_blocked);

        // Resting a pixel above the platform's up-facing side, which is at
        // y = -0.25 in a y-down world.
        let (snapped, contacts) = snap(aabb(0.0, -0.75 - 1.0 / 32.0, 0.5, 0.5), &set, &config);
        assert!(contacts.floor, "the probe must run along -up, toward +y");
        assert!(snapped.y > 0.0, "snap pulls the body toward the platform");
    }

    /// #315: a body one float step inside a wall (rounding at a contact)
    /// cannot move deeper or through it; the motion along the wall survives.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_body_one_float_step_inside_a_wall_does_not_pass_through() {
        let wall = aabb(2.5, 0.0, 0.5, 5.0);
        let set = set_with(&[(wall, ColliderKind::Solid)]);
        // Right edge at the float just past the wall's left edge, x = 2.
        let body = aabb(2.0f32.next_up() - 0.5, 0.0, 0.5, 0.5);
        assert!(body.overlaps(&wall));
        let (effective, contacts) = mv(body, Vec2::new(3.0, 1.0), &set, &config(Vec2::Y));
        assert!(effective.x <= 0.0, "moved {} into the wall", effective.x);
        assert!((effective.y - 1.0).abs() < 1e-6, "slid {}", effective.y);
        assert!(contacts.wall);
    }

    /// #427: a body resting on a floor at coordinates that round (its bottom
    /// edge equals the floor's top edge in world coordinates) stays on it when
    /// it moves down, and snapping finds the floor.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_body_exactly_touching_a_floor_at_rounding_coordinates_stays_on_it() {
        let floor = aabb(1.090_340_4, 4.337_375_6, 50.0, 0.125);
        let set = set_with(&[(floor, ColliderKind::Solid)]);
        let body = aabb(1.090_340_4, 4.711_776_3, 0.4, 0.249_400_84);
        assert_eq!(
            (body.center.y - body.half.y).to_bits(),
            (floor.center.y + floor.half.y).to_bits()
        );
        let (effective, contacts) = mv(body, Vec2::new(0.0, -3.0), &set, &config(Vec2::Y));
        assert!(effective.y >= 0.0, "fell {}", effective.y);
        assert!(contacts.floor && contacts.down_blocked);
        let (_, contacts) = snap(body, &set, &config(Vec2::Y));
        assert!(contacts.floor, "snapping finds the floor it rests on");
    }

    /// #315: an embedded body is still free to move out of the collider.
    #[wasm_bindgen_test(unsupported = test)]
    fn an_embedded_body_can_move_out() {
        let set = set_with(&[(aabb(2.5, 0.0, 0.5, 5.0), ColliderKind::Solid)]);
        let (effective, _) = mv(
            aabb(1.75, 0.0, 0.5, 0.5),
            Vec2::new(-1.0, 0.0),
            &set,
            &config(Vec2::Y),
        );
        assert_eq!(effective, Vec2::new(-1.0, 0.0));
    }

    /// #315: a body inside a one-way platform (part-way through a jump) that
    /// starts falling drops through it rather than landing inside it.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_body_inside_a_one_way_platform_falls_through() {
        let set = set_with(&[(aabb(0.0, 0.0, 5.0, 0.25), ColliderKind::OneWay)]);
        let (effective, contacts) = mv(
            aabb(0.0, 0.5, 0.5, 0.5),
            Vec2::new(0.0, -2.0),
            &set,
            &config(Vec2::Y),
        );
        assert_eq!(effective, Vec2::new(0.0, -2.0));
        assert!(!contacts.floor);
    }

    /// #315: a body rounded one float step into a one-way platform's top
    /// lands on it instead of falling through.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_body_one_float_step_into_a_one_way_platform_lands() {
        let platform = aabb(0.0, 0.0, 5.0, 0.25);
        let set = set_with(&[(platform, ColliderKind::OneWay)]);
        let body = aabb(0.0, 0.75f32.next_down(), 0.5, 0.5);
        assert!(body.overlaps(&platform));
        let (effective, contacts) = mv(body, Vec2::new(0.0, -2.0), &set, &config(Vec2::Y));
        assert!(effective.y >= 0.0, "fell {}", effective.y);
        assert!(contacts.floor && contacts.down_blocked);
    }

    /// A layer mask leaves a wall out of the move: masked, the body walks
    /// through it; unmasked, it stops a skin short.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_layer_mask_leaves_a_wall_out_of_the_move() {
        let mut set = ColliderSet::new(1.0);
        set.insert(
            aabb(2.0, 0.0, 0.5, 5.0)
                .collider(ColliderKind::Solid)
                .with_layers(0b10),
        );
        let body = aabb(0.0, 0.0, 0.5, 0.5);
        let delta = Vec2::new(3.0, 0.0);
        let (through, _) = slide(
            &body.shape(),
            body.center,
            delta,
            &set,
            0b01,
            &config(Vec2::Y),
        )
        .unwrap();
        assert_eq!(through, delta);
        let (stopped, contacts) = slide(
            &body.shape(),
            body.center,
            delta,
            &set,
            0b11,
            &config(Vec2::Y),
        )
        .unwrap();
        assert!((stopped.x - 0.99).abs() < 1e-4, "x was {}", stopped.x);
        assert!(contacts.wall);
    }

    fn block3(id: u64, center: Vec3, half: Vec3) -> Collider<Vec3> {
        Collider::new(id, Shape::Box { half }, center)
    }

    /// Three slides in 3D, worked by hand with a skin of 0.25. A unit cube at
    /// the origin moves by (4, -4, 4) into a corner: a floor whose top is at
    /// y = -2.5, a wall whose face is at x = 3.5 and one at z = 3.875.
    /// Pass 1 meets the floor first, at t = 2/4 = 0.5 (the walls at 0.75
    /// and 0.84375); backing off 0.25 along y is 0.0625 of the motion, so
    /// the body moves (1.75, -1.75, 1.75) and leaves (2.25, -2.25, 2.25),
    /// which the floor turns into (2.25, 0, 2.25). Pass 2 meets the x wall
    /// after 1.25 of 2.25 (t = 5/9, the z wall at 13/18), backs off 0.25 of
    /// 2.25 to t = 4/9, moves (1, 0, 1), and slides on with what it left,
    /// (1.25, 0, 1.25), along the wall: (0, 0, 1.25). Pass 3 meets the z
    /// wall after 0.625 of 1.25 and backs off to 0.375. The body ends at
    /// (2.75, -1.75, 3.125), a skin from each of the three faces.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_body_pushed_into_a_corner_slides_three_times() {
        let world = [
            block3(1, Vec3::new(0.0, -3.0, 0.0), Vec3::new(10.0, 0.5, 10.0)),
            block3(2, Vec3::new(4.0, 3.75, 0.0), Vec3::new(0.5, 6.25, 10.0)),
            block3(3, Vec3::new(0.0, 3.75, 4.375), Vec3::new(10.0, 6.25, 0.5)),
        ];
        let config = settings(Vec3::Y, 0.25, 0.0, 0.7, 1e-4);
        let body = Shape::Box {
            half: Vec3::splat(0.5),
        };
        let (moved, contacts) = slide(
            &body,
            Vec3::ZERO,
            Vec3::new(4.0, -4.0, 4.0),
            &world[..],
            ALL_LAYERS,
            &config,
        )
        .unwrap();
        assert_eq!((moved.x, moved.y), (2.75, -1.75));
        assert!((moved.z - 3.125).abs() < 1e-6, "z was {}", moved.z);
        assert!(contacts.floor && contacts.wall);
        assert_eq!(contacts.last_floor_id, Some(1));
        assert_eq!(contacts.last_wall_id, Some(3));
    }

    /// A tie between axes goes to the axis most along `up`. A cube falling
    /// by (4, -4, 0) toward a ledge whose corner is one unit off on x and on
    /// y enters both at t = 0.25, and lands (y-up). The same scene with y and
    /// z swapped, in a z-up world, must land as well: breaking the tie y,
    /// then x, then z would hand it to the x face, a wall.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_corner_arrival_lands_whichever_axis_is_up() {
        let swap = |v: Vec3| Vec3::new(v.x, v.z, v.y);
        let body = Shape::Box {
            half: Vec3::splat(0.5),
        };
        for up in [Vec3::Y, Vec3::Z] {
            let place = |v: Vec3| if up == Vec3::Z { swap(v) } else { v };
            let ledge = [block3(
                1,
                place(Vec3::new(2.0, -2.0, 0.0)),
                place(Vec3::new(0.5, 0.5, 5.0)),
            )];
            let config = settings(up, 0.01, 0.1, 0.7, 1e-4);
            let (_, contacts) = slide(
                &body,
                Vec3::ZERO,
                place(Vec3::new(4.0, -4.0, 0.0)),
                &ledge[..],
                ALL_LAYERS,
                &config,
            )
            .unwrap();
            assert!(contacts.floor, "up {up}: {contacts:?}");
            assert_eq!(contacts.last_floor_normal, up);
            assert!(!contacts.wall, "up {up}");
        }
    }

    /// A unit body and a wall whose face is at x = 1, deep along every other
    /// axis, in 2D and 3D.
    fn beside_a_wall<V: Vector>() -> (Shape<V>, [Collider<V>; 1]) {
        let mut half = V::ZERO;
        let mut wall_half = V::ZERO;
        let mut wall_at = V::ZERO;
        for axis in 0..V::AXES {
            half[axis] = 0.5;
            wall_half[axis] = 50.0;
        }
        wall_half[0] = 0.5;
        wall_at[0] = 1.5;
        let wall = Collider::new(1, Shape::Box { half: wall_half }, wall_at);
        (Shape::Box { half }, [wall])
    }

    /// A body pushed into a wall at 5 units a second (1/12 of a unit a
    /// step) while it falls 0.1 a step, starting 0.05 from the wall, so the
    /// first step meets it partway and every later one at the skin. Every
    /// step it falls exactly the 0.1 asked for, and never passes the wall.
    /// Oracle: the requirement (pressing into a wall takes nothing from the
    /// motion along it) and geometry (the face at x = 1). Before the fix a
    /// step from the skin fell 0.088: the slide kept only the motion after
    /// the contact time, 0.88 of it.
    fn wall_keeps_the_fall<V: Vector>() {
        let (body, wall) = beside_a_wall::<V>();
        let config = settings(space::unit::<V>(1, true), SKIN, SNAP, 0.7, 1e-4);
        let mut delta = V::ZERO;
        delta[0] = 5.0 / 60.0;
        delta[1] = -0.1;
        let mut position = V::ZERO;
        position[0] = 1.0 - 0.5 - 0.05;
        for step in 0..10 {
            let (moved, contacts) =
                slide(&body, position, delta, &wall[..], ALL_LAYERS, &config).unwrap();
            position = position + moved;
            assert!(contacts.wall, "{} step {step}", V::AXES);
            assert!(
                (moved[1] + 0.1).abs() < 1e-6,
                "{}D step {step}: fell {}",
                V::AXES,
                -moved[1]
            );
            assert!(position[0] + 0.5 <= 1.0, "{}D step {step}", V::AXES);
        }
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn a_body_pushed_into_a_wall_falls_exactly_as_far_as_asked() {
        wall_keeps_the_fall::<Vec2>();
        wall_keeps_the_fall::<Vec3>();
    }

    /// A walker standing a skin above a floor (top at y = -0.5) and pushed
    /// into a wall at x = 1 while it walks along it at 3 units a second
    /// on z, starting 0.05 from the wall: every step covers exactly the
    /// 0.05 asked along z, and the body stays clear of both. Oracle: the
    /// requirement and geometry.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_body_pushed_into_a_wall_covers_exactly_its_run_along_it() {
        let (body, [wall]) = beside_a_wall::<Vec3>();
        let floor = block3(2, Vec3::new(0.0, -1.0, 0.0), Vec3::new(50.0, 0.5, 50.0));
        let world = [wall, floor];
        let config = settings(Vec3::Y, SKIN, SNAP, 0.7, 1e-4);
        let delta = Vec3::new(5.0 / 60.0, -20.0 / 3600.0, 0.05);
        let mut position = Vec3::new(0.45, SKIN, 0.0);
        for step in 0..10 {
            let (moved, _) =
                slide(&body, position, delta, &world[..], ALL_LAYERS, &config).unwrap();
            position += moved;
            assert!((moved.z - 0.05).abs() < 1e-6, "step {step}: {moved}");
            assert!(
                position.x + 0.5 <= 1.0 && position.y - 0.5 >= -0.5,
                "step {step}"
            );
        }
    }

    // ----------------------------------------------- a face met again (#990)

    type Wide = [f64; 3];

    fn wide(v: Vec3) -> Wide {
        [f64::from(v.x), f64::from(v.y), f64::from(v.z)]
    }

    #[allow(clippy::cast_possible_truncation)]
    fn narrow(v: Wide) -> Vec3 {
        Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32)
    }

    fn dot64(a: Wide, b: Wide) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    fn cross64(a: Wide, b: Wide) -> Wide {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    /// `a * p + b * q`.
    fn mix64(a: Wide, p: f64, b: Wide, q: f64) -> Wide {
        [0, 1, 2].map(|i| a[i] * p + b[i] * q)
    }

    fn unit64(v: Wide) -> Wide {
        mix64(v, 1.0 / dot64(v, v).sqrt(), v, 0.0)
    }

    /// `v` projected onto the line two faces of normals `a` and `b` meet
    /// in, `a × b`: the crease of physics.md 16, worked in `f64`.
    fn on_crease64(v: Wide, a: Wide, b: Wide) -> Wide {
        let line = cross64(a, b);
        mix64(line, dot64(v, line) / dot64(line, line), line, 0.0)
    }

    fn distance64(a: Vec3, b: Wide) -> f64 {
        let a = wide(a);
        let apart = mix64(a, 1.0, b, -1.0);
        dot64(apart, apart).sqrt()
    }

    /// A uniform draw in `[-1, 1)` from 24 bits of the stream.
    #[allow(clippy::cast_precision_loss)]
    fn signed(rng: &mut SplitMix64) -> f32 {
        (rng.next_u64() >> 40) as f32 / 8_388_608.0 - 1.0
    }

    /// A draw in `[lo, hi)`.
    fn between(rng: &mut SplitMix64, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * (signed(rng) * 0.5 + 0.5)
    }

    /// A direction uniform over the sphere, so tilted on every axis.
    fn tilted(rng: &mut SplitMix64) -> Wide {
        loop {
            let v = wide(Vec3::new(signed(rng), signed(rng), signed(rng)));
            let length = dot64(v, v);
            if (0.01..=1.0).contains(&length) {
                return unit64(v);
            }
        }
    }

    /// `n` a unit in the last place off on two axes, as the convex kernel
    /// reads a face's normal again from another place.
    fn reread(n: Vec3) -> Vec3 {
        Vec3::new(n.x.next_up(), n.y.next_down(), n.z)
    }

    /// #990: a face met again adds no constraint to a slide. Defect: a copy
    /// of the latest face among the earlier ones taken for a face the motion
    /// turns into. Sliding along a tilted face leaves a rounding's worth of
    /// the motion along its normal (along an axis-aligned one, exactly
    /// none), and a face has no crease with itself, so motion that also
    /// pointed into another face stopped instead of following their crease;
    /// and a copy a unit in the last place off gave a crease along a line
    /// rounding chose. Oracles, both physics.md 16. (1) A face met again
    /// adds nothing: with a copy of the latest face before, after and around
    /// another face, or a copy of that other face after it, each the same to
    /// the bit and a unit in the last place off, the motion left is bit for
    /// bit what it is without the copy. (2) The crease worked here in `f64`:
    /// motion into the other face becomes its part along `latest × other`,
    /// and motion out of it is unchanged. The pairs are at least 13° apart
    /// (`|latest × other|² ≥ 0.05`), which bounds the rounding of (2) well
    /// under its `1e-5` of the motion's length. A tenth of the pairs at
    /// least must have what the defect needs, a slide whose rounding points
    /// into its own face while it points into the other (3,935 do).
    #[wasm_bindgen_test(unsupported = test)]
    fn a_face_met_again_adds_no_constraint() {
        const PAIRS: u32 = 20_000;
        let mut rng = SplitMix64::new(0x0990_C1EA);
        let mut exposed = 0;
        for pair in 0..PAIRS {
            let latest64 = tilted(&mut rng);
            let other64 = loop {
                let other = tilted(&mut rng);
                let line = cross64(latest64, other);
                if dot64(line, line) >= 0.05 {
                    break other;
                }
            };
            let (latest, other) = (narrow(latest64), narrow(other64));
            let motion = Vec3::new(signed(&mut rng), signed(&mut rng), signed(&mut rng));
            // The motion a pass hands on: slid along the face it met.
            let slid = space::reject(motion, latest);
            let length = f64::from(slid.length());
            let into = dot64(wide(slid), wide(other));
            if into.abs() < 1e-5 * length {
                // Too near the other face's plane for `f32` to say which
                // side: either answer is right.
                continue;
            }

            let alone = clear_of(slid, latest, &[other]);
            if into < 0.0 {
                let expected = on_crease64(wide(slid), wide(latest), wide(other));
                assert!(
                    distance64(alone, expected) <= 1e-5 * length,
                    "pair {pair}: {slid} along {latest} into {other} left {alone}, \
                     expected {expected:?}"
                );
                exposed += u32::from(space::dot(slid, latest) < 0.0);
            } else {
                assert_eq!(alone, slid, "pair {pair}: nothing to turn from");
            }

            for (again, what) in [(latest, "the same"), (reread(latest), "read again")] {
                for earlier in [&[again, other][..], &[other, again], &[again, other, again]] {
                    assert_eq!(
                        clear_of(slid, latest, earlier),
                        alone,
                        "pair {pair}: the latest face {latest}, {what} among {earlier:?}, \
                         constrained {slid}"
                    );
                }
            }
            for again in [other, reread(other)] {
                assert_eq!(
                    clear_of(slid, latest, &[other, again]),
                    alone,
                    "pair {pair}: {other} met again as {again} constrained {slid}"
                );
            }
        }
        assert!(
            exposed > PAIRS / 10,
            "only {exposed} pairs expose the defect"
        );
    }

    // ------------------------------------- a turn along a way out (#1014)

    /// #1014: a turn along a face a body overlaps never goes into it.
    /// Defect: the turn's rounding left a few units in the last place of the
    /// motion into the face's normal, which the overlap's rule (no motion
    /// deeper, however little) met again where the body stood, every pass;
    /// and the hazard of a fix, a lift that is more than rounding. Oracles:
    /// physics.md 13 and 19 (an overlapping body moves out or along, never
    /// deeper) in exact arithmetic (each product of two `f32` is exact in
    /// `f64`), and the requirement that the lift is rounding: no more than
    /// 16 units in the last place of the motion before the turn, on the one
    /// axis the normal is largest along. Motions of every size from 2^-20 to
    /// 2^20 are turned along random tilted faces. A body that is not inside
    /// what it met keeps its turn to the bit, and so does a turn along an
    /// axis-aligned face, which leaves exactly nothing along it. A tenth of
    /// the turns at least must go into the face as rounded (about half do).
    #[wasm_bindgen_test(unsupported = test)]
    #[allow(clippy::cast_possible_truncation)]
    fn a_turn_along_a_face_the_body_is_inside_never_goes_into_it() {
        const TURNS: u32 = 20_000;
        let met = |normal, inside| Met {
            hit: Hit {
                t: 0.0,
                normal,
                id: 1,
            },
            on_floor_face: false,
            inside,
        };
        let mut rng = SplitMix64::new(0x1014_0A7E);
        let mut exposed = 0;
        for turn in 0..TURNS {
            let normal = narrow(tilted(&mut rng));
            let size = 2f32.powi(between(&mut rng, -20.0, 20.0) as i32);
            let motion = Vec3::new(signed(&mut rng), signed(&mut rng), signed(&mut rng)) * size;
            let slid = space::reject(motion, normal);
            assert_eq!(leaving(slid, &met(normal, false)), slid, "turn {turn}");
            let out = leaving(slid, &met(normal, true));
            let (before, after) = (wide(slid), wide(out));
            exposed += u32::from(dot64(before, wide(normal)) < 0.0);
            assert!(
                dot64(after, wide(normal)) >= 0.0,
                "turn {turn}: {slid} along {normal} left {out}, {} into it",
                -dot64(after, wide(normal))
            );
            let largest = (0..3).fold(0, |best, axis| {
                if normal[axis].abs() > normal[best].abs() {
                    axis
                } else {
                    best
                }
            });
            let unit = f64::from(f32::EPSILON * space::largest_abs(motion));
            for axis in 0..3 {
                let lift = (after[axis] - before[axis]).abs();
                let allowed = if axis == largest { 16.0 * unit } else { 0.0 };
                assert!(
                    lift <= allowed,
                    "turn {turn}: {slid} along {normal} lifted to {out}"
                );
            }
        }
        assert!(
            exposed > TURNS / 10,
            "only {exposed} turns expose the defect"
        );
        for normal in [Vec3::Y, Vec3::NEG_X, Vec3::Z] {
            let slid = space::reject(Vec3::new(0.3, -0.7, 0.2), normal);
            assert_eq!(leaving(slid, &met(normal, true)), slid, "{normal}");
        }
        assert_eq!(leaving(Vec3::ZERO, &met(Vec3::Y, true)), Vec3::ZERO);
    }

    /// The other side of [`SAME_FACE`]: faces two degrees apart are two
    /// faces (physics.md 16 takes normals for one face's within `1e-4` by
    /// their dot product, 0.81°), so motion slid along one and into the
    /// other follows their crease. Defect: a tolerance so wide that a
    /// shallow corner is taken for one face and the motion left runs into
    /// its other side. Oracle: geometry. `other` is `latest` turned two
    /// degrees about `across`, so the faces meet along `across`, and of a
    /// motion along `latest`'s face, `run` along `across` and one unit
    /// toward the other face (`sin 2° = 0.035` into it), `across * run` is
    /// left. The faces meet at `sin² 2° = 1.2e-3`, which costs the
    /// projection three digits, so it is held to `1e-3` of the motion's
    /// length; left unturned it is off by the whole unit.
    #[wasm_bindgen_test(unsupported = test)]
    fn faces_two_degrees_apart_still_have_a_crease() {
        let latest64 = unit64([0.3, 0.8, 0.52]);
        let across = unit64(cross64(latest64, [1.0, 0.0, 0.0]));
        // Along `latest`'s face, square to the crease.
        let toward = cross64(across, latest64);
        let (sin, cos) = 2.0f64.to_radians().sin_cos();
        let other64 = mix64(latest64, cos, toward, sin);
        let (latest, other) = (narrow(latest64), narrow(other64));
        for run in [0.5, -0.25] {
            let motion = narrow(mix64(mix64(across, run, toward, -1.0), 1.0, latest64, -0.7));
            let slid = space::reject(motion, latest);
            let length = f64::from(slid.length());
            let left = clear_of(slid, latest, &[other]);
            let expected = mix64(across, run, across, 0.0);
            assert!(
                distance64(left, expected) <= 1e-3 * length,
                "run {run}: {slid} left {left}, expected {expected:?}"
            );
        }
    }

    /// #990: the velocity of a body walking along a wall survives the
    /// ground under it, whichever way the world is turned. Defect: a mover
    /// step meets its floor in the move and again in the ground probe, with
    /// a wall between; the floor counts as `up`, and under a tilted `up`
    /// removing the part along it leaves a rounding's worth, which the
    /// second floor took for motion into the first and, with the wall's
    /// own rounding, for a corner of three faces: the velocity stopped
    /// dead. Oracle: physics.md 17 (a floor removes the part of the velocity
    /// against `up`, a wall its part into the wall, and a later face never
    /// turns it into an earlier one), worked in `f64` for a wall square to
    /// `up`: of a velocity `run` along the wall, into the wall and against
    /// `up`, exactly `run` is left. The floor is level or a 20° ramp along
    /// the wall, met before the wall or after it.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_velocity_along_a_wall_survives_the_ground_met_again_under_any_up() {
        let mut rng = SplitMix64::new(0x0990_C11F);
        let (sin, cos) = 20.0f64.to_radians().sin_cos();
        for world in 0..20_000 {
            let up = tilted(&mut rng);
            let wall = loop {
                let draw = tilted(&mut rng);
                let level = mix64(draw, 1.0, up, -dot64(draw, up));
                if dot64(level, level) >= 0.05 {
                    break unit64(level);
                }
            };
            let along = cross64(up, wall);
            let ramp = mix64(up, cos, along, -sin);
            let run =
                f64::from(between(&mut rng, 0.5, 3.0)) * if world % 2 == 0 { 1.0 } else { -1.0 };
            let fall = f64::from(between(&mut rng, 0.5, 5.0));
            let press = f64::from(between(&mut rng, 0.3, 5.0));
            let velocity = narrow(mix64(mix64(along, run, up, -fall), 1.0, wall, -press));
            let expected = mix64(along, run, along, 0.0);
            let config = settings(narrow(up), SKIN, SNAP, 0.7, 1e-4);
            let (wall, level, ramp) = (narrow(wall), narrow(up), narrow(ramp));
            for floor in [level, ramp] {
                for faces in [[floor, wall, floor], [wall, floor, floor]] {
                    let left = clip_velocity(velocity, &faces, &config);
                    assert!(
                        distance64(left, expected) <= 1e-5 * f64::from(velocity.length()),
                        "world {world}: {velocity} met {faces:?} under {level} and kept {left}, \
                         expected {expected:?}"
                    );
                }
            }
        }
    }

    /// What a ground probe asks of a round or box body beside a face it
    /// cannot stand on (#1001): the mover's settings in the issue, in a
    /// world whose `up` is `(0, sign)`.
    fn beside(sign: f32, snap_distance: f32) -> MoverConfig<Vec2> {
        settings(Vec2::new(0.0, sign), SKIN, snap_distance, 0.7, 1e-4)
    }

    /// The box from `min` to `max` in a y-up world, mirrored into the world
    /// whose `up` is `(0, sign)`.
    fn mirrored(id: u64, min: Vec2, max: Vec2, sign: f32) -> Collider<Vec2> {
        let center = (min + max) * 0.5;
        Collider::new(
            id,
            Shape::Box {
                half: (max - min) * 0.5,
            },
            Vec2::new(center.x, center.y * sign),
        )
    }

    /// The ground, its top at y = 0, and a step from x = 2 whose top is at
    /// `rise`.
    fn ground_and_step(ground: u64, step: u64, rise: f32, sign: f32) -> [Collider<Vec2>; 2] {
        [
            mirrored(ground, Vec2::new(-20.0, -1.0), Vec2::new(20.0, 0.0), sign),
            mirrored(step, Vec2::new(2.0, 0.0), Vec2::new(20.0, rise), sign),
        ]
    }

    /// Where a ball of `radius` is, `gap` above the ground and beside the
    /// step's nose at (2, `rise`), when a fall of `drop` brings it to touch
    /// the nose: its centre is then `radius` from the nose, so it is
    /// `sqrt(radius² - (radius + gap - drop - rise)²)` back from it.
    fn beside_the_nose(radius: f32, rise: f32, gap: f32, drop: f32, sign: f32) -> Vec2 {
        let above = radius + gap - drop - rise;
        let back = (radius * radius - above * above).sqrt();
        Vec2::new(2.0 - back, (radius + gap) * sign)
    }

    /// The first face a ground probe of `body` at `at` meets, as a move
    /// meets it.
    fn probed(
        body: &Shape<Vec2>,
        at: Vec2,
        world: &[Collider<Vec2>],
        config: &MoverConfig<Vec2>,
    ) -> Hit<Vec2> {
        let probe = -config.up() * config.snap_distance();
        crate::query::move_and_collide(body, at, probe, world, ALL_LAYERS, config)
            .expect("a slice answers")
            .1
            .expect("the probe meets something")
    }

    /// Defect (#1001): a ball beside a step lower than its centre, resting
    /// on the ground, is told it has no floor: its probe meets the step's
    /// nose on its curve before the ground, the nose is no floor, and the
    /// probe ended there. Oracle: physics.md 13 (a body that rests on a
    /// floor beside a face that is not one is on that floor, and does not
    /// move) and geometry. The ball is `gap` above the ground, anywhere a
    /// resting body is (half a skin, a skin, a skin and its sixty-fourth),
    /// and placed so that it would touch the nose after falling half of
    /// `gap`, before the ground, along a normal that leans more than a
    /// floor may (each step here is under the ball's centre by more than
    /// 0.7 of its radius). The answer is the same whichever collider has
    /// the lower id, and in a y-down world.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_ball_resting_beside_a_step_nose_stands_on_the_ground_under_it() {
        let steps = [(0.5, 0.2), (0.5, 0.25), (0.5, 0.3), (0.3, 0.15), (0.3, 0.2)];
        for sign in [1.0, -1.0] {
            let config = beside(sign, 0.1);
            for (ground, step) in [(1, 2), (2, 1)] {
                for (radius, rise) in steps {
                    for gap in [0.5 * SKIN, SKIN, SKIN * 65.0 / 64.0] {
                        let context = format!(
                            "up {sign}, ground {ground}, radius {radius}, rise {rise}, gap {gap}"
                        );
                        let ball = Shape::Ball { radius };
                        let world = ground_and_step(ground, step, rise, sign);
                        let at = beside_the_nose(radius, rise, gap, 0.5 * gap, sign);
                        let first = probed(&ball, at, &world, &config);
                        assert_eq!(first.id, step, "{context}: the nose is not met first");
                        assert!(!config.is_floor(first.normal), "{context}: {first:?}");

                        let (moved, contacts) =
                            snap_to_ground(&ball, at, &world[..], ALL_LAYERS, &config)
                                .expect("a slice answers");
                        assert_eq!(moved, Vec2::ZERO, "{context}");
                        assert!(contacts.floor, "{context}: no floor under {at}");
                        assert_eq!(contacts.last_floor_id, Some(ground), "{context}");
                        // The kernel's normal is unit to within a few units
                        // in the last place.
                        let level = space::dot(contacts.last_floor_normal, config.up());
                        assert!(level > 1.0 - 1e-6, "{context}: {contacts:?}");
                        assert!(!contacts.wall && !contacts.ceiling, "{context}");
                    }
                }
            }
        }
    }

    /// Defect (#1001): a ball held at a step's nose above the ground (it
    /// came down a ramp into the step, or off a lip) is told it has no
    /// floor, so the mover stops walking it and it never climbs. Oracle:
    /// physics.md 13 (the edge of a floor face is beside the body, not
    /// under it: the body is on the floor under it within `snap_distance`,
    /// and does not move). The ball would touch the nose after falling 0.002
    /// and the ground after falling `gap`: on the ground for every `gap`
    /// within the 0.1 probe, and not beyond it. Each step is far enough
    /// under the ball's centre for its nose to be no floor at every gap.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_ball_held_at_a_step_nose_stands_on_the_ground_within_the_snap_distance() {
        let radius = 0.5;
        let ball = Shape::Ball { radius };
        let config = beside(1.0, 0.1);
        for rise in [0.27, 0.3] {
            for (gap, grounded) in [(0.03, true), (0.06, true), (0.099, true), (0.101, false)] {
                let context = format!("rise {rise}, gap {gap}");
                let world = ground_and_step(1, 2, rise, 1.0);
                let at = beside_the_nose(radius, rise, gap, 0.002, 1.0);
                let first = probed(&ball, at, &world, &config);
                assert_eq!(first.id, 2, "{context}: the nose is not met first");
                assert!(!config.is_floor(first.normal), "{context}: {first:?}");

                let (moved, contacts) = snap_to_ground(&ball, at, &world[..], ALL_LAYERS, &config)
                    .expect("a slice answers");
                assert_eq!(moved, Vec2::ZERO, "{context}: moved into the nose");
                assert_eq!(contacts.floor, grounded, "{context}: {contacts:?}");
                if grounded {
                    assert_eq!(contacts.last_floor_id, Some(1), "{context}");
                }
            }
        }
    }

    /// A slope rising 2 over 1 toward +x from (2, 0), too steep to stand on
    /// (`normal · up` is 0.447, under the 0.7 threshold), with `id`.
    fn steep_slope(id: u64) -> Collider<Vec2> {
        let slope = Shape::Box {
            half: Vec2::new(2.0, 4.0),
        };
        // Its box spans x in 2..6 and y in 0..8; the plane passes through
        // its corner (2, 0), which is at (-2, -4) from its centre.
        let normal = Vec2::new(-2.0, 1.0);
        Collider::new(id, slope, Vec2::new(4.0, 4.0)).with_cut(Cut::new(normal, 0.0))
    }

    /// Defect (#1001, the same loss at a slope): a body resting on the
    /// ground at the foot of a slope too steep to stand on is told it has no
    /// floor when the slope is nearer along its probe than the ground.
    /// Oracle: physics.md 13 and geometry, exact for a box. The box's
    /// bottom is `gap` above the ground and its corner `gap / 2` above the
    /// slope, straight down: the corner is at x = 2 + gap / 4, where the
    /// slope is gap / 2 high. It rests on the ground while `gap` is within
    /// twice the skin, and is held off it by the slope beyond that, where a
    /// snap must leave it: no floor and no move, however near the ground
    /// (the rule of 0.14.0, that a snap never reaches a floor past a slope
    /// under the body).
    #[wasm_bindgen_test(unsupported = test)]
    fn a_box_at_the_foot_of_a_steep_slope_stands_on_the_ground_only_while_it_rests_on_it() {
        let half = Vec2::new(0.25, 0.5);
        let body = Shape::Box { half };
        let config = beside(1.0, 0.1);
        let world = [
            mirrored(1, Vec2::new(-20.0, -1.0), Vec2::new(20.0, 0.0), 1.0),
            steep_slope(2),
        ];
        let cases = [
            (0.5 * SKIN, true),
            (SKIN, true),
            (2.0 * SKIN - 1e-4, true),
            (2.0 * SKIN + 1e-4, false),
            (0.05, false),
            (0.09, false),
        ];
        for (gap, grounded) in cases {
            let at = Vec2::new(2.0 + gap / 4.0 - half.x, half.y + gap);
            let first = probed(&body, at, &world, &config);
            assert_eq!(first.id, 2, "gap {gap}: the slope is not met first");

            let (moved, contacts) = snap_to_ground(&body, at, &world[..], ALL_LAYERS, &config)
                .expect("a slice answers");
            assert_eq!(moved, Vec2::ZERO, "gap {gap}: moved into the slope");
            assert_eq!(contacts.floor, grounded, "gap {gap}: {contacts:?}");
            assert!(!contacts.wall, "gap {gap}");
            if grounded {
                assert_eq!(contacts.last_floor_id, Some(1), "gap {gap}");
                assert_eq!(contacts.last_floor_normal, Vec2::Y, "gap {gap}");
            }
        }
    }

    /// The rule of 0.14.0 that the fix for #1001 must keep: a snap never
    /// reaches a floor through a slope under the body. Defect: a probe that
    /// looks past the slope for a floor finds the ground that runs on under
    /// the slope's solid, and stands the body on it or pulls the body into
    /// the slope. Oracle: physics.md 13. The bodies are over the slope, a
    /// box and a ball that would touch it after falling 0.03, with the
    /// ground 0.5 and more below them: inside a probe of 1, which must
    /// still find no floor and move nothing.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_snap_never_reaches_the_ground_through_a_steep_slope_under_the_body() {
        let config = beside(1.0, 1.0);
        let world = [
            mirrored(1, Vec2::new(-20.0, -1.0), Vec2::new(20.0, 0.0), 1.0),
            steep_slope(2),
        ];
        // The slope is 2 (x - 2) high at x. A box's corner at x = 2.25 is
        // over a point 0.5 high; a ball of radius 0.5 centred at x = 2.1
        // touches the slope when its centre is 0.5 from the plane
        // y = 2 (x - 2), at y = 0.2 + 0.5 * sqrt(5).
        let half = Vec2::new(0.25, 0.5);
        let boxed = (
            Shape::Box { half },
            Vec2::new(2.25 + half.x, 0.5 + 0.03 + half.y),
        );
        let ball = (
            Shape::Ball { radius: 0.5 },
            Vec2::new(2.1, 0.2 + 0.5 * 5.0f32.sqrt() + 0.03),
        );
        for (body, at) in [boxed, ball] {
            let lowest = at.y - body.half_extents().y;
            assert!(lowest < 1.0, "{body:?}: the ground is outside the probe");
            assert_eq!(probed(&body, at, &world, &config).id, 2, "{body:?}");
            let (moved, contacts) = snap_to_ground(&body, at, &world[..], ALL_LAYERS, &config)
                .expect("a slice answers");
            assert_eq!(moved, Vec2::ZERO, "{body:?} moved");
            assert!(!contacts.floor, "{body:?}: {contacts:?}");
        }
    }
}
