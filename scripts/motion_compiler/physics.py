"""World-space rolling contacts, fixed-length leg IK and delivered-pose metrics."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from sources import HZ, apply, exp, inv, log


def norm(v):
    return np.linalg.norm(v, axis=-1)


def sole_points(rig, take):
    p, g = rig.fk(take, world=True)
    return p[:, rig.feet, None] + rig.sole @ inv(g[:, rig.feet])


def score(points, locomotion=False):
    # A slow shuffle can lift and land without much horizontal speed.
    # Count vertical motion too so a lock cannot bridge successive steps.
    velocity = np.gradient(points, axis=0) * HZ
    speed = norm(velocity if locomotion else velocity[..., [0, 2]])
    height = points[..., 1].clip(min=0)
    height_scale, speed_scale = (0.025, 0.55) if locomotion else (0.045, 0.85)
    confidence = np.exp(-0.5 * ((height / height_scale) ** 2 + (speed / speed_scale) ** 2))
    return gaussian_filter1d(confidence, 0.9, axis=0, mode="nearest")


def despike(rot, threshold=1400.0):
    # A one-tick excursion reverses immediately and rejoins its old track.
    # A genuine impact can decelerate rapidly without that reversal.
    v = log(rot[1:] @ inv(rot[:-1])) * HZ
    before, after = v[:-1], v[1:]
    bad = (norm(after - before) * HZ > threshold) & (norm(after + before) < 0.3 * norm(after - before))
    i, j = np.nonzero(bad)
    fixed = rot.copy()
    if len(i):
        a, b = rot[i, j], rot[i + 2, j]
        fixed[i + 1, j] = exp(0.5 * log(b @ inv(a))) @ a
    return fixed


def spans(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def locks(points, confidence):
    correction = np.zeros_like(points[:, 0])
    locked = np.zeros(len(points), bool)
    for start, end in spans(confidence.max(1) > 0.65):
        if end - start < 3:
            continue
        # At each support transfer, carry the old correction onto the
        # newly grounded heel, ball or toe. Difference one material point
        # per interval, never the distance from the heel to the toe.
        i = np.arange(start, end - 1)
        anchor = points[i, :, 1].argmin(1)
        drift = points[i + 1, anchor] - points[i, anchor]
        offset = correction[start:end]
        offset[1:] = -drift.cumsum(0)
        offset -= offset.mean(0)
        locked[start:end] = True
    # Ease the correction off over ten ticks outside stance. Split short
    # gaps between adjacent anchors so neither one moves the other.
    for start, end in spans(~locked):
        width = min(10, (end - start) // 2)
        if width:
            u = np.arange(1, width + 1)[:, None] / (width + 1)
            fade = 1 - u * u * (3 - 2 * u)
            if start:
                correction[start : start + width] = correction[start - 1] * fade
            if end < len(points):
                correction[end - width : end] = correction[end] * fade[::-1]
    correction[:, 1] = 0
    return gaussian_filter1d(correction, 0.65, axis=0, mode="nearest")


def _orthogonal(v):
    """Return a deterministic unit vector perpendicular to each unit vector in v."""
    basis = np.where((np.abs(v[:, 0]) < 0.9)[:, None], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    perp = np.cross(v, basis)
    return perp / norm(perp)[:, None].clip(min=1e-12)


def align(a, b):
    u = a / norm(a)[:, None].clip(min=1e-12)
    v = b / norm(b)[:, None].clip(min=1e-12)
    axis = np.cross(u, v)
    length = norm(axis)
    dot = (u * v).sum(1)
    anti = (length < 1e-7) & (dot < 0)
    angle = np.where(anti, np.pi, np.arctan2(length, dot))
    safe_axis = np.where(anti[:, None], _orthogonal(u), axis / length.clip(min=1e-12)[:, None])
    return exp(safe_axis * angle[:, None])


def solve_leg(a, b, c, target, pole):
    upper, lower = norm(b - a), norm(c - b)
    axis = target - a
    length = norm(axis)
    axis = axis / length[:, None].clip(min=1e-9)
    # Exponential soft reach with continuous first derivative.
    soft = 0.004
    limit = upper + lower - soft
    distance = np.minimum(length, limit) + soft * (1 - np.exp(-np.maximum(length - limit, 0) / soft))
    distance = np.maximum(distance, abs(upper - lower) + 1e-5)
    x = (upper**2 - lower**2 + distance**2) / (2 * distance)
    # Transport the captured bend plane, falling back to pole or a stable
    # orthogonal plane whenever the chain is straight or collinear with pole.
    bend = apply(align(c - a, axis), b - a)
    bend -= (bend * axis).sum(1, keepdims=True) * axis
    fallback = pole - (pole * axis).sum(1, keepdims=True) * axis
    fallback_len = norm(fallback)
    fallback = np.where((fallback_len < 1e-6)[:, None], _orthogonal(axis), fallback)
    bend_len = norm(bend)
    use_fallback = (bend_len < 1e-6) | ((bend * fallback).sum(1) < 0.001)
    bend = np.where(use_fallback[:, None], fallback, bend)
    bend /= norm(bend)[:, None].clip(min=1e-9)
    thigh = axis * x[:, None] + bend * np.sqrt(np.maximum(upper**2 - x**2, 0))[:, None]
    return align(b - a, thigh), align(c - b, axis * distance[:, None] - thigh)


def ballistic_flight(take, airborne, gravity=9.81):
    """Project vertical root/hip flight onto a smooth parabolic arc on interior airborne spans."""
    out = replace(take, root=take.root.copy(), hip=take.hip.copy())
    for start, end in spans(airborne):
        if start == 0 or end >= len(take) or end - start < 2:
            continue
        t_total = (end - start + 1) / HZ
        t = np.arange(1, end - start + 1) / HZ
        y0 = out.root[start - 1, 1] + out.hip[start - 1, 1]
        y1 = out.root[end, 1] + out.hip[end, 1]
        v0 = (y1 - y0 + 0.5 * gravity * t_total * t_total) / t_total
        arc = y0 + v0 * t - 0.5 * gravity * t * t
        out.hip[start:end, 1] = arc - out.root[start:end, 1]
    return out


def _airborne_mask(take, airborne, preserve_flight):
    n = len(take)
    mask = np.zeros(n, bool)
    if airborne is not None:
        if isinstance(airborne, np.ndarray):
            mask |= airborne.astype(bool)
        else:
            for start, end in airborne:
                mask[start:end] = True
    elif preserve_flight and take.contacts is None:
        mask[:] = True
    if take.contacts is not None and np.isnan(take.contacts).any():
        mask |= np.isnan(take.contacts).any(axis=1)
    return mask


def clean(rig, take, airborne=None, preserve_flight=False, ballistic=False, locomotion=False):
    flight = _airborne_mask(take, airborne, preserve_flight)
    take = replace(take, rot=despike(take.rot), hip=take.hip.copy(), root=take.root.copy())
    if flight.all():
        take.contacts = None
        return take
    grounded = ~flight
    points = sole_points(rig, take)
    floor = points[..., 1].min(2)
    lift = np.where(grounded, np.maximum(0, 0.0002 - floor.min(1)), 0.0)
    # Lift the pelvis through sustained intersections. Legs absorb the
    # residual, preserving airborne poses and the original ankle roll.
    pelvis = np.where(grounded, gaussian_filter1d(lift, 2, mode="nearest"), 0.0)
    take.hip[:, 1] += pelvis
    points[..., 1] += pelvis[:, None, None]
    confidence = score(points, locomotion)
    confidence[flight] = 0.0
    pos, g = rig.fk(take, world=True)
    for side, foot in enumerate(rig.feet):
        knee = rig.parents[foot]
        thigh = rig.parents[knee]
        a, b, c = (pos[:, k] for k in (thigh, knee, foot))
        shift = locks(points[:, side], confidence[:, side])
        y = floor[:, side] + pelvis
        shift[:, 1] = np.maximum(
            0.0002 - y, -y * confidence[:, side].max(1) ** 3 * np.exp(-((y / 0.015) ** 2))
        )
        shift[flight] = 0.0
        # Derive the bend direction in the animated thigh frame so a
        # tumbling character can rotate beyond the actor's forward axis.
        pole = np.cross(c - a, apply(g[:, thigh], rig.axes[side]))
        u, v = solve_leg(a, b, c, c + shift, pole)
        upper = u @ g[:, thigh]
        lower = v @ g[:, knee]
        active = grounded & (norm(shift) > 1e-7)
        take.rot[active, thigh] = inv(g[active, rig.parents[thigh]]) @ upper[active]
        take.rot[active, knee] = inv(upper[active]) @ lower[active]
        take.rot[active, foot] = inv(lower[active]) @ g[active, foot]
    points = sole_points(rig, take)
    if locomotion:
        # At full extension a horizontal lock can lift the supporting leg.
        # Restore the original clearance, retaining captured flight.
        clearance = np.maximum(0.0002, floor.min(1))
        take.hip[:, 1] -= np.maximum(0, points[..., 1].min((1, 2)) - clearance)
    residual = np.where(grounded, np.maximum(0, 0.0002 - points[..., 1].min((1, 2))), 0.0)
    take.hip[:, 1] += np.where(grounded, maximum_filter1d(residual, 3), 0.0)
    if ballistic and flight.any():
        take = ballistic_flight(take, flight)
    contacts = score(sole_points(rig, take), locomotion).max(2)
    if flight.any():
        contacts[flight] = np.nan
    take.contacts = contacts
    return take


def slip(points, contacts):
    # Consecutive high-support frames, same material point on both frames.
    delta = norm(np.diff(points[..., [0, 2]], axis=0))
    anchor = points[:-1, :, :, 1].argmin(2)
    stance = (contacts[:-1] > 0.65) & (contacts[1:] > 0.65)
    return np.take_along_axis(delta, anchor[..., None], axis=2)[..., 0][stance] * 1000


def report(rig, takes, size, sources):
    slip_mm, speeds, turns = [], [], []
    depth = velocity = acceleration = 0.0
    for take in takes:
        points = sole_points(rig, take)
        depth = max(depth, -points[..., 1].min() * 1000)
        slip_mm.extend(slip(points, take.contacts))
        v = log(take.rot[1:] @ inv(take.rot[:-1])) * HZ
        velocity = max(velocity, norm(v).max())
        acceleration = max(acceleration, norm(np.diff(v, axis=0)).max(initial=0) * HZ)
        delta = np.diff(take.root, axis=0) * HZ
        speeds.extend(norm(delta[:, :3]))
        turns.extend(np.rad2deg(delta[:, 3]))

    def histogram(values, boundaries):
        return {
            "edges": boundaries,
            "intervals": np.histogram(values, [-np.inf, *boundaries, np.inf])[0].tolist(),
        }

    n = sum(map(len, takes))
    return {
        "frames": n,
        "seconds": (n - len(takes)) / HZ,
        "takes": len(takes),
        "bytes": size,
        "stance_slip_mm": {
            "mean": float(np.mean(slip_mm)),
            "p95": float(np.percentile(slip_mm, 95)),
            "max": float(max(slip_mm)),
        }
        if slip_mm
        else None,
        "stance_intervals": len(slip_mm),
        "max_penetration_mm": float(depth),
        "peak_rad_s": float(velocity),
        "peak_rad_s2": float(acceleration),
        "speed_m_s": histogram(speeds, [0.1, 1, 2, 4, 6]),
        "yaw_deg_s": histogram(turns, [-90, -30, -1, 1, 30, 90]),
        "licenses": {s["name"]: s["license"] for s in sources},
    }
