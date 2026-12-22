"""Train full-body 60 Hz in-betweens from SGMM takes and retargeted action libraries."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import physics
import provenance
import sgmm
from scipy.spatial.transform import Rotation
from sources import GLB, Rig, Take, exp, inv, load_clips, log, yaw


def basis(n):
    # In the outgoing tangent frame the value at 0 is always zero.
    t = np.arange(2, n - 1, dtype=float)
    w = t * (t - 1) * (t - n + 1) * (t - n) / (n * (n - 2) / 4) ** 2
    cubic = np.stack(
        [
            t * (t - n + 1) * (t - n) / ((n - 1) * (n - 2)),
            -t * (t - 1) * (t - n) / ((n - 1) * (n - 2)),
            t * (t - 1) * (t - n + 1) / (n * (n - 1)),
        ],
        axis=1,
    )
    return cubic, np.stack([w, w * (4 * t / n - 2)], axis=1)


def windows(take, i, n):
    # Every joint gets its own chart. The two starting basis vectors give
    # pose context without introducing quaternion sign discontinuities.
    q = take.rot[i]
    start = np.column_stack(
        [take.hip[i], q.swapaxes(-1, -2)[:, :, :2].reshape(len(i), -1)]
    )

    def relative(j):
        v = log(take.rot[j] @ inv(q))
        return np.column_stack([take.hip[j] - take.hip[i], v.reshape(len(i), -1)])

    velocity = -relative(i - 1)
    end = relative(i + n)
    before = relative(i + n - 1)
    x = np.column_stack(
        [
            start,
            velocity,
            end,
            end - before,
            take.contacts[i],
            take.contacts[i + n],
            np.full(len(i), n),
        ]
    )
    cubic, _ = basis(n)
    base = cubic @ np.stack([velocity, before, end], axis=1)
    truth = np.stack([relative(i + t) for t in range(2, n - 1)], axis=1)
    # A turn past pi has two inequivalent paths. Do not train on a jump
    # between branches of the log or ask an endpoint to specify a winding.
    increments = np.diff(
        np.concatenate(
            [relative(i + 1)[:, None], truth, before[:, None], end[:, None]], axis=1
        ),
        axis=1,
    )
    rotations = increments[..., 3:].reshape(len(i), -1, 3)
    valid = np.linalg.norm(rotations, axis=2).max(axis=1) < np.pi
    return x[valid], base[valid], truth[valid], i[valid]


def channels(x, legs):
    # Local geometry is invariant to a change of joint axes. Project
    # corrections onto the two deviations from constant-velocity travel.
    count = (x.shape[1] - 17) // 15 + 1
    v, d, e = (
        x[:, -5 - 9 * count : -5].reshape(len(x), 3, count, 3).transpose(1, 0, 2, 3)
    )
    n = x[:, -1:, None]
    a, b = v * n - d, e * n - d
    amount = np.sqrt((a * a + b * b).sum(-1)).clip(0.001)
    bend = np.stack([a, b], axis=2)
    a, b, d = (u / amount[..., None] for u in (a, b, d))
    kind = np.zeros_like(amount)
    kind[:, 0] = 1
    kind[:, np.array(legs) + 1] = -1
    features = np.stack(
        [
            (a * a).sum(-1),
            (a * b).sum(-1),
            (b * b).sum(-1),
            (d * a).sum(-1),
            (d * b).sum(-1),
            np.linalg.norm(d, axis=-1),
            np.log(amount) * 0.25,
            kind,
            np.broadcast_to(x[:, -1:] / 12, amount.shape),
        ],
        axis=-1,
    ).clip(-4, 4)
    return features, bend, amount


def support_chains(rig):
    # Channel zero translates the pelvis. Rotations follow in skeleton order.
    for ankle in rig.feet:
        chain = []
        while ankle >= 0:
            chain.append(ankle + 1)
            ankle = rig.parents[ankle]
        yield [0, *reversed(chain)]


def support_geometry(rig, take, chains):
    p, g = rig.fk(take, world=True)
    heading = yaw(take.root[:, 3])
    for side, ids in enumerate(chains):
        joints = np.array(ids[1:]) - 1
        ankle = joints[-1]
        probes = np.broadcast_to(rig.sole, (2, 3, 3))[side]
        sole = p[:, ankle, None] + probes @ inv(g[:, ankle])
        pivot = sole[..., 1].argmin(-1)
        point = sole[np.arange(len(take)), pivot]
        arms = point[:, None] - p[:, joints]
        # Pelvis rotations use heading axes, other joints use their parent's.
        axes = np.concatenate([heading[:, None], g[:, joints[:-1]]], axis=1)
        yield heading, axes, arms, pivot, take.contacts[:, side]


def support_masks(contacts, pivot):
    # Follow the recorded roll. Don't penalize swing or a change of pivot.
    loaded = contacts > 0.65
    same = loaded[:, 1:] & loaded[:, :-1] & (np.diff(pivot, axis=1) == 0)
    return loaded, same


def contact_loss(geometry, ids, frames, base, truth, bend, residual):
    # Linearize each supporting sole point at the recorded pose. In the
    # outgoing rotation chart, d exp(v) rotates about the columns of the
    # SO(3) left Jacobian, expressed in the joint parent's world frame.
    heading, axes, arms, pivot, contacts = geometry
    v = truth.reshape(*frames.shape, -1, 3)[:, :, ids[1:]]
    angle = physics.norm(v)[..., None, None]
    skew = np.cross(np.eye(3), v[..., None, :])
    a = 0.5 * np.sinc(angle / (2 * np.pi)) ** 2
    b = (1 - np.sinc(angle / np.pi)) / np.maximum(angle**2, 1e-12)
    left = np.eye(3) + a * skew + b * (skew @ skew)
    rotations = inv(np.cross(inv(axes[frames] @ left), arms[frames, :, None, :]))
    jac = np.concatenate([heading[frames, None], rotations], axis=2)

    # Position error is affine in the four outputs of each channel.
    # Store its normal equations once per window, independent of gap length.
    offset = (base - truth).reshape(*frames.shape, -1, 3)[:, :, ids]
    bias = np.einsum("btjoc,btjc->bto", jac, offset)
    slopes = 0.1 * np.einsum("btjoc,bjkc->btojk", jac, bend[:, ids])
    design = slopes[..., None, :] * residual[None, :, None, None, :, None]
    terms = np.concatenate([design.reshape(*bias.shape, -1), bias[..., None]], -1)
    loaded, same = support_masks(contacts[frames], pivot[frames])
    pos = terms * loaded[..., None, None]
    step = np.diff(terms, axis=1) * same[..., None, None]
    m = np.concatenate([pos, 2 * step], axis=1).reshape(len(frames), -1, terms.shape[-1])
    return (inv(m[..., :-1]) @ m / frames.shape[1]).astype("f4")


def contact_error(rig, group, estimate):
    # Measure the actual nonlinear FK, including the coefficient caps.
    distance, travel = [], []
    for take, (_, _, _, starts) in group:
        v, estimate = estimate[: len(starts)], estimate[len(starts) :]
        frames = starts[:, None] + np.arange(2, 11)
        rotations = exp(v[..., 3:].reshape(*frames.shape, -1, 3)) @ take.rot[starts, None]
        motion = Take(
            take.root[frames].reshape(-1, 4),
            (take.hip[starts, None] + v[..., :3]).reshape(-1, 3),
            rotations.reshape(-1, *take.rot.shape[1:]),
        )
        actual = physics.sole_points(rig, take)[frames]
        predicted = physics.sole_points(rig, motion).reshape(actual.shape)
        pivot = actual[..., 1].argmin(-1)
        delta = np.take_along_axis(predicted - actual, pivot[..., None, None], axis=3)
        delta = delta.squeeze(3)
        loaded, same = support_masks(take.contacts[frames], pivot)
        distance.extend(physics.norm(delta[loaded]))
        travel.extend(physics.norm(np.diff(delta, axis=1)[same]))
    return {
        "support_samples": len(distance),
        "mean_support_mm": float(1000 * np.mean(distance)) if distance else None,
        "support_pairs": len(travel),
        "mean_support_step_error_mm": float(1000 * np.mean(travel)) if travel else None,
    }


def forward(params, x, local, bend):
    w, b, v, c, u, d, r, f = params
    context = np.tanh(x @ w + b)
    shared = np.broadcast_to(context[:, None], (*local.shape[:2], 16))
    features = np.concatenate([local, shared], axis=2).reshape(-1, 25)
    a = np.tanh(features @ v + c)
    h = np.tanh(a @ u + d)
    weights = (h @ r + f).reshape(-1, 2, 2)
    return features, context, a, h, weights, weights @ bend


def train(x, local, bend, y, contacts):
    rng = np.random.default_rng(42)
    params = []
    for n, m in [(x.shape[1], 16), (25, 32), (32, 32), (32, 4)]:
        params.extend(
            [(rng.normal(size=(n, m)) / np.sqrt(n)).astype("f4"), np.zeros(m, "f4")]
        )
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    step = 0
    for epoch in range(30):
        order = rng.permutation(len(x))
        lr = 0.002 if epoch < 24 else 0.0005
        for i in range(0, len(order), 512):
            rows = order[i : i + 512]
            batch = x[rows]
            basis_vectors = bend[rows].reshape(-1, 2, 3)
            features, context, a, h, weights, out = forward(
                params, batch, local[rows], basis_vectors
            )
            err = (out - y[rows].reshape(-1, 2, 3)) / len(out)
            grad = (
                err.clip(-0.5 / len(out), 0.5 / len(out))
                @ basis_vectors.swapaxes(-1, -2)
            ).reshape(-1, 4)
            # Normalize squared distances by one centimetre squared. Clip
            # each foot's gradient as a whole for large pose differences.
            # The two supports share the pelvis, so add both contributions.
            for ids, loss in contacts:
                q = loss[rows]
                w = weights.reshape(len(rows), -1, 4)[:, ids].reshape(len(rows), -1)
                g = (q[..., :-1] @ w[..., None])[..., 0] + q[..., -1]
                scale = np.maximum(0.01**2, np.abs(g).max(axis=1, keepdims=True))
                g = g / scale / len(out)
                grad.reshape(len(rows), -1, 4)[:, ids] += g.reshape(len(rows), -1, 4)
            dh = (grad @ params[6].T) * (1 - h * h)
            da = (dh @ params[4].T) * (1 - a * a)
            dc = (da @ params[2][9:].T).reshape(len(rows), -1, 16).sum(1) * (
                1 - context * context
            )
            grads = (
                batch.T @ dc,
                dc.sum(0),
                features.T @ da,
                da.sum(0),
                a.T @ dh,
                dh.sum(0),
                h.T @ grad,
                grad.sum(0),
            )
            step += 1
            # Adam with bias correction. Only the dense parameters ship.
            rate = np.float32(lr * np.sqrt(1 - 0.999**step) / (1 - 0.9**step))
            for p, g, m, v in zip(params, grads, first, second):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                p -= rate * m / (np.sqrt(v) + 1e-8)
    return params


def error(estimate, truth, legs):
    def rotations(x):
        return Rotation.from_rotvec(x[..., 3:].reshape(-1, 3))

    diff = rotations(estimate) * rotations(truth).inv()
    degrees = np.degrees(diff.magnitude()).reshape(-1, truth.shape[2] // 3 - 1)
    return {
        "mean_joint_degrees": float(degrees.mean()),
        "mean_leg_degrees": float(degrees[:, legs].mean()),
        "mean_other_degrees": float(np.delete(degrees, legs, axis=1).mean()),
        "mean_hip_mm": float(
            1000 * np.linalg.norm((estimate - truth)[..., :3], axis=2).mean()
        ),
    }


def verified(src, key):
    # Only use the exact files already credited in the compiled database.
    path = Path(src[key]).expanduser()
    if hashlib.sha256(path.read_bytes()).hexdigest() != src["sha256"][path.name]:
        raise ValueError(f"Input differs from its source record: {path}")
    return GLB(path)


def action_takes(rig, cfg, sources, names, hold_out):
    for name in names:
        src = sources[name]
        donor = verified(src, "path")
        motion = verified(src, "motion") if "motion" in src else donor
        clips = sorted(
            a["name"] for a in motion.doc["animations"] if a["name"] != "A_TPose"
        )
        src["clips"] = {clip: clip for clip in clips}
        src["modifications"] += (
            " Retargeted and mirrored for full-body in-between training."
        )
        mapping = src.get("map", rig.names)
        if isinstance(mapping, str):
            mapping = cfg["maps"][mapping]
        for label, take in load_clips(rig, dict(src, map=mapping)):
            if len(take) < 14:
                continue
            take.contacts = physics.score(physics.sole_points(rig, take)).max(2)
            yield (
                f"{name}/{label}",
                (take, rig.mirror(take)),
                label.split("_")[0] in hold_out,
            )


def fit(takes, actions, legs, rig=None):
    chains = list(support_chains(rig)) if rig else []
    losses = [[] for _ in chains]
    inputs, targets = [], []
    held = {"locomotion": [], "actions": []}
    reserved = []

    def add(take):
        # Uniformly cover short remaining tails as well as the normal gap.
        # Sample the same horizons for both sides of a mirrored take.
        starts = np.arange(1, len(take) - 12)
        horizons = np.random.default_rng(len(take)).integers(5, 13, len(starts))
        horizons[::2] = 12
        if rig:
            geometry = list(support_geometry(rig, take, chains))
        for n in range(5, 13):
            rows = starts[horizons == n]
            for first in range(0, len(rows), 1024):
                i = rows[first : first + 1024]
                x, base, truth, start = windows(take, i, n)
                if len(x):
                    _, residual = basis(n)
                    if rig:
                        frames = start[:, None] + np.arange(2, n - 1)
                        bend = channels(x, legs)[1]
                        for side, ids in enumerate(chains):
                            loss = contact_loss(
                                geometry[side], ids, frames, base, truth, bend, residual
                            )
                            losses[side].append(loss)
                    y = np.linalg.pinv(residual) @ (truth - base)
                    inputs.append(x.astype("f4"))
                    targets.append(
                        y.reshape(len(x), 2, -1, 3).swapaxes(1, 2).astype("f4")
                    )

    def hold(take, group):
        if len(take) >= 14:
            window = windows(take, np.arange(1, len(take) - 12), 12)
            if len(window[0]):
                held[group].append((take, window))

    for take in takes:
        cut = 9 * len(take) // 10
        add(take.slice(slice(None, cut)))
        hold(take.slice(slice(cut, None)), "locomotion")
    for name, pair, reserve in actions:
        if reserve:
            reserved.append(name)
        for take in pair:
            if reserve:
                hold(take, "actions")
            else:
                add(take)
    if not inputs or not held["locomotion"]:
        raise ValueError(
            "Need a take long enough for independent training and validation gaps"
        )
    x, y = np.concatenate(inputs), np.concatenate(targets)
    xm, xs = x.mean(0, dtype=float), x.std(0, dtype=float).clip(1e-5)

    def normalize(x):
        return ((x - xm) / xs).clip(-4, 4).astype("f4")

    local, bend, amount = channels(x, legs)
    scale = amount[..., None, None]
    contacts = [(ids, np.concatenate(rows)) for ids, rows in zip(chains, losses)]
    params = train(
        normalize(x), local, bend / scale, (10 * y / scale).clip(-2.5, 2.5), contacts
    )
    stats = {"training_windows": len(x), "held_out_actions": reserved}
    _, residual = basis(12)
    for name, group in held.items():
        if not group:
            continue
        q, baseline, target = map(np.concatenate, zip(*(win[:3] for _, win in group)))
        local, bend, _ = channels(q, legs)
        prediction = forward(params, normalize(q), local, bend.reshape(-1, 2, 3))[-1]
        vectors = 0.1 * prediction.reshape(len(q), -1, 2, 3).swapaxes(1, 2)
        limits = np.array([0.05] + [0.35] * (vectors.shape[2] - 1))
        vectors /= np.maximum(1, np.linalg.norm(vectors, axis=-1) / limits)[..., None]
        estimate = baseline + residual @ vectors.reshape(len(q), 2, -1)
        stats[name] = {
            "held_out_windows": len(q),
            "cubic": error(baseline, target, legs),
            "network": error(estimate, target, legs),
        }
        if rig:
            stats[name]["cubic"].update(contact_error(rig, group, baseline))
            stats[name]["network"].update(contact_error(rig, group, estimate))
    arrays = [xm, xs, *(p.T for p in params)]
    data = np.concatenate([a.ravel() for a in arrays]).astype("<f4")
    if not np.isfinite(data).all():
        raise ValueError("Non-finite training result")
    return data.tobytes(), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "--legs",
        nargs=6,
        type=int,
        help="Left thigh, shin, foot and right thigh, shin, foot columns",
    )
    parser.add_argument(
        "--actions",
        nargs="+",
        default=[],
        help="Credited GLB libraries in the compiled source record",
    )
    parser.add_argument(
        "--hold-out",
        nargs="+",
        default=[],
        help="Reserve action families (clip name up to the first underscore) and their mirrors for evaluation",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    record = json.loads(args.database.with_name("provenance.json").read_text())
    sources = provenance.audit(record["sources"], compiled=True)
    source = record["outputs"][args.database.name]
    raw = args.database.read_bytes()
    if hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError("Motion data differs from its source record")
    _, _, takes = sgmm.decode(raw)
    cfg = record["recipe"]
    if "biped" in cfg:
        expected = cfg["biped"]["left_leg"][:3] + cfg["biped"]["right_leg"][:3]
        if args.legs and args.legs != expected:
            raise ValueError(f"Compiled biped leg columns are {expected}. Omit --legs.")
        args.legs = expected
    if not args.legs:
        raise ValueError("Supply --legs for a database without biped roles")
    columns = [0, *args.legs]
    if (
        len(set(columns)) != 7
        or min(columns) < 0
        or max(columns) >= takes[0].rot.shape[1]
    ):
        raise ValueError("Invalid leg binding")
    rig = Rig(verified(sources[cfg["target"]], "path"), cfg) if args.actions else None
    actions = action_takes(rig, cfg, sources, args.actions, args.hold_out)
    weights, results = fit(takes, actions, args.legs, rig)
    missing = set(args.hold_out) - {
        label.split("/", 1)[1].split("_")[0] for label in results["held_out_actions"]
    }
    if missing:
        raise ValueError(f"No evaluation clips for {sorted(missing)}")
    data = struct.pack("<4s8H", b"SGTN", 2, takes[0].rot.shape[1], *args.legs) + weights
    report = {
        "database": source,
        "sources": list(sources.values()),
        "columns": record["recipe"]["joint_names"],
        "legs": args.legs,
        "action_sources": args.actions,
        "held_out_families": args.hold_out,
        "processing": "5-12 tick gaps. Held out final tenth of each SGMM take and whole action clips with mirrors. "
        "Full-body tangent-space residuals fitted with 16 full-pose features and shared 32-unit joint layers. "
        + (
            "Fitted world-space support position and displacement on the verified target rig. "
            if rig else ""
        )
        + "Retain the supplied source credits and terms with these weights.",
        "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "weights_sha256": hashlib.sha256(data).hexdigest(),
        **results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
