"""Train named action banks from credited SGMT takes and optional grip and face tracks."""

# Adapted from sgl-tech 2373218, Steve Pryde (MIT). See crates/sgl-3d/src/content/animation/motion/LICENSE-sgl-tech.txt.
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from controllers import WIDTH, evaluate, optimize
from scipy.spatial.transform import Rotation


def read_take(directory, name, outputs):
    data = (directory / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != outputs[name]["sha256"]:
        raise ValueError(f"{name} differs from its source record")
    magic, version, joints, count, warp = struct.unpack_from("<4sHHII", data)
    if (magic, version, joints) != (b"SGMT", 1, 22) or count < 2:
        raise ValueError(f"Expected a biped action in {name}")
    offset = 16 + 8 * warp
    rows = []
    for _ in range(count):
        *frame, loaded = struct.unpack_from("<7fB", data, offset)
        offset += 29
        support = struct.unpack_from("<2f", data, offset) if loaded else (0.0, 0.0)
        offset += 8 * loaded
        rows.append([*frame, *support, *struct.unpack_from("<88f", data, offset)])
        offset += 352
    return np.array(rows)


def ease(a, b, t):
    u = np.clip((t - a) / (b - a), 0.0, 1.0)
    return u * u * (3 - 2 * u)


def sample(data, clock):
    i = clock.astype(int).clip(0, len(data) - 2)
    return data[i] + (clock - i)[:, None] * (data[i + 1] - data[i])


def normalize(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def features(kind, t, context):
    x = np.zeros((len(t), 17))
    x[:, kind % 3] = 2
    x[:, 3] = 2 * t - 1
    for h in range(1, 6):
        x[:, 2 + 2 * h] = np.sin(h * np.pi * t)
        x[:, 3 + 2 * h] = np.cos(h * np.pi * t)
    x[:, 14:] = context
    return x


def _fit_bank(takes, example, details, widths):
    rng = np.random.default_rng(882)

    def examples(controls):
        rows = [example(k, take, c) for k, take in enumerate(takes) for c in controls]
        return (np.concatenate(columns).astype("f4") for columns in zip(*rows))

    # Keep the boundary cases the player can actually hit. Validation
    # contexts are independent combinations of the same performances.
    corners = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    x, y = examples(np.vstack((corners, rng.uniform(-1, 1, (125, 3)))))
    tx, ty = examples(rng.uniform(-1, 1, (24, 3)))
    mean = y.mean(0)
    scale = np.maximum(y.std(0), np.float32(0.035))
    z = (y - mean) / scale

    def batch(_step, _params):
        i = rng.integers(len(x), size=320)
        return x[i], z[i]

    weight = np.ones(y.shape[1], "f4")
    weight[:7] = 2
    weight[91:] = 2.5
    params = optimize(
        rng, [x.shape[1], WIDTH, WIDTH, y.shape[1]], 10000, batch, [weight]
    )
    pred = evaluate(tx, params)[2] * scale + mean

    def rotations(v):
        return Rotation.from_quat(v[:, 3:91].reshape(-1, 4))

    angles = np.degrees((rotations(pred) * rotations(ty).inv()).magnitude())
    stats = {
        "train_contexts": 152,
        "validation_contexts": 24,
        "mean_joint_deg": float(angles.mean()),
        "p95_joint_deg": float(np.percentile(angles, 95)),
        "hip_mm": float(1000 * np.linalg.norm(pred[:, :3] - ty[:, :3], axis=1).mean()),
        "support_mae": float(np.abs(pred[:, 91:93] - ty[:, 91:93]).mean()),
    }
    if any(d is not None for d in details):
        count = fit_details(x, params, details, widths)
        stats["details"] = count
        mean = np.r_[mean, np.zeros(count)]
        scale = np.r_[scale, np.ones(count)]
    return b"KZA1" + b"".join(
        p.astype("<f4").tobytes() for p in (mean, scale, *params)
    ), stats


# Local details and the conditional linear readout adapted from sgl-tech
# b3267c7 (Steve Pryde, MIT). Only fit channels on actions with supervision.
def detail_track(hero, clip, bones, morphs):
    parents = [hero.nodes[hero.parent[hero.index[n]]]["name"] for n in bones]
    channels = []
    anim = next(c for c in hero.doc["animations"] if c["name"] == clip)
    # Weight-only animations have no transform clock in GLB.sample.
    duration = max(float(hero.read(t["input"])[-1, 0]) for t in anim["samplers"])
    ticks = max(2, round(duration * 60) + 1)
    if bones:
        _, world = hero.sample([*parents, *bones], clip)
        n = len(bones)
        local = world[:, :n].transpose(0, 1, 3, 2) @ world[:, n:]
        q = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat(canonical=True)
        q = q.reshape(len(world), n, 4)
        continuous(q)
        channels.append(
            np.pad(
                q.reshape(len(world), -1),
                ((0, ticks - len(world)), (0, 0)),
                mode="edge",
            )
        )
    for node, name in morphs:
        face = hero.index[node]
        channel = next(
            c
            for c in anim["channels"]
            if c["target"] == {"node": face, "path": "weights"}
        )
        sampler = anim["samplers"][channel["sampler"]]
        names = hero.doc["meshes"][hero.nodes[face]["mesh"]]["extras"]["targetNames"]
        values = hero.read(sampler["output"]).reshape(-1, len(names))[
            :, names.index(name)
        ]
        clock = hero.read(sampler["input"]).ravel()
        t = np.arange(ticks) / 60
        match sampler.get("interpolation", "LINEAR"):
            case "LINEAR":
                value = np.interp(t, clock, values)
            case "STEP":
                value = values[
                    np.maximum(0, np.searchsorted(clock, t, side="right") - 1)
                ]
            case _:
                raise ValueError("Use LINEAR or STEP morph samples")
        channels.append(value[:, None])
    return np.concatenate(channels, axis=1)


def continuous(q):
    flip = np.sum(q[1:] * q[:-1], axis=2) < 0
    q[1:] *= np.cumprod(np.where(flip, -1.0, 1.0), axis=0)[:, :, None]


def fit_details(x, params, details, widths):
    # Give each action its own columns. Avoid supervising idle faces or
    # missing fingers as zero when unrelated actions share hidden features.
    count = 0
    for kind, target in enumerate(details):
        if target is None:
            continue
        selected = x[x[:, kind] > 0]
        y = np.asarray(target(selected))
        if y.shape != (len(selected), widths[kind]):
            raise ValueError(f"Wrong detail shape for bank slot {kind}")
        hidden = evaluate(selected, params)[1].astype("f8")
        h = np.c_[hidden, np.ones(len(hidden))]
        fit = np.linalg.solve(h.T @ h + 0.005 * np.eye(h.shape[1]), h.T @ y)
        params[4] = np.c_[params[4], fit[:-1]]
        params[5] = np.r_[params[5], fit[-1]]
        count += y.shape[1]
    return count


def train(takes, slots, example, details=None):
    """example receives the library index. features() conditions within each bank."""
    names = [s["name"] for s in slots]
    if not names or any(not n.strip() for n in names) or len(set(names)) != len(names):
        raise ValueError("Give each action a unique non-empty name")
    if len(slots) != len(takes) or (details is not None and len(details) != len(takes)):
        raise ValueError("Expected one recipe per take")
    for recipe, take in zip(slots, takes):
        if recipe["frames"] != len(take) or not 2 <= len(take) <= 65535:
            raise ValueError(f"Invalid duration for {recipe['name']}")
        for key in ("exit", "travel_end"):
            value = recipe.get(key)
            if value is not None and (
                type(value) is not int or not 0 <= value < len(take)
            ):
                raise ValueError(f"Invalid {key} for {recipe['name']}")
    details = details or [None] * len(takes)
    banks = bytearray()
    metrics = []
    for first in range(0, len(takes), 3):

        def local(kind, take, context, start=first):
            return example(start + kind, take, context)

        bank = slots[first : first + 3]
        widths = [4 * len(s.get("bones", [])) + len(s.get("morphs", [])) for s in bank]
        targets = details[first : first + 3]
        if sum(widths) > 4096:
            raise ValueError("At most 4096 detail channels per bank")
        for slot, width, target in zip(bank, widths, targets):
            if bool(width) != (target is not None):
                raise ValueError(f"Detail supervision does not match {slot['name']}")
        data, stats = _fit_bank(takes[first : first + 3], local, targets, widths)
        banks += struct.pack("<I", len(data)) + data
        metrics.append(dict(names=names[first : first + 3], **stats))
    return bytes(banks), dict(slots=slots, banks=metrics)


def timing(phase, context):
    drive, _, plant = context
    return (1.6 * drive + plant) * np.sin(np.pi * phase) ** 2


def performance(kind, data, context, grip):
    drive, side, _ = context
    t = np.arange(len(data))
    phase = t / t[-1]
    amount = np.sin(np.pi * phase) ** 2
    clock = t + timing(phase, context)
    frame = sample(data, clock)
    hip = frame[:, 4:7]
    hip[:, 1] -= 0.025 * drive * amount
    q = normalize(frame[:, 9:].reshape(-1, 22, 4))
    q[:, 0] = (
        Rotation.from_euler("y", 0.22 * side * amount[:, None])
        * Rotation.from_quat(q[:, 0])
    ).as_quat()
    speed = np.diff(frame[:, 2], prepend=frame[0, 2]) * 60
    prop = np.zeros((len(t), 4))
    if grip is not None:
        prop = np.stack([np.interp(clock, grip[:, 0], v) for v in grip.T[1:]], axis=1)
    return features(kind, phase, context), np.c_[
        hip, q.reshape(len(t), -1), frame[:, 7:9], speed, prop
    ]


def detail_sampler(track, frames):
    def target(x):
        phase = (x[:, 3] + 1) * 0.5
        clock = phase * (frames - 1) + timing(phase, x[:, 14:].T)
        return sample(track, np.clip(clock / (frames - 1), 0, 1) * (len(track) - 1))

    return target


def forward_only(root):
    # A changing heading or a constant turned launch frame needs the
    # full curve. Even tiny repeated backward steps accumulate.
    return (
        np.all(root[:, :2] == root[0, :2])
        and np.all(root[:, 3] == 0)
        and np.all(np.diff(root[:, 2]) >= 0)
    )


def library(directory, record, recipes):
    import provenance
    from train_transitions import verified

    sources = provenance.audit(record["sources"], compiled=True)
    inputs, takes, slots, grips, details = {}, [], [], [], []
    for recipe in recipes:
        name = recipe["name"]
        key = recipe.get("take", name) + ".sgmt"
        source = record["outputs"][key]
        inputs[key] = source
        data = read_take(directory, key, inputs)
        continuous(data[:, 9:].reshape(-1, 22, 4))
        takes.append(data)
        slot = dict(
            name=name,
            frames=len(data),
            warp=source.get("warp"),
            exit=recipe.get("exit", source.get("exit")),
            travel_end=recipe.get("travel_end", source.get("travel_end")),
            flight=source.get("airborne", []),
        )
        # Negative, turning or off-axis travel cannot be encoded by a
        # positive forward speed. Retain its full resolved source curve.
        if not forward_only(data[:, :4]):
            slot["root"] = data[:, :4].tolist()
        grip = None
        if "grip" in recipe:
            slot["grip"] = recipe["grip"]["mode"]
            grip = np.asarray(recipe["grip"]["keys"], dtype=float)
            if (
                slot["grip"] not in ("relative", "absolute")
                or grip.ndim != 2
                or grip.shape[1] != 5
                or not len(grip)
                or not np.isfinite(grip).all()
                or np.any((grip[:, 1] < 0) | (grip[:, 1] > 1))
                or np.any(np.diff(grip[:, 0]) <= 0)
                or grip[0, 0] < 0
                or grip[-1, 0] >= len(data)
            ):
                raise ValueError(
                    "Expected grip keys [frame, weight, pitch, reach, height] in order"
                )
        grips.append(grip)
        detail = None
        if "details" in recipe:
            spec = recipe["details"]
            bones, morphs = spec.get("bones", []), spec.get("morphs", [])
            if not bones and not morphs:
                raise ValueError("Name at least one bone or morph")
            if set(bones).intersection(record["recipe"]["joint_names"]):
                raise ValueError("Detail bones must be outside the 22 body channels")
            hero = verified(sources[record["recipe"]["target"]], "path")
            track = detail_track(hero, spec["clip"], bones, morphs)
            detail = detail_sampler(track, len(data))
            slot.update(bones=bones, morphs=morphs)
        details.append(detail)
        slots.append(slot)
    weights, report = train(
        takes, slots, lambda k, take, ctx: performance(k, take, ctx, grips[k]), details
    )
    report.update(
        sha256=hashlib.sha256(weights).hexdigest(),
        inputs=inputs,
        recipes=recipes,
        columns=record["recipe"]["joint_names"],
        sources=record["sources"],
        processing="SGMT actions with conditional timing, yaw and hip offsets. Optional grip and target GLB detail tracks. Retain ATTRIBUTION.txt and provenance.json.",
    )
    (directory / "actions.bin").write_bytes(weights)
    (directory / "actions.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["banks"])


def main():
    from biped import compiled

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("actions", nargs="*")
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    if bool(args.library) == bool(args.actions):
        parser.error("Supply action names or --library FILE")
    recipes = (
        json.loads(args.library.read_text())
        if args.library
        else [dict(name=n) for n in args.actions]
    )
    library(args.directory, compiled(args.directory), recipes)


if __name__ == "__main__":
    main()
