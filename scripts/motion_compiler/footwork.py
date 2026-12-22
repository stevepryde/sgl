"""Fit a flow to steps, turns and flight from credited 100STYLE takes."""

# Adapted from sgl-tech 2373218, Steve Pryde (MIT). See crates/sgl-3d/src/content/animation/motion/LICENSE-sgl-tech.txt.
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from controllers import WIDTH, evaluate, optimize
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

KNOTS = 21
LATENT = 48


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def source_file(path, source, fetch):
    if fetch and not path.exists():
        data = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                f"https://drive.usercontent.google.com/download?id={source['drive_id']}&export=download",
            ]
        )
        if hashlib.sha256(data).hexdigest() != source["sha256"]:
            raise ValueError(f"Unexpected download for {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if digest(path) != source["sha256"]:
        raise ValueError(f"{path} differs from the 100STYLE record")


def log(rot):
    return (
        Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_rotvec().reshape(rot.shape[:-1])
    )


def windows(p, g, r, floor, contact, jumps, shoe_axes):
    import physics
    from sources import yaw

    # Each window includes the loading and recovery on either side of a
    # single swing. Identify two-foot flight by clearance of the lower sole.
    events = []
    if jumps:
        lower = floor.min(1)
        for peak in find_peaks(lower, height=0.038, distance=18)[0]:
            a = b = peak
            while a > 0 and lower[a] > 0.012:
                a -= 1
            while b + 1 < len(p) and lower[b] > 0.012:
                b += 1
            if 7 <= b - a <= 32 and a >= 16 and b + 17 < len(p):
                events.append((a, b, 0))
    else:
        for i in range(2):
            for a, b in physics.spans(contact[:, i] < 0.55):
                if (
                    10 <= b - a <= 53
                    and a >= 12
                    and b + 13 < len(p)
                    and floor[a:b, i].max() > 0.026
                    and contact[a:b, 1 - i].mean() > 0.48
                ):
                    events.append((a, b, 1 - 2 * i))
    if not events:
        return
    a, b, side = np.array(events).T
    pad = 16 if jumps else 12
    times = np.array(
        [
            np.interp(np.arange(KNOTS), [0, 5, 15, 20], [i - pad, i, j, j + pad])
            for i, j, _ in events
        ]
    )
    index = times.astype(int)
    u = (times - index)[..., None]

    def sample(x):
        return x[index] * (1 - u) + x[index + 1] * u

    # Express the performance in a smoothly turning frame. Store unwrapped
    # net yaw separately so a spin crossing +/-pi has no discontinuity.
    heading = gaussian_filter1d(np.unwrap(np.arctan2(g[:, 0, 0, 2], g[:, 0, 2, 2])), 8)
    frame = yaw(-heading)

    def local(x):
        return sample((frame @ x[..., None])[..., 0])

    def turn(j):
        return sample(log(frame @ g[:, j] @ shoe_axes[j]))

    left, right = p[:, 16], p[:, 20]
    center = (left + right) * 0.5
    center[:, 1] = 0.0
    hip = local(p[:, 0] - center)
    chest = sample(log(g[:, 0].transpose(0, 2, 1) @ g[:, 3]))
    head = sample(log(g[:, 3].transpose(0, 2, 1) @ g[:, 5]))
    hand = local(p[:, 9] - p[:, 7])
    features = [
        hand,
        local(p[:, 8] - p[:, 7]),
        chest,
        sample(log(r[:, 9])),
        local(p[:, 13] - p[:, 11]),
        hip,
        turn(0),
        head,
    ]
    for i, foot in enumerate([left, right]):
        j = 16 + 4 * i
        boot = local(foot - center)
        boot[:, :, 1] = sample(floor)[:, :, i]
        thigh, knee = p[:, j - 2], p[:, j - 1]
        leg = foot - thigh
        axis = leg / np.linalg.norm(leg, axis=1, keepdims=True)
        bend = knee - thigh - axis * ((knee - thigh) * axis).sum(1, keepdims=True)
        features.extend([boot, turn(j), local(bend)])
    x = np.concatenate(features, axis=2)
    delta = heading[b] - heading[a]
    if jumps:
        span = (frame[b] @ (center[b] - center[a])[..., None])[..., 0]
    else:
        span = (frame[b] @ (left[b] - right[b])[..., None])[..., 0] * side[:, None]
    keep = (abs(delta) < 1.95) & (np.linalg.norm(span[:, [0, 2]], axis=1) < 0.85)
    if not jumps:
        keep &= span[:, 0] * side > 0.045
    keep &= np.abs(x[:, :, [27, 28, 29, 36, 37, 38]]).max((1, 2)) < 2.1
    reach = np.linalg.norm(np.ptp(hand, axis=1), axis=1)
    drop = 0.9 - hip[:, :, 1].min(1)
    x = gaussian_filter1d(x, 0.57, axis=1, mode="nearest")
    return (
        x[keep],
        np.c_[b - a, delta, span[:, 0], span[:, 2]][keep],
        np.c_[
            2 * side,
            delta * 1.6,
            span[:, 0] * 3,
            span[:, 2] * 3,
            reach * 2,
            drop * 10,
            4 * hand[:, 4:17, 1].max(1),
        ][keep],
    )


def train(rows, held):
    rng = np.random.default_rng(283)
    x, timing, goals = (np.concatenate(col) for col in zip(*rows))
    data = np.c_[x.reshape(len(x), -1), timing]
    mean = data.mean(0)
    scale = np.r_[np.tile(x.std((0, 1)).clip(0.023), KNOTS), timing.std(0) * 0.30]
    flat = (data - mean) / scale
    values, vectors = np.linalg.eigh(flat.T @ flat / len(x))
    basis = vectors[:, -LATENT:]
    std = np.sqrt(values[-LATENT:])
    z = (flat @ basis / std).astype("f4")
    decode = (basis.T * std[:, None]) * scale
    goals = goals.astype("f4")

    # Oversample sustained turns and jumps, which are rarer than walking.
    turns = np.flatnonzero((abs(goals[:, 1]) > 0.82) & (goals[:, 0] != 0))
    flights = np.flatnonzero(goals[:, 0] == 0)

    def batch(_step, _params):
        i = rng.integers(len(z), size=256)
        i[:46] = rng.choice(turns, 46)
        i[46:92] = rng.choice(flights, 46)
        t = rng.random((len(i), 1), dtype="f4")
        state = rng.standard_normal(z[i].shape, dtype="f4") * (1 - t) + z[i] * t
        aim = (
            goals[i] + rng.standard_normal((len(i), goals.shape[1]), dtype="f4") * 0.055
        )
        return np.c_[state, 2 * t - 1, aim], z[i]

    params = optimize(
        rng, [LATENT + 1 + goals.shape[1], WIDTH, WIDTH, LATENT], 24000, batch, []
    )
    # Hold out complete takes and their mirrors, including one jump and
    # one spin take. Evaluate controls before game-space contact solving.
    test = np.concatenate([row[2] for row in held])
    state = rng.standard_normal((len(test), LATENT))
    for i in range(8):
        inp = np.c_[state, np.full(len(test), i / 4 - 1), test]
        state += (evaluate(inp, params)[2] - state) / (8 - i)
    output = state @ decode + mean
    report = {
        "training_events": len(x),
        "jump_events": len(flights),
        "turn_events": len(turns),
        "held_out_events": len(test),
        "heading_error_degrees": float(
            np.rad2deg(abs(output[:, -3] - test[:, 1] / 1.6)).mean()
        ),
        "placement_error_mm": float(
            np.linalg.norm(output[:, -2:] - test[:, 2:4] / 3, axis=1).mean() * 1000
        ),
    }
    return b"KZF2" + b"".join(
        a.astype("<f4").tobytes() for a in [mean, decode, *params]
    ), report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "directory", type=Path, help="Compiled biped assets and provenance"
    )
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    compiler = Path(__file__).parent
    import physics
    import provenance
    from train_transitions import Rig, load_clips, verified

    from biped import compiled

    record = compiled(args.directory)
    sources = provenance.audit(record["sources"], compiled=True)
    cfg = record["recipe"]
    rig = Rig(verified(sources[cfg["target"]], "path"), cfg)
    axes = cfg["biped"].get("ankle_from_shoe")
    frames = (
        Rotation.from_quat(axes).as_matrix()
        if axes is not None
        else rig.bind[rig.feet].transpose(0, 2, 1)
    )
    shoe_axes = {0: np.eye(3), **dict(zip(rig.feet, frames))}
    src = sources["100STYLE"].copy()
    if isinstance(src.get("map"), str):
        src["map"] = cfg["maps"][src["map"]]
    if "{style}" not in src["path"]:
        raise ValueError("Footwork requires a 100STYLE path containing {style}")
    cuts = Path(src["cuts"])
    if digest(cuts) != src["sha256"][cuts.name]:
        raise ValueError("Frame cuts differ from the 100STYLE record")
    manifest = Path(__file__).with_name("footwork_sources.json")
    inputs = json.loads(manifest.read_text())
    if any(
        inputs[k] != src[k]
        for k in ("name", "license", "creator", "version", "source_url")
    ):
        raise ValueError("Footwork requires the credited 100STYLE release")
    groups = [[], []]
    reserved = [
        name
        for name in inputs["files"]
        if name.startswith("Waving_")
        or name in ("TwoFootJump_SW.bvh", "SpinClock_TR1.bvh")
    ]
    for name, source in inputs["files"].items():
        style, clip = Path(name).stem.split("_")
        source_file(Path(src["path"].format(clip, style=style)), source, args.fetch)
        _, take = next(load_clips(rig, dict(src, style=style, clips={clip: clip})))
        for t in [take, rig.mirror(take)]:
            p, g = rig.fk(t, world=True)
            feet = physics.sole_points(rig, t)
            row = windows(
                p,
                g,
                t.rot,
                feet[:, :, :, 1].min(2),
                physics.score(feet).max(2),
                style == "TwoFootJump",
                shoe_axes,
            )
            if row is not None:
                groups[name in reserved].append(row)
    weights, report = train(*groups)
    print(report)
    report.update(
        sha256=hashlib.sha256(weights).hexdigest(),
        held_out_clips=reserved,
        trainers={
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(__file__).with_name("controllers.py"),
                compiler / "sources.py",
                compiler / "train_transitions.py",
                compiler / "physics.py",
            ]
        },
        sources=record["sources"],
        columns=rig.names,
        motion=inputs,
        frame_cuts_sha256=digest(cuts),
        modifications="Trimmed Ian Mason’s 100STYLE BVHs using Frame_Cuts.csv, scaled and retargeted to the target rig, mirrored and aligned individual swings and two-foot flights. Trained a conditional flow on synchronized whole-body motion, turn angle, landing displacement and duration. Retain ATTRIBUTION.txt and provenance.json with these weights and credits.",
    )
    (args.directory / "footwork.bin").write_bytes(weights)
    (args.directory / "footwork.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
