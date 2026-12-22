"""Train two causal controllers from the credited SGMM performances."""

# Adapted from sgl-tech 2373218, Steve Pryde (MIT). See crates/sgl-3d/src/content/animation/motion/LICENSE-sgl-tech.txt.
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, lfilter
from scipy.spatial.transform import Rotation

HERE = Path(__file__)
WIDTH = 128
UPPER = slice(6, 45)  # hip xyz and pelvis rotation precede spine through both hands
DELAY = 6


def controls(take, label):
    # Label alternating mid-stance from each foot's loaded interval. Phase is
    # continuous across changing cadence, including the irregular TR1 steps.
    n = len(take)
    phase = np.zeros(n)
    gait = np.zeros(n)
    active = np.zeros(n)
    hz = np.zeros(n)
    if label != "idle":
        plants = []
        for side, contact in enumerate(take.contacts.T):
            peaks = find_peaks(
                gaussian_filter1d(contact, 3), distance=23, height=0.48, prominence=0.36
            )[0]
            plants.extend((p, side) for p in peaks)
        if len(plants) < 2:
            raise ValueError(
                f"{label} has too few alternating foot plants for gait training"
            )
        events = sorted(plants)
        ticks, sides = np.array(events).T
        turns = np.r_[sides[0], sides[0] + np.cumsum(1 + (np.diff(sides) == 0))]
        phase = np.interp(np.arange(n), ticks, turns) * np.pi
        hz = gaussian_filter1d(np.gradient(phase) * 60 / (2 * np.pi), 12)
        active = np.clip((hz - 0.12) / 0.46, 0, 1)
        if label == "transitions":
            gait = np.clip((hz - 0.83) / 0.34, 0, 1)
        elif "run" in label:
            gait = active
    root = take.root
    dx, dz, turn = gaussian_filter1d(
        np.gradient(root[:, [0, 2, 3]], axis=0) * 60, 10, axis=0
    ).T
    c, s = np.cos(root[:, 3]), np.sin(root[:, 3])
    return np.c_[
        c * dx - s * dz,
        s * dx + c * dz,
        np.clip(turn / 3, -1, 1),
        gait,
        active,
        hz,
        active * np.sin(phase),
        active * np.cos(phase),
        active * np.sin(2 * phase),
        active * np.cos(2 * phase),
    ].astype("f4")


def dataset(takes, labels):
    rest = takes[0].rot[0]
    q = Rotation.from_matrix(rest).as_quat()
    segments = [[], []]
    for take, label in zip(takes, labels):
        # Split before filtering, also keeping a mirror on its original side.
        split = int(len(take) * 0.9)
        for group, part in zip(segments, (slice(0, split), slice(split, None))):
            t = take.slice(part)
            delta = t.rot @ rest.transpose(0, 2, 1)
            r = Rotation.from_matrix(delta.reshape(-1, 3, 3)).as_rotvec()
            y = np.c_[t.hip, r.reshape(len(t), -1), t.contacts].astype("f4")
            group.append((controls(t, label.split("/")[0]), y))
    targets = np.concatenate([y for _, y in segments[0]])
    mean = targets.mean(0)
    scale = np.maximum(targets.std(0), np.float32(0.065))
    scale[:3] = np.maximum(0.016, targets[:, :3].std(0))

    def pack(group):
        x, y, history, indices = [], [], [], []
        offset = 0
        for ctrl, pose in group:
            norm = (pose - mean) / scale
            x.append(ctrl)
            y.append(norm)
            # Previous, slower signal for the causal denoiser.
            h = lfilter([0.12], [1, -0.88], norm - norm[:1], axis=0) + norm[:1]
            history.append(np.vstack((norm[:1], h[:-1])))
            indices.append(np.arange(24, len(pose) - 2 * DELAY) + offset)
            offset += len(pose)
        return tuple(np.concatenate(v).astype("f4") for v in (x, y, history)) + (
            np.concatenate(indices),
        )

    return q, mean, scale, *(pack(group) for group in segments)


def evaluate(x, params):
    w, b, v, c, u, d = params
    a = np.tanh(x @ w + b)
    h = np.tanh(a @ v + c)
    return a, h, h @ u + d


def degrade(rng, y, history, i):
    # Stale arms, mismatched cuts, a locked carry and tracking noise.
    n = len(i)
    other = rng.choice(i, n)
    w = rng.uniform(0, 1, (n, 1)).astype("f4") ** 2
    pose = y[i].copy()
    pose[:, UPPER] += w * (y[other, UPPER] - pose[:, UPPER])
    locked = rng.random(n) < 0.25
    pose[locked, 33:45] = history[i[locked], 33:45]
    past = history[i].copy()
    past[:, UPPER] += 0.3 * w * (y[other, UPPER] - past[:, UPPER])
    return np.c_[pose, past] + rng.standard_normal((n, 142), dtype="f4") * 0.10


def fit(data, generate):
    ctrl, y, history, indices = data
    rng = np.random.default_rng(518 if generate else 519)
    width = [81 if generate else 142, WIDTH, WIDTH, 71 if generate else 39]
    steps = 6500 if generate else 3600

    def batch(step, params):
        i = rng.choice(indices, 384)
        if generate:
            # Denoising + closed-loop training. Predict from 100 ms ago,
            # sometimes feeding back two consecutive predictions, detached.
            state = y[i - DELAY] + rng.standard_normal((len(i), 71), dtype="f4") * 0.25
            state[rng.random(len(i)) < 0.25] = 0
            for _ in range((step % 3) if step > 800 else 0):
                state = evaluate(np.c_[ctrl[i], state], params)[2]
                i += DELAY
            x, truth = np.c_[ctrl[i], state], y[i]
        else:
            x, truth = degrade(rng, y, history, i), y[i, UPPER]
        return x, truth

    weights = np.ones((2, width[-1]), "f4")
    if generate:
        weights[0, 45:] *= 1.6
        weights[1, -2:] *= 1.8
    return optimize(rng, width, steps, batch, weights)


def optimize(rng, width, steps, batch, weights):
    """Fit a two-hidden-layer tanh decoder using Adam and weighted Huber loss."""
    params = []
    for m, n in itertools.pairwise(width):
        params += [
            rng.normal(0, 1 / np.sqrt(m), (m, n)).astype("f4"),
            np.zeros(n, "f4"),
        ]
    mom, var = ([np.zeros_like(w) for w in params] for _ in range(2))
    for step in range(1, steps + 1):
        x, truth = batch(step, params)
        a, h, pred = evaluate(x, params)
        err = np.clip(pred - truth, -1.0, 1.0)
        for weight in weights:
            err *= weight
        dh = (err @ params[4].T) * (1 - h * h)
        da = (dh @ params[2].T) * (1 - a * a)
        grads = (x.T @ da, da.sum(0), a.T @ dh, dh.sum(0), h.T @ err, err.sum(0))
        lr = 0.00012 + 0.0016 * (0.5 + 0.5 * np.cos(np.pi * step / steps))
        for p, g, m, v in zip(params, grads, mom, var):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= (
                lr
                * np.sqrt(1 - 0.999**step)
                / (1 - 0.9**step)
                * m
                / (np.sqrt(v) + 1e-7)
            )
        if step % 1000 == 0:
            print(
                "training",
                step,
                np.abs(pred - truth).mean(),
                flush=True,
            )
    return params


def measure(data, mean, scale, generator, refiner):
    x, y, hist, i = data
    noisy = degrade(np.random.default_rng(52), y, hist, i)
    refined = evaluate(noisy, refiner)[2]

    def angles(pred, truth, columns):
        def rotations(z):
            return Rotation.from_rotvec(
                (z * scale[columns] + mean[columns]).reshape(-1, 3)
            )

        delta = rotations(pred) * rotations(truth).inv()
        return float(np.degrees(delta.magnitude()).mean())

    # Run three predictions with no ground truth feedback. Keep within each take.
    state = np.zeros((len(i), 71), "f4")
    for k in range(3):
        state = evaluate(np.c_[x[i + k * DELAY], state], generator)[2]
    truth = y[i + 2 * DELAY]
    return {
        "windows": len(i),
        "corrupted_upper_deg": angles(noisy[:, UPPER], y[i, UPPER], UPPER),
        "refined_upper_deg": angles(refined, y[i, UPPER], UPPER),
        "generated_deg": angles(state[:, 3:69], truth[:, 3:69], slice(3, 69)),
        "generated_hip_mm": float(
            1000 * np.linalg.norm((state - truth)[:, :3] * scale[:3], axis=1).mean()
        ),
        "support_mae": float(np.abs((state - truth)[:, -2:] * scale[-2:]).mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "directory", type=Path, help="Compiled biped assets and provenance"
    )
    args = parser.parse_args()
    import provenance
    import sgmm

    db = (args.directory / "locomotion.sgmm").read_bytes()
    from biped import compiled

    record = compiled(args.directory)
    provenance.audit(record["sources"], compiled=True)
    source = record["outputs"]["locomotion.sgmm"]
    if hashlib.sha256(db).hexdigest() != source["sha256"]:
        raise ValueError("Recompile the credited database before training")
    _, _, takes = sgmm.decode(db, 22)
    rest, mean, scale, train, test = dataset(takes, source["takes"])
    generator, refiner = fit(train, True), fit(train, False)
    report = measure(test, mean, scale, generator, refiner)
    print(report)
    # Input-major matrices let the CPU accumulate adjacent outputs together.
    for name, params in [("generate", generator), ("refine", refiner)]:
        blob = b"KZ01" + b"".join(
            w.astype("<f4").tobytes() for w in (rest, mean, scale, *params)
        )
        (args.directory / (name + ".bin")).write_bytes(blob)
        report[name + "_sha256"] = hashlib.sha256(blob).hexdigest()
    report.update(
        training_windows=len(train[-1]),
        trainer_sha256=hashlib.sha256(HERE.read_bytes()).hexdigest(),
        source=source,
        columns=record["recipe"]["joint_names"],
        sources=record["sources"],
        processing="100STYLE Neutral retargeted to the target rig, mirrored, phase labelled from stance. Trained recurrent pose and support prediction and causal upper-body denoising. Final tenth of each take withheld. Retain ATTRIBUTION.txt and provenance.json.",
    )
    (args.directory / "controllers.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
