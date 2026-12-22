"""Learn a conditional flow over whole upper-body movements."""

# Adapted from sgl-tech 2373218, Steve Pryde (MIT). See crates/sgl-3d/src/content/animation/motion/LICENSE-sgl-tech.txt.
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from controllers import WIDTH, evaluate, optimize
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

KNOTS = 17
ANCHORS = [3, 8, 13]
LATENT = 24


def windows(rig, take, rng):
    # Work in the heading frame. Retain both wrists relative to their
    # shoulders, and chest rotation relative to the pelvis, so the legs
    # and root can follow a completely different path during playback.
    pos, rot = rig.fk(take)
    chest = Rotation.from_matrix(rot[:, 0].transpose(0, 2, 1) @ rot[:, 3])
    wrist = Rotation.from_matrix(take.rot[:, 9])
    samples = np.c_[
        pos[:, 9] - pos[:, 7],
        pos[:, 8] - pos[:, 7],
        chest.as_rotvec().clip(-0.8, 0.8),
        wrist.as_rotvec().clip(-1, 1),
        pos[:, 13] - pos[:, 11],
    ]
    samples = gaussian_filter1d(samples, 2.25, axis=0)
    n = len(take)
    # Vary both the approach and exit. Time reversal adds the inverse
    # reaches without reversing gravity or learned foot contacts.
    span = rng.uniform(min(n - 1, 34), min(n - 1, 104), size=(96, 1))
    t = rng.random(span.shape) * (n - 1 - span) + span * np.linspace(0, 1, KNOTS)
    t[::2] = t[::2, ::-1]
    i = np.minimum(t.astype(int), n - 2)
    x = samples[i] + (samples[i + 1] - samples[i]) * (t - i)[..., None]
    reach = x[:, :, :3]
    moving = np.linalg.norm(np.ptp(reach, axis=1), axis=1) > 0.18
    forward = np.mean(reach[:, ANCHORS, 2], axis=1) > 0.025
    return x[moving & forward]


def train(x, held, rng):
    # One latent vector describes the entire performance. Whiten the
    # principal components so one noise level works for all axes.
    mean = x.mean(0)
    scale = np.maximum(x.std((0, 1)), 0.06)
    flat = ((x - mean) / scale).reshape(len(x), -1)
    values, vectors = np.linalg.eigh(flat.T @ flat / len(flat))
    basis = vectors[:, -LATENT:]
    std = np.sqrt(values[-LATENT:])
    z = (flat @ basis / std).astype("f4")
    decode = (basis.T * std[:, None]) * np.tile(scale, KNOTS)
    goals = x[:, ANCHORS, :3].reshape(-1, 9).astype("f4")

    # Reserve unconditional batches for visible movements. Without this
    # selection the model mostly offers small adjustments near the hip.
    hand = x[:, 3:14, :3]
    span = np.linalg.norm(np.ptp(hand, axis=1), axis=1)
    active = np.flatnonzero(
        (span > 0.36) & (hand[:, :, 1].max(1) > -0.12) & (hand[:, :, 2].mean(1) > 0.08)
    )

    def batch(_step, _params):
        i = rng.integers(len(z), size=256)
        i[:64] = rng.choice(active, size=64)
        t = rng.random((len(i), 1), dtype="f4")
        noise = rng.standard_normal(z[i].shape, dtype="f4")
        # Straight paths from Gaussian noise to motion. Regress the
        # endpoint, which also specifies the velocity (endpoint - x)/(1-t).
        state = noise * (1 - t) + z[i] * t
        g = goals[i] + 0.022 * rng.standard_normal((len(i), 9), dtype="f4")
        # A wrist cannot sit inside its shoulder. All zeros therefore
        # unambiguously request a performance without any goals.
        g[:64] = 0
        return np.c_[state, 2 * t - 1, 5 * g], z[i]

    params = optimize(rng, [LATENT + 10, WIDTH, WIDTH, LATENT], 20000, batch, [])
    # Evaluate raw generation before gameplay's reach and safety constraints.
    g = held[:, ANCHORS, :3].reshape(-1, 9)
    state = rng.standard_normal((len(g), LATENT))
    for i in range(8):
        inp = np.c_[state, np.full(len(g), i / 4 - 1), 5 * g]
        state += (evaluate(inp, params)[2] - state) / (8 - i)
    prediction = (state @ decode).reshape(held.shape) + mean
    error = np.linalg.norm(prediction[:, ANCHORS, :3] - held[:, ANCHORS, :3], axis=2)
    report = {
        "training_windows": len(x),
        "unprompted_subset": len(active),
        "held_out_windows": len(held),
        "held_out_mean_wrist_error_mm": float(error.mean() * 1000),
    }
    return b"KZG1" + b"".join(
        a.astype("<f4").tobytes() for a in [mean, decode, *params]
    ), report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--actions", nargs="+", default=["UAL1", "UAL2"])
    parser.add_argument(
        "--hold-out", nargs="+", default=["Interact", "Punch", "Consume"]
    )
    parser.add_argument(
        "directory", type=Path, help="Compiled biped assets and provenance"
    )
    args = parser.parse_args()
    compiler = Path(__file__).parent
    import provenance
    from train_transitions import Rig, action_takes, verified

    from biped import compiled

    record = compiled(args.directory)
    sources = provenance.audit(record["sources"], compiled=True)
    cfg = record["recipe"]
    rig = Rig(verified(sources[cfg["target"]], "path"), cfg)
    rng = np.random.default_rng(421)
    groups = [[], []]
    labels = [[], []]
    for label, pair, held in action_takes(
        rig, cfg, sources, args.actions, args.hold_out
    ):
        data = np.concatenate([windows(rig, t, rng) for t in pair])
        if len(data):
            groups[held].append(data)
            labels[held].append(label)
    weights, report = train(*(np.concatenate(g) for g in groups), rng)
    print(report)
    report.update(
        sha256=hashlib.sha256(weights).hexdigest(),
        training_clips=labels[0],
        held_out_clips=labels[1],
        trainers={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                Path(__file__).with_name("controllers.py"),
                compiler / "sources.py",
                compiler / "train_transitions.py",
            ]
        },
        sources=record["sources"],
        columns=rig.names,
        processing="Retargeted the listed clips to the target rig, mirrored, smoothed, cropped, time-scaled and reversed upper-body movements. Learned a temporal basis and a conditional flow from noise with optional wrist goals to 17 samples of both wrists, left elbow, torso turn and left wrist articulation. Evaluation uses excluded clip families including their mirrors, before runtime constraints. Retain ATTRIBUTION.txt and provenance.json.",
    )
    (args.directory / "gestures.bin").write_bytes(weights)
    (args.directory / "gestures.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
