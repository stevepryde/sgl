"""Learn the missing 60 Hz pelvis and leg poses inside recorded SGMM takes."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import provenance
import sgmm
from sources import log


# Interpolate four fixed samples, leaving two learned degrees of freedom
# per channel. Both basis functions vanish at all four observed samples.
def basis():
    t = np.arange(2, 11, dtype=float)
    knots = np.array([0, 1, 11, 12])
    cubic = np.array(
        [np.prod([(t - j) / (i - j) for j in knots if i != j], axis=0) for i in knots]
    ).T
    w = np.prod(t[:, None] - knots, axis=1) / 900
    return cubic, np.stack([w, w * (t - 6) / 3], axis=1)


def windows(take, columns):
    pose = np.column_stack((take.hip, log(take.rot[:, columns]).reshape(len(take), -1)))
    # Frame -1 gives us the outgoing velocity. No window spans a take boundary.
    a, b, c, d = (pose[i : i + len(pose) - 13] for i in (0, 1, 12, 13))
    x = np.column_stack((b, b - a, d, d - c, take.contacts[1:-12], take.contacts[13:]))
    cubic, _ = basis()
    base = cubic @ np.stack([b, 2 * b - a, c, d], axis=1)
    truth = np.stack([pose[i : i + len(b)] for i in range(3, 12)], axis=1)
    return x, base, truth


def normalize(x):
    return x.mean(0), x.std(0).clip(1e-5)


def forward(params, x):
    w, b, v, c, u, d = params
    a = np.tanh(x @ w + b)
    h = np.tanh(a @ v + c)
    return a, h, h @ u + d


def train(x, y):
    rng = np.random.default_rng(42)
    params = []
    for n, m in [(100, 96), (96, 96), (96, 48)]:
        params.extend(
            [(rng.normal(size=(n, m)) / np.sqrt(n)).astype("f4"), np.zeros(m, "f4")]
        )
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    step = 0
    for epoch in range(40):
        order = rng.permutation(len(x))
        lr = 0.002 if epoch < 30 else 0.0005
        for i in range(0, len(order), 512):
            rows = order[i : i + 512]
            batch = x[rows]
            a, h, out = forward(params, batch)
            err = (out - y[rows]) / len(rows)
            dh = (err @ params[4].T) * (1 - h * h)
            da = (dh @ params[2].T) * (1 - a * a)
            grads = (
                batch.T @ da,
                da.sum(0),
                a.T @ dh,
                dh.sum(0),
                h.T @ err,
                err.sum(0),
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


def error(estimate, truth):
    def rotations(x):
        return Rotation.from_rotvec(x[..., 3:].reshape(-1, 3))

    diff = rotations(estimate) * rotations(truth).inv()
    return {
        "mean_joint_degrees": float(np.degrees(diff.magnitude()).mean()),
        "mean_hip_mm": float(
            1000 * np.linalg.norm((estimate - truth)[..., :3], axis=2).mean()
        ),
    }


def fit(takes, columns):
    # Split before windowing. Matched spans of each take and its mirror
    # stay on the same side, with no shared endpoint or history samples.
    training, held = [], []
    for take in takes:
        cut = 9 * len(take) // 10
        for group, section in [(training, slice(None, cut)), (held, slice(cut, None))]:
            part = take.slice(section)
            if len(part) >= 14:
                group.append(windows(part, columns))
    if not training or not held:
        raise ValueError(
            "Need a take long enough for independent training and validation gaps"
        )
    x, base, truth = map(np.concatenate, zip(*training))
    _, residual = basis()
    y = (np.linalg.pinv(residual) @ (truth - base)).reshape(len(x), 48)
    xm, xs = normalize(x)
    ym, ys = normalize(y)
    params = train(
        ((x - xm) / xs).clip(-4, 4).astype("f4"), ((y - ym) / ys).astype("f4")
    )
    q, baseline, target = map(np.concatenate, zip(*held))
    prediction = forward(params, ((q - xm) / xs).clip(-4, 4).astype("f4"))[-1]
    adjustment = (ym + ys * prediction.clip(-4, 4)).reshape(len(q), 2, 24)
    # Measure the same bounded corrections that the runtime applies.
    vectors = adjustment.reshape(len(q), 2, 8, 3)
    limits = np.array([0.05] + [0.35] * 7)
    lengths = np.linalg.norm(vectors, axis=-1)
    vectors /= np.maximum(1, lengths / limits)[..., None]
    stats = {
        "training_windows": len(x),
        "held_out_windows": len(q),
        "cubic": error(baseline, target),
        "network": error(baseline + residual @ adjustment, target),
    }
    arrays = [xm, xs, ym, ys, *(p.T for p in params)]
    data = np.concatenate([a.ravel() for a in arrays]).astype("<f4")
    if not np.isfinite(data).all():
        raise ValueError("Non-finite training result")
    return struct.pack("<4s7H", b"SGTN", 1, *columns[1:]) + data.tobytes(), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "--legs",
        required=True,
        nargs=6,
        type=int,
        help="Left thigh, shin, foot and right thigh, shin, foot columns",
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
    columns = [0, *args.legs]
    if (
        len(set(columns)) != 7
        or min(columns) < 0
        or max(columns) >= takes[0].rot.shape[1]
    ):
        raise ValueError("Invalid leg binding")
    data, results = fit(takes, columns)
    report = {
        "database": source,
        "sources": list(sources.values()),
        "columns": [record["recipe"]["joint_names"][i] for i in columns],
        "processing": "12-tick missing motion windows, last tenth of each take held out. "
        "Paired leg and pelvis residuals fitted with a 96x96 tanh MLP. "
        "Retain the supplied source credits and terms with these weights.",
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
