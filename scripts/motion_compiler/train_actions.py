"""Train up to three continuous forward action decoders from credited SGMT takes."""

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
    if (magic, version, joints) != (b"SGMT", 1, 22):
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
    x[:, kind] = 2
    x[:, 3] = 2 * t - 1
    for h in range(1, 6):
        x[:, 2 + 2 * h] = np.sin(h * np.pi * t)
        x[:, 3 + 2 * h] = np.cos(h * np.pi * t)
    x[:, 14:] = context
    return x


def train(takes, example, details=None):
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
    stats["details"] = 0
    if details:
        count = details(x, params)
        stats["details"] = count
        mean = np.r_[mean, np.zeros(count)]
        scale = np.r_[scale, np.ones(count)]
    return b"KZA1" + b"".join(
        p.astype("<f4").tobytes() for p in (mean, scale, *params)
    ), stats


def performance(kind, data, context):
    # Vary attack timing and lunge with approach, aim and loaded side.
    # Keep the original contacts and recovery outside the main effort.
    drive, side, plant = context
    t = np.arange(len(data))
    phase = t / t[-1]
    amount = np.sin(np.pi * phase) ** 2
    frame = sample(data, t + (1.6 * drive + plant) * amount)
    hip = frame[:, 4:7]
    hip[:, 1] -= 0.025 * drive * amount
    q = normalize(frame[:, 9:].reshape(-1, 22, 4))
    q[:, 0] = (
        Rotation.from_euler("y", 0.22 * side * amount[:, None])
        * Rotation.from_quat(q[:, 0])
    ).as_quat()
    speed = np.diff(frame[:, 2], prepend=frame[0, 2]) * 60
    return features(kind, phase, context), np.c_[
        hip, q.reshape(len(t), -1), frame[:, 7:9], speed, np.zeros((len(t), 4))
    ]


def main():
    from biped import compiled
    import provenance

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("actions", nargs="+")
    args = parser.parse_args()
    record = compiled(args.directory)
    provenance.audit(record["sources"], compiled=True)
    if len(args.actions) > 3:
        raise ValueError("At most three action slots per network")
    inputs, takes, slots = {}, [], []
    for name in args.actions:
        key = name + ".sgmt"
        source = record["outputs"][key]
        inputs[key] = source
        data = read_take(args.directory, key, inputs)
        if (
            np.ptp(data[:, [0, 1, 3]], axis=0).max() > 0.01
            or np.min(np.diff(data[:, 2])) < -0.001
        ):
            raise ValueError("Use a grounded forward action or a custom root track")
        q = data[:, 9:].reshape(-1, 22, 4)
        flip = np.sum(q[1:] * q[:-1], axis=2) < 0
        q[1:] *= np.cumprod(np.where(flip, -1.0, 1.0), axis=0)[:, :, None]
        takes.append(data)
        slots.append(
            dict(
                frames=len(data),
                warp=source.get("warp"),
                exit=source.get("exit"),
                travel_end=source.get("travel_end"),
                flight=source.get("airborne", []),
            )
        )
    weights, report = train(takes, performance)
    print(report)
    report.update(
        sha256=hashlib.sha256(weights).hexdigest(),
        inputs=inputs,
        slots=slots,
        columns=record["recipe"]["joint_names"],
        sources=record["sources"],
        processing="SGMT retargeted actions with conditional timing, yaw and hip offsets. Retain ATTRIBUTION.txt and provenance.json.",
    )
    (args.directory / "actions.bin").write_bytes(weights)
    (args.directory / "actions.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
