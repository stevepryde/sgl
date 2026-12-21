"""SGL SGMM v1 locomotion databases and SGMT v1 actions."""

import struct

import numpy as np
from scipy.spatial.transform import Rotation

from sources import HZ, Take, apply, inv, log, yaw


def features(rig, take):
    n = len(take)
    out = np.zeros((n, 30), dtype="<f4")
    root = take.root[:, :3]
    angle = take.root[:, 3]
    frame = yaw(angle)
    i = np.arange(n)
    for k, horizon in enumerate((12, 24, 36)):
        future = (i + horizon).clip(max=n - 1)
        d = apply(inv(frame), root[future] - root)
        turn = angle[future] - angle
        out[:, 4 * k : 4 * k + 4] = np.c_[d[:, 0], d[:, 2], np.sin(turn), np.cos(turn)]

    prev, nxt = (i - 1).clip(min=0), (i + 1).clip(max=n - 1)

    def velocity(p):
        travel = root[nxt] - root[prev] + (apply(frame[nxt], p[nxt]) - apply(frame[prev], p[prev]))
        return apply(inv(frame), travel) * (HZ / (nxt - prev))[:, None]

    pos, _ = rig.fk(take)
    for offset, ankle in zip((12, 18), rig.feet):
        out[:, offset : offset + 6] = np.c_[pos[:, ankle], velocity(pos[:, ankle])]
    out[:, 24:27] = velocity(take.hip)
    rotations = take.rot[:, [0, *rig.knees]]
    rates = log(rotations[1:] @ inv(rotations[:-1])) * HZ
    out[1:, 27] = rates[:, 0, 1]
    out[1:, 28:] = (rates[:, 1:] * rig.axes).sum(-1)
    return out


def weights(tables):
    mean, m2 = np.zeros(30), np.zeros(30)
    count = 0
    for table in tables:
        for row in table[:-36]:
            count += 1
            delta = row - mean
            mean += delta / count
            m2 += delta * (row - mean)
    if not count:
        raise ValueError("Need a take with 36 successors")
    deviation = np.sqrt(m2 / count)
    result = np.zeros(30)
    start = 0
    for end, weight in zip((12, 15, 18, 21, 24, 27, 30), (2.2, 1.0, 0.7, 1.0, 0.7, 1.0, 0.4)):
        scale = sum(deviation[start:end]) / (end - start)
        if scale > 0:
            result[start:end] = weight / scale
        start = end
    result[:12].reshape(3, 4)[:, :2] *= 1.25
    return result.astype("<f4")


def _contacts(c):
    if not ((0 <= c) & (c <= 1)).all():
        raise ValueError("Invalid contacts")
    u = np.floor((c * 65535).astype(float) + 0.5).astype("<u2")
    for threshold in (0.32, 0.65):
        high = c > np.float32(threshold)
        rounded = u.astype("f4") / 65535 > np.float32(threshold)
        u[high & ~rounded] += 1
        u[~high & rounded] -= 1
    return u


def _rows(j):
    return np.dtype(
        [
            ("root", "<f4", 3),
            ("hip", "<u2", 3),
            ("contact", "<u2", 2),
            ("omit", "u1", ((j + 3) // 4,)),
            ("q", "<u2", (j, 3)),
        ]
    )


def _quats(take):
    return (
        Rotation.from_matrix(take.rot.reshape(-1, 3, 3))
        .as_quat()
        .astype("<f4")
        .reshape(len(take), -1, 4)
    )


def _pack_block(root, hip, contact, q):
    n, j, _ = q.shape
    rows = np.zeros(n, _rows(j))
    rows["root"] = root[:, [0, 2, 3]]
    rows["contact"] = _contacts(contact)
    q = q / np.linalg.norm(q, axis=2, keepdims=True)
    omit = np.abs(q).argmax(2).astype("u1")
    for k in range(j):
        rows["omit"][:, k // 4] |= omit[:, k] << (2 * (k % 4))
    keep = omit[:, :, None] != np.arange(4)
    q *= np.where(q[~keep].reshape(n, j, 1) < 0, -1, 1)
    values = np.c_[hip, q.reshape(n, -1)]
    stored = np.c_[np.ones_like(hip, bool), keep.reshape(n, -1)]
    lo = values.min(0, where=stored, initial=np.inf)
    hi = values.max(0, where=stored, initial=-np.inf)
    lo[lo > hi] = 0
    hi[hi == -np.inf] = 0
    lo32, hi32 = lo.astype("<f4"), hi.astype("<f4")
    if not np.isfinite(hi32 - lo32).all():
        raise ValueError("Overflowing block range")
    span = hi32.astype(float) - lo32.astype(float)
    u = np.floor((values.astype(float) - lo32.astype(float)) / np.where(span, span, 1) * 65535 + 0.5)
    rows["hip"] = u[:, :3]
    rows["q"] = u[:, 3:].reshape(q.shape)[keep].reshape(n, j, 3)
    return np.c_[lo32, hi32].astype("<f4").tobytes() + rows.tobytes()


def encode(rig, takes):
    if not takes or any(
        len(t) < 2
        or t.contacts is None
        or not np.isfinite(t.contacts).all()
        or np.any(t.root[:, 1])
        for t in takes
    ):
        raise ValueError("Expected grounded takes with contacts")
    tables = [features(rig, t) for t in takes]
    scales = weights(tables)
    rows = np.concatenate(tables)
    j = len(rig.names)
    data = bytearray(struct.pack("<4sHHIII", b"SGMM", 1, j, len(rows), len(takes), 0))
    data.extend(scales.tobytes())
    data.extend(np.array(list(map(len, takes)), "<u4").tobytes())
    data.extend(rows.tobytes())
    columns = [
        np.concatenate([getattr(t, k) for t in takes]).astype("<f4") for k in ("root", "hip", "contacts")
    ]
    columns.append(np.concatenate([_quats(t) for t in takes]))
    for i in range(0, len(rows), 256):
        data.extend(_pack_block(*(c[i : i + 256] for c in columns)))
    return bytes(data)


def decode(data, joints=None):
    """Validate all sections before returning (scales, features, takes)."""
    if len(data) < 140:
        raise ValueError("Truncated header")
    magic, version, j, n, t, reserved = struct.unpack_from("<4sHHIII", data)
    if magic != b"SGMM" or version != 1 or reserved or not j or (joints is not None and j != joints):
        raise ValueError("Invalid header")
    dtype = _rows(j)
    channels = 3 + j * 4
    size = 140 + t * 4 + n * (120 + dtype.itemsize) + ((n + 255) // 256) * channels * 8
    if not 0 < t <= n or size != len(data):
        raise ValueError("Invalid database size")
    scales = np.frombuffer(data, "<f4", 30, 20)
    lengths = np.frombuffer(data, "<u4", t, 140)
    if not lengths.all() or lengths.sum() != n or lengths.max() <= 36:
        raise ValueError("Invalid take lengths")
    offset = 140 + 4 * t
    table = np.frombuffer(data, "<f4", 30 * n, offset).reshape(n, 30)
    if (scales < 0).any() or not np.isfinite(table * scales).all():
        raise ValueError("Invalid search table")
    offset += 120 * n
    parts = []
    for i in range(0, n, 256):
        m = min(256, n - i)
        lo, hi = np.frombuffer(data, "<f4", channels * 2, offset).reshape(-1, 2).T
        offset += channels * 8
        rows = np.frombuffer(data, dtype, m, offset)
        offset += m * dtype.itemsize
        if (lo > hi).any() or not np.isfinite(hi - lo).all() or not np.isfinite(rows["root"]).all():
            raise ValueError("Invalid block")
        if j % 4 and (rows["omit"][:, -1] >> (2 * (j % 4))).any():
            raise ValueError("Nonzero padding")
        k = np.arange(j)
        omit = (rows["omit"][:, k // 4] >> (2 * (k % 4))) & 3
        keep = omit[:, :, None] != np.arange(4)
        unused = ~keep.any(0).ravel()
        if lo[3:][unused].any() or hi[3:][unused].any():
            raise ValueError("Nonzero unused range")
        hip = lo[:3] + (hi[:3] - lo[:3]) * (rows["hip"].astype("f4") / 65535)
        q = np.zeros((m, j, 4), "f4")
        q[keep] = rows["q"].ravel()
        q = (lo[3:] + (hi[3:] - lo[3:]) * (q.reshape(m, -1) / 65535)).reshape(m, j, 4)
        q[~keep] = 0
        squared = (q * q).sum(2)
        if not np.isfinite(hip).all() or not (squared <= 1).all():
            raise ValueError("Impossible pose")
        q[~keep] = np.sqrt(1 - squared.ravel())
        rot = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(m, j, 3, 3)
        root = np.insert(rows["root"], 1, 0, axis=1)
        parts.append((root, hip, rot, rows["contact"].astype("f4") / 65535))
    all_rows = Take(*(np.concatenate(c) for c in zip(*parts)))
    ends = np.cumsum(lengths)
    return scales, table, [all_rows.slice(slice(a, b)) for a, b in zip([0, *ends[:-1]], ends)]


def action(take, window=None):
    n = len(take)
    if n < 2 or (window is not None and not 0 <= window[0] < window[1] < n):
        raise ValueError("Invalid action or warp window")
    q = _quats(take)
    data = bytearray(struct.pack("<4sHHII", b"SGMT", 1, q.shape[1], n, int(window is not None)))
    if window is not None:
        data.extend(struct.pack("<II", *window))
    for i in range(n):
        raw = take.contacts[i] if take.contacts is not None else None
        contacts = raw if (raw is not None and np.isfinite(raw).all()) else None
        data.extend(struct.pack("<7fB", *take.root[i], *take.hip[i], int(contacts is not None)))
        if contacts is not None:
            _contacts(np.asarray(contacts))
            data.extend(struct.pack("<2f", *contacts))
        data.extend(q[i].tobytes())
    if not all(np.isfinite(x.astype("f4")).all() for x in (take.root, take.hip, q)):
        raise ValueError("Nonfinite action")
    return bytes(data)
