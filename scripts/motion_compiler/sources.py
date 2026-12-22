"""Sample absolute world transforms in a common +Y up, +Z forward frame."""

import csv
import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

HZ = 60


def inv(r):
    return r.swapaxes(-1, -2)


def apply(r, v):
    return (r @ v[..., None])[..., 0]


def yaw(angle):
    return Rotation.from_euler("y", np.asarray(angle)[..., None]).as_matrix()


def local(g, parents):
    r = g.copy()
    r[..., 1:, :, :] = inv(g[..., parents[1:], :, :]) @ g[..., 1:, :, :]
    return r


class GLB:
    def __init__(self, path):
        buf = Path(path).expanduser().read_bytes()
        end = 20 + struct.unpack_from("<I", buf, 12)[0]
        self.doc = json.loads(buf[20:end])
        self.data = buf[end + 8 :]
        self.nodes = self.doc["nodes"]
        self.index = {v.get("name"): i for i, v in enumerate(self.nodes)}
        self.parent = {c: i for i, v in enumerate(self.nodes) for c in v.get("children", [])}

    def read(self, i, *, joints=False):
        a = self.doc["accessors"][i]
        view = self.doc["bufferViews"][a["bufferView"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
        types = {5121: "u1", 5123: "<u2"} if joints else {5126: "<f4"}
        if a["componentType"] not in types or "sparse" in a:
            raise ValueError("Expected dense float data or unsigned joint indices")
        dtype = np.dtype(types[a["componentType"]])
        step = dtype.itemsize
        return np.ndarray(
            (a["count"], width), dtype, self.data, start, (view.get("byteStride", step * width), step)
        )

    def sample(self, names, clip=None, *, include_scale=False):
        tracks = {}
        duration = 0
        if clip:
            anim = next(a for a in self.doc["animations"] if a["name"] == clip)
            for c in anim["channels"]:
                target = c["target"]
                if target["path"] not in ("translation", "rotation", "scale"):
                    continue
                s = anim["samplers"][c["sampler"]]
                if s.get("interpolation", "LINEAR") not in ("LINEAR", "STEP"):
                    raise ValueError("Only LINEAR and STEP glTF tracks supported")
                t = self.read(s["input"])[:, 0]
                duration = max(duration, float(t[-1]))
                tracks[target["node"], target["path"]] = (
                    t,
                    self.read(s["output"]),
                    s.get("interpolation"),
                )
        clock = np.linspace(0, duration, round(duration * HZ) + 1)
        result = {}

        def visit(i):
            if i in result:
                return result[i]
            node = self.nodes[i]
            if "matrix" in node:
                raise ValueError("Use TRS nodes")

            def value(key, default):
                if (i, key) not in tracks:
                    return np.broadcast_to(node.get(key, default), (len(clock), len(default)))
                t, v, mode = tracks[i, key]
                if len(t) == 1:
                    return np.repeat(v, len(clock), 0)
                u = clock.clip(t[0], t[-1])
                if mode == "STEP":
                    return v[t.searchsorted(u, side="right") - 1]
                if key == "rotation":
                    return Slerp(t, Rotation.from_quat(v))(u).as_quat()
                return interp1d(t, v, axis=0)(u)

            scale = value("scale", [1] * 3)
            if (scale <= 0).any() or not np.allclose(scale, scale[:, :1], atol=1e-5):
                raise ValueError(f"Bake nonuniform scale on {node['name']}")
            p = value("translation", [0] * 3)
            r = Rotation.from_quat(value("rotation", [0, 0, 0, 1])).as_matrix()
            if i in self.parent:
                h, g, parent_scale = visit(self.parent[i])
                p, r = h + apply(g, parent_scale * p), g @ r
                scale = scale * parent_scale
            result[i] = p, r, scale
            return result[i]

        fields = 3 if include_scale else 2
        return tuple(np.stack(v, 1) for v in zip(*(visit(self.index[n])[:fields] for n in names)))


def bvh(src, clip, names):
    path = Path(src["path"].format(clip, style=src.get("style"))).expanduser()
    header, body = path.read_text().split("MOTION")
    frame, interval, body = body.strip().split("\n", 2)
    a = np.fromstring(body, sep=" ").reshape(int(frame.split()[-1]), -1)
    rate = round(1 / float(interval.split()[-1]))
    if rate < HZ or rate % HZ:
        raise ValueError("Use BVH at a multiple of 60 Hz")
    first, last = int(src.get("t_pose", False)), len(a)
    if "cuts" in src:
        with Path(src["cuts"]).expanduser().open(encoding="utf-8-sig") as f:
            cuts = next((row for row in csv.DictReader(f) if row["STYLE_NAME"] == src["style"]), None)
            if cuts is None:
                raise ValueError(f"No frame cuts for {src['style']}")
        first, last = (int(cuts[clip + s]) for s in ("_START", "_STOP"))
    if not 0 <= first < last <= len(a):
        raise ValueError(f"Invalid cut for {clip}")
    a = np.vstack((a[0], a[first : last : rate // HZ]))
    stack, world = [], {}
    col = 0
    for line in header.splitlines():
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0] in ("ROOT", "JOINT", "End"):
            stack.append(tokens[1])
        elif tokens[0] == "}":
            stack.pop()
        elif tokens[0] == "CHANNELS":
            width = int(tokens[1])
            if (width != 3 and col) or (
                not col and tokens[2:5] != ["Xposition", "Yposition", "Zposition"]
            ):
                raise ValueError(line)
            col += width
            order = "".join(v[0] for v in tokens[-3:])
            r = Rotation.from_euler(order, a[:, col - 3 : col], degrees=True).as_matrix()
            world[stack[-1]] = world[stack[-2]] @ r if len(stack) > 1 else r
    g = np.stack([world[n] for n in names], 1)
    if src.get("t_pose"):
        g = g @ inv(g[0])
    return a[1:, :3] * 0.01, g[1:]


def log(r):
    return Rotation.from_matrix(r.reshape(-1, 3, 3)).as_rotvec().reshape(r.shape[:-1])


def exp(v):
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(*v.shape[:-1], 3, 3)


@dataclass
class Take:
    root: np.ndarray  # world XYZ, continuous yaw
    hip: np.ndarray  # heading-local XYZ
    rot: np.ndarray  # heading-local hips, parent-local remaining rotations
    contacts: np.ndarray | None = None

    def __len__(self):
        return len(self.root)

    def slice(self, key):
        return Take(
            self.root[key],
            self.hip[key],
            self.rot[key],
            None if self.contacts is None else self.contacts[key],
        )


class Rig:
    def __init__(self, target, cfg):
        self.names = names = cfg["joint_names"]
        self.parents = [-1]
        for i, n in enumerate(names[1:], 1):
            parent = target.nodes[target.parent[target.index[n]]]["name"]
            self.parents.append(names.index(parent, 0, i))
        pos, g = target.sample(names)
        self.rest, self.bind = pos[0], g[0]
        self.swap = np.arange(len(names))
        for i, j in cfg["mirror_pairs"]:
            self.swap[i], self.swap[j] = j, i
        self.feet = cfg["ankles"]
        self.knees = [self.parents[i] for i in self.feet]
        self.axes = np.array(cfg["knee_axes"])
        self.sole = np.array(cfg["sole"])

    def fk(self, take, world=False):
        g = take.rot.copy()
        p = np.empty(g.shape[:-1])
        p[:, 0] = take.hip
        if world:
            frame = yaw(take.root[:, 3])
            p[:, 0] = take.root[:, :3] + apply(frame, take.hip)
            g[:, 0] = frame @ g[:, 0]
        for i, j in enumerate(self.parents[1:], 1):
            g[:, i] = g[:, j] @ g[:, i]
            p[:, i] = p[:, j] + apply(g[:, j] @ inv(self.bind[j]), self.rest[i] - self.rest[j])
        return p, g

    def mirror(self, take):
        reflection = np.diag([-1, 1, 1])
        _, g = self.fk(take)
        delta = (g @ inv(self.bind))[:, self.swap]
        mirrored = reflection @ delta @ reflection @ self.bind
        return Take(
            take.root * [-1, 1, 1, -1],
            take.hip @ reflection,
            local(mirrored, self.parents),
            None if take.contacts is None else take.contacts[:, ::-1],
        )


def load_clips(rig, src):
    names = src.get("map", rig.names)
    capture = src["path"].endswith(".bvh")
    if not capture:
        donor = GLB(src["path"])
        motion = GLB(src["motion"]) if "motion" in src else donor
        _, basis = donor.sample(names, src.get("reference"))
    scale = src.get("scale", 1)
    for label, clip in src["clips"].items():
        if capture:
            hip, delta = bvh(src, clip, names)
            f = delta[:, 0, :, 2]
            angle = gaussian_filter1d(np.unwrap(np.arctan2(f[:, 0], f[:, 2])), 8, mode="nearest")
            root = gaussian_filter1d(hip, 6, axis=0, mode="nearest")
            root[:, 1] = 0
        else:
            extra = [src["root"]] if "root" in src else []
            p, g = motion.sample(names + extra, clip)
            hip = p[:, 0]
            delta = g[:, : len(names)] @ inv(basis[0])
            root = np.zeros_like(hip)
            angle = np.zeros(len(hip))
            if extra:
                root = p[:, -1].copy()
                _, rest = donor.sample(extra)
                forward = (g[:, -1] @ inv(rest[0, 0]))[:, :, 2]
                angle = np.unwrap(np.arctan2(forward[:, 0], forward[:, 2]))
        frame = yaw(-angle)
        h = apply(frame, hip - root) * scale
        rot = local(frame[:, None] @ delta @ rig.bind, rig.parents)
        if label in src.get("turns", {}):
            # These stepping clips are already in the actor's turning frame.
            u = ((np.linspace(0, 1, len(h)) - 0.14) / 0.72).clip(0, 1)
            angle = np.deg2rad(src["turns"][label]) * u**2 * (3 - 2 * u)
        take = Take(np.c_[root * scale, angle], h, rot)
        if src.get("align_floor", False):
            p, g = rig.fk(take)
            sole = p[:, rig.feet, None] + rig.sole @ inv(g[:, rig.feet])
            floor = sole[..., 1].min((1, 2))
            bias = np.percentile(floor, 15)
            if capture:
                # Follow slow height changes in long captures, capping the
                # correction like SGL's reference to retain running flight.
                bias = gaussian_filter1d(np.minimum(floor, bias + 0.018), 2, mode="nearest")
            h[:, 1] -= bias
        yield label, take
