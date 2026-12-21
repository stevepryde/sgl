"""Pose operations only. Run contact cleanup and feature extraction afterwards."""

from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np
from scipy.spatial.transform import Rotation

from sources import HZ, Rig, Take, apply, exp, inv, log, yaw


class OfflineAugmenter(Protocol):
    # Declare every additional model, dataset and notice before reading any take.
    sources: list[dict]

    def augment(self, rig: Rig, take: Take) -> Take: ...
    def description(self) -> dict: ...


@dataclass
class Posture:
    offsets: dict  # joint name -> parent-frame rotation vector in degrees
    sources = ()

    def description(self):
        return {"posture_degrees": self.offsets}

    def augment(self, rig, take):
        rot = take.rot.copy()
        for name, degrees in self.offsets.items():
            i = rig.names.index(name)
            if i == 0 or i in rig.feet + rig.knees + [rig.parents[k] for k in rig.knees]:
                raise ValueError("Expected upper body joint")
            rot[:, i] = Rotation.from_rotvec(degrees, degrees=True).as_matrix() @ rot[:, i]
        return replace(take, rot=rot, contacts=None)


def cadence(loop, speed=1.0, cycles=1):
    """Repeat a straight cycle, dropping the shared boundary sample."""
    period = len(loop) - 1
    t = np.linspace(0, cycles * period, round(cycles * period / speed) + 1)
    i = np.minimum(t.astype(int), cycles * period - 1)
    phase = i % period
    w = (t - i)[:, None]

    def sample(x):
        return x[phase] + w * (x[phase + 1] - x[phase])

    root = sample(loop.root) + (i // period)[:, None] * (loop.root[-1] - loop.root[0])
    r = loop.rot[phase]
    rot = exp(w[:, None] * log(loop.rot[phase + 1] @ inv(r))) @ r
    return Take(root, sample(loop.hip), rot)


def curve(take, degrees_per_second):
    turn = np.arange(len(take)) * np.deg2rad(degrees_per_second) / HZ
    steps = apply(yaw((turn[1:] + turn[:-1]) / 2), np.diff(take.root[:, :3], axis=0))
    path = np.vstack((np.zeros(3), steps.cumsum(0)))
    return replace(take, root=np.c_[path, take.root[:, 3] + turn], contacts=None)


def transition(a, b, omega=16.0):
    """Inertialize local pose offsets. Filter velocity for the unbounded root."""
    dt = 1 / HZ
    t = np.arange(len(b) - 1) * dt
    decay = np.exp(-omega * t)

    # Seed the first new frame by advancing one outgoing tick exactly.
    def damp(offset, velocity):
        time = t.reshape((-1,) + (1,) * offset.ndim)
        return (offset + (velocity + omega * offset) * time) * np.exp(-omega * time)

    va = a.hip[-1] - a.hip[-2]
    vb = b.hip[1] - b.hip[0]
    h = b.hip[1:] + damp(a.hip[-1] + va - b.hip[1], (va - vb) * HZ)
    step = a.rot[-1] @ inv(a.rot[-2])
    offset = step @ a.rot[-1] @ inv(b.rot[1])
    incoming = b.rot[1] @ inv(b.rot[0])
    velocity = log(step) - apply(offset, log(incoming))
    rot = exp(damp(log(offset), velocity * HZ)) @ b.rot[1:]

    delta = np.diff(b.root, axis=0)
    delta[:, :3] = apply(yaw(a.root[-1, 3] - b.root[0, 3]), delta[:, :3])
    correction = (1 + omega * t) * decay
    delta += correction[:, None] * (a.root[-1] - a.root[-2] - delta[0])
    root = a.root[-1] + delta.cumsum(0)
    return Take(np.vstack((a.root, root)), np.vstack((a.hip, h)), np.vstack((a.rot, rot)))


def match_transition(a, b, cycle_a=None, cycle_b=None):
    """Choose cyclic cut phases by short-horizon pose and velocity mismatch."""
    # Non-looping step turns must play through their entire authored arc.
    ends = np.arange(max(1, len(a) - cycle_a), len(a)) if cycle_a else np.array([len(a) - 1])
    starts = np.arange(min(cycle_b, len(b) - 1)) if cycle_b else np.array([0])
    outgoing = a.rot[ends]
    incoming = b.rot[starts]
    va = log(outgoing @ inv(a.rot[ends - 1]))
    vb = log(b.rot[starts + 1] @ inv(incoming))

    def distance(x, y):
        x = x.reshape(len(x), -1)
        y = y.reshape(len(y), -1)
        return (x * x).sum(1)[:, None] + (y * y).sum(1) - 2 * x @ y.T

    cost = distance(outgoing, incoming) / 2 + 9 * distance(va, vb)
    i, j = np.unravel_index(cost.argmin(), cost.shape)
    end, start = ends[i] + 1, starts[j]
    return transition(a.slice(slice(max(0, end - 60), end)), b.slice(slice(start, start + 90)))
