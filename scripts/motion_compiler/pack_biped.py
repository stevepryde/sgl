"""Pack audited biped trainers' outputs into one CPU runtime asset."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import provenance
from biped import compiled
from train_transitions import Rig, verified


def profile(cfg, target):
    from biped import prepare

    prepare(cfg, target)
    rig = Rig(target, cfg)
    spec = cfg["biped"]
    shoes = Rotation.from_matrix(rig.bind[rig.feet]).inv()
    if "ankle_from_shoe" in spec:
        shoes = Rotation.from_quat(spec["ankle_from_shoe"])
    probes = np.broadcast_to(rig.sole, (2, 3, 3))
    sole = probes @ shoes.as_matrix()
    home = rig.rest[rig.feet] + sole[:, 1]
    home[:, 1] = 0
    return dict(
        names=rig.names,
        positions=rig.rest.tolist(),
        rotations=Rotation.from_matrix(rig.bind).as_quat().tolist(),
        axes=cfg["knee_axes"],
        shoes=shoes.as_quat().tolist(),
        sole=sole.tolist(),
        width=spec["half_width"],
        home=spec.get("stance", home.tolist()),
    )


def pack(directory, optional):
    record = compiled(directory)
    sources = provenance.audit(record["sources"], compiled=True)
    cfg = record["recipe"]
    target = sources[cfg["target"]]
    info = profile(cfg, verified(target, "path"))
    info.update(slots=[])
    sections = []
    reports = []
    for name, report_name, key in (
        ("generate", "controllers", "generate_sha256"),
        ("transition", "transition", "weights_sha256"),
        ("refine", "controllers", "refine_sha256"),
        ("gestures", "gestures", "sha256"),
        ("footwork", "footwork", "sha256"),
        ("actions", "actions", "sha256"),
    ):
        if name not in ("generate", "transition") and name not in optional:
            sections.append(b"")
            continue
        report = json.loads((directory / (report_name + ".json")).read_text())
        inputs = provenance.audit(report["sources"], compiled=True)
        path = directory / (name + (".sgtn" if name == "transition" else ".bin"))
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != report[key]:
            raise ValueError(f"{name} differs from its training report")
        if (
            inputs[cfg["target"]]["sha256"] != target["sha256"]
            or report["columns"] != info["names"]
        ):
            raise ValueError(f"{name} trained for another skeleton")
        for field in ("source", "database"):
            if (
                field in report
                and report[field] != record["outputs"]["locomotion.sgmm"]
            ):
                raise ValueError(f"{name} trained from another database")
        if name == "actions":
            if any(v != record["outputs"][k] for k, v in report["inputs"].items()):
                raise ValueError("Action training inputs differ from credited takes")
            if "banks" not in report:
                raise ValueError("Retrain actions for the named SGBP v2 library")
            info["slots"] = report["slots"]
        sections.append(data)
        reports.append(report_name + ".json")
    header = json.dumps(info, separators=(",", ":"), allow_nan=False).encode()
    blob = b"SGBP\x02" + b"".join(
        struct.pack("<I", len(x)) + x for x in [header, *sections]
    )
    (directory / "biped.sgbp").write_bytes(blob)
    print(
        f"{len(blob)} bytes. Retain ATTRIBUTION.txt, provenance.json and {', '.join(sorted(set(reports)))}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--include",
        nargs="+",
        choices=["refine", "gestures", "footwork", "actions"],
        default=[],
    )
    args = parser.parse_args()
    pack(args.directory, args.include)
