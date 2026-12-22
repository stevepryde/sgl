"""Offline motion compiler. Recipe paths use the working directory by default."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import physics
import provenance
import sgmm
from sources import GLB, Rig, load_clips
from synthesis import OfflineAugmenter, Posture, cadence, curve, match_transition


def inputs(source):
    paths = []
    for k in ("motion", "cuts"):
        if k in source:
            paths.append(Path(source[k]).expanduser())
    if "path" in source:
        path = source["path"]
        if path.endswith(".bvh"):
            paths.extend(
                Path(path.format(c, style=source.get("style"))).expanduser()
                for c in source["clips"].values()
            )
        else:
            paths.append(Path(path).expanduser())
    return paths


def compile_manifest(
    config, output=None, augmenters: dict[str, tuple[str, OfflineAugmenter]] | None = None
):
    if "biped" in config:
        from biped import canonical
        config = canonical(config)
    plugins = dict(augmenters or {})
    for name, params in config["postures"].items():
        plugins[name] = params["clip"], Posture(params["offsets"])
    declared = list(config["sources"])
    for _, plugin in plugins.values():
        # A generator cannot drop credits just because a cache is absent.
        declared.extend(dict(s, optional_cached=False) for s in plugin.sources)
    records = provenance.audit(declared)
    target_name = config["target"]
    if target_name not in records:
        raise provenance.LicenseError(f"Unknown target source: {target_name}")
    active = []
    active_by_name = {}
    for source in records.values():
        paths = inputs(source)
        if source.get("optional_cached") and not all(p.is_file() for p in paths):
            if source["name"] == target_name:
                raise provenance.LicenseError(
                    f"Target source {target_name} cannot be omitted when inputs are missing"
                )
            continue
        unique_names = len({p.name for p in paths}) == len(paths)
        source["sha256"] = {
            (p.name if unique_names else p.as_posix()): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        }
        if "version" not in source:
            source["version"] = next(iter(source["sha256"].values()))
        active.append(source)
        active_by_name[source["name"]] = source
    target = GLB(active_by_name[target_name]["path"])
    if "biped" in config:
        from biped import prepare
        prepare(config, target)
    rig = Rig(target, config)
    clips = {}
    for source in active:
        if "clips" not in source:
            continue
        src = source.copy()
        if isinstance(src.get("map"), str):
            src["map"] = config["maps"][src["map"]]
        for name, take in load_clips(rig, src):
            if name in clips:
                raise ValueError(f"Duplicate clip {name}")
            clips[name] = take

    binaries, outputs = {}, {}
    for name, params in config["actions"].items():
        if not name or Path(name).name != name:
            raise ValueError(f"Expected a single action filename stem: {name!r}")
        filename = name + ".sgmt"
        take = physics.clean(
            rig,
            clips.pop(name),
            airborne=params.get("airborne"),
            preserve_flight=bool(params.get("airborne")),
            ballistic=bool(params.get("ballistic")),
        )
        binaries[filename] = sgmm.action(take, params.get("warp"))
        outputs[filename] = dict(clip=name, frames=len(take), **params)

    for name, stride in config["stride"].items():
        clips[name].root[:, 2] *= stride
    variants = {
        name: cadence(t, cycles=config["cycles"][name]) if name in config["cycles"] else t
        for name, t in clips.items()
    }
    for name, rates in config["cadences"].items():
        for speed in rates:
            variants[f"{name}@{speed}"] = cadence(clips[name], speed, config["cycles"][name])
    for name, rates in config["curves"].items():
        for rate in rates:
            variants[f"{name}/{rate}deg_s"] = curve(variants[name], rate)
    periods = {name: len(clips[name]) - 1 for name in config["cycles"]}
    for a, b in config["transitions"]:
        # Retain approach and follow-through, including a full search horizon.
        variants[f"{a}->{b}"] = match_transition(
            variants[a], variants[b], periods.get(a), periods.get(b)
        )
    generators = {}
    for name, (base, plugin) in plugins.items():
        description = plugin.description()
        if not description or name in variants:
            raise provenance.LicenseError(f"Missing transformation or duplicate variant: {name}")
        generators[name] = {
            "clip": base,
            "transformation": description,
            "sources": [s["name"] for s in plugin.sources],
        }
        variants[name] = plugin.augment(rig, variants[base])
    takes, order = [], []
    for name in sorted(variants, key=lambda name: name != "idle"):
        take = variants[name]
        for label, pose in [(name, take), (name + "/mirror", rig.mirror(take))]:
            takes.append(physics.clean(rig, pose, locomotion=True))
            order.append(label)

    database = sgmm.encode(rig, takes)
    _, _, decoded = sgmm.decode(database, len(rig.names))
    binaries["locomotion.sgmm"] = database
    outputs["locomotion.sgmm"] = {"takes": order, "generators": generators}
    report = physics.report(rig, decoded, len(database), active)
    directory = Path(output or config["output"])
    directory.mkdir(parents=True, exist_ok=True)
    for filename, data in binaries.items():
        (directory / filename).write_bytes(data)
        outputs[filename]["sha256"] = hashlib.sha256(data).hexdigest()
    recipe = {k: v for k, v in config.items() if k not in ("sources", "output")}
    recipe["compiler_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(__file__).parent.glob("*.py"))
    }
    recipe["processing"] = [
        "60 Hz aligned FK",
        *(["SO(3) inertialization"] if config["transitions"] else []),
        "reflection",
        "angular spike repair",
        "rolling sole lock and leg IK",
        "SGMM v1 / SGMT v1",
    ]
    provenance.emit(directory, active, outputs, recipe)
    (directory / "qa_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--base-dir", type=Path, help="Resolve recipe paths under this directory")
    parser.add_argument("--out", type=Path, help="Override output relative to the working directory")
    args = parser.parse_args()
    config = json.loads(args.manifest.read_text())
    output = args.out.expanduser().absolute() if args.out else None
    if args.base_dir:
        os.chdir(args.base_dir.expanduser())
    print(json.dumps(compile_manifest(config, output), indent=2))
