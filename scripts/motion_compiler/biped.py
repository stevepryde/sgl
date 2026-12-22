"""Canonicalize a game-owned rig before retargeting and training."""

from copy import deepcopy
import json

CHAINS = {"spine": 6, "left_arm": 4, "right_arm": 4, "left_leg": 4, "right_leg": 4}


def canonical(config):
    cfg = deepcopy(config)
    biped = cfg["biped"]
    order = []
    for key, size in CHAINS.items():
        columns = biped.get(key, [])
        if len(columns) != size:
            raise ValueError(f"Expected {size} joint columns in biped.{key}")
        order.extend(columns)
        biped[key] = list(range(len(order) - size, len(order)))
    if (
        len(cfg["joint_names"]) != 22
        or sorted(order) != list(range(22))
        or len(set(cfg["joint_names"])) != 22
    ):
        raise ValueError("Expected 22 distinct biped joint roles and names")
    if cfg.get("ankles", [order[16], order[20]]) != [order[16], order[20]]:
        raise ValueError("Ankles disagree with biped leg chains")
    pairs = [[j, j + 4] for j in (6, 7, 8, 9, 14, 15, 16, 17)]
    cfg.update(ankles=[16, 20], mirror_pairs=pairs)

    def reorder(names):
        if len(names) != 22:
            raise ValueError("Incomplete biped mapping")
        return [names[i] for i in order]

    cfg["joint_names"] = reorder(cfg["joint_names"])
    for k, v in cfg.get("maps", {}).items():
        cfg["maps"][k] = reorder(v)
    for src in cfg.get("sources", []):
        if isinstance(src.get("map"), list):
            src["map"] = reorder(src["map"])
    return cfg


def compiled(directory):
    record = json.loads((directory / "provenance.json").read_text())
    recipe = record["recipe"]
    if "biped" not in recipe or canonical(recipe) != recipe:
        raise ValueError("Compile with a biped role mapping before training")
    return record


def prepare(cfg, target):
    """Measure weighted shoe vertices in the ankle frame before retargeting."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    spec = cfg["biped"]
    names = cfg["joint_names"]
    for name in names:
        if sum(node.get("name") == name for node in target.nodes) != 1:
            raise ValueError(f"Missing or ambiguous biped joint {name}")
    for i, parent in enumerate(
        [0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20], 1
    ):
        if target.parent.get(target.index[names[i]]) != target.index[names[parent]]:
            raise ValueError(f"Expected {names[i]} directly under {names[parent]}")
    if "sole" in cfg and "half_width" in spec:
        return
    _, bind, scales = target.sample(names, include_scale=True)
    shoes = Rotation.from_matrix(bind[0, cfg["ankles"]]).inv()
    if "ankle_from_shoe" in spec:
        shoes = Rotation.from_quat(spec["ankle_from_shoe"])
    widths, soles = [], []
    for side, column in enumerate(cfg["ankles"]):
        ankle, toe = [target.index[names[j]] for j in (column, column + 1)]
        points = []
        for node in target.nodes:
            if "skin" not in node or "mesh" not in node:
                continue
            skin = target.doc["skins"][node["skin"]]
            if ankle not in skin["joints"] or "inverseBindMatrices" not in skin:
                continue
            slot = skin["joints"].index(ankle)
            inv = target.read(skin["inverseBindMatrices"])[slot].reshape(4, 4).T
            for primitive in target.doc["meshes"][node["mesh"]]["primitives"]:
                attrs = primitive["attributes"]
                if "JOINTS_0" not in attrs:
                    continue
                joints = np.asarray(skin["joints"])[
                    target.read(attrs["JOINTS_0"], joints=True)
                ]
                weights = target.read(attrs["WEIGHTS_0"])
                selected = (weights * np.isin(joints, [ankle, toe])).sum(1) > 0.5
                vertices = target.read(attrs["POSITION"])[selected]
                points.append(vertices @ inv[:3, :3].T + inv[:3, 3])
        if not points or sum(map(len, points)) < 12:
            raise ValueError(f"Supply sole and biped.half_width for {names[column]}")
        # Inverse binds produce ankle-local coordinates in rig units.
        shoe = shoes[side].inv().apply(np.concatenate(points) * scales[0, column])
        # Sample the lower hull near heel, forefoot and toe. Reject accessories
        # or sparse shoes whose lower hull cannot locate these stations.
        low = shoe[shoe[:, 1] < shoe[:, 1].min() + 0.04]
        length = np.ptp(low[:, 2])
        if length < 0.05:
            raise ValueError(
                f"Ambiguous sole on {names[column]}, supply explicit probes"
            )
        along = (low[:, 2] - low[:, 2].min()) / length
        probes = []
        for a, b in [(0, 0.3), (0.55, 0.86), (0.86, 1.01)]:
            region = low[(along >= a) & (along < b)]
            if len(region) == 0:
                raise ValueError(
                    f"Sparse shoe on {names[column]}, supply explicit probes"
                )
            probes.append(
                [np.median(region[:, 0]), region[:, 1].min(), np.median(region[:, 2])]
            )
        widths.append(float(np.abs(low[:, 0]).max()))
        soles.append(shoes[side].apply(probes).tolist())
    spec.setdefault("half_width", widths)
    cfg.setdefault("sole", soles)
