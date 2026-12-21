import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

TOOL = Path(__file__).resolve().parents[1]
ROOT = TOOL.parents[1]


def test_kaze_with_rust_loader(config, fixture):
    # Use only the animations shipped in the fixture. Give Cast a synthetic
    # flight interval and destination to exercise both optional SGMT fields.
    config["sources"] = [s for s in config["sources"] if s["name"] != "100STYLE"]
    target = next(s for s in config["sources"] if s["name"] == config["target"])
    target["clips"].update(idle="Idle", walk="Walk")
    target["align_floor"] = True
    config["actions"]["cast"] = {"warp": [2, 20], "airborne": [[5, 15]], "ballistic": True}
    build = ROOT / "target"
    build.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=build) as scratch:
        root = Path(scratch)
        (root / "recipe.json").write_text(json.dumps(config))
        subprocess.run(
            [
                sys.executable, TOOL / "compile.py", "recipe.json",
                "--base-dir", ROOT, "--out", "motion",
            ],
            cwd=root,
            check=True,
        )
        output = root / "motion"
        report = json.loads((output / "qa_report.json").read_text())
        assert report["max_penetration_mm"] < 1
        assert report["stance_intervals"] > 0

        # Reuse SGL's locked sources and build cache without editing the workspace.
        shutil.copy(ROOT / "Cargo.lock", root)
        (root / "Cargo.toml").write_text("""
[package]
name = "motion-compiler-test"
version = "0.1.0"
edition = "2024"
publish = false

[[bin]]
name = "motion-probe"
path = "../../scripts/motion_compiler/tests/probe.rs"

[dependencies]
sgl-3d = { path = "../../crates/sgl-3d" }

[workspace]
""")
        subprocess.run(
            [
                "cargo", "run", "--quiet", "--offline", "--target-dir", build,
                "--", output, fixture / "kaze.glb",
            ],
            cwd=root,
            check=True,
        )
