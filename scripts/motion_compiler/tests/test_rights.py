import hashlib
import json

import pytest

from compile import compile_manifest
from fetch_100style import verify
from provenance import LicenseError, audit, emit


def source(name="Studio"):
    return {
        "name": name,
        "creator": "Artist",
        "source_url": "https://example.org/project",
        "version": "2026.1",
        "license": "CC0-1.0",
        "modifications": "Trimmed",
    }


@pytest.mark.parametrize(
    "key,value",
    [
        ("name", "AMASS"),
        ("name", "LaFAN1"),
        ("path", "MotionMillion/motion.bvh"),
        ("source_url", "https://example.org/MotionVerse"),
        ("name", "Unreal Engine"),
        ("creator", "Unity-Companion"),
        ("license", "CC-BY-NC-SA"),
        ("license", "CC-BY-ND-4.0"),
        ("license", "GPL-3.0"),
        ("license", "LGPL-2.1"),
        ("license", "AGPL"),
        ("license", "Custom"),
        ("license", ""),
        ("creator", " "),
        ("source_url", ""),
        ("modifications", ""),
        ("name", ""),
        ("license", "MIT"),
        ("license", "CMU-Mocap-Commercial"),
        ("license", "CC-BY-4.0"),
        # Spoofed permissive declarations hiding restricted terms or Unicode/URL variants.
        ("path", "foo_LGPL-2.1.bvh"),
        ("path", "https://example.org/La%25EF%25BC%25A6AN%25E2%2580%25911.bvh"),
        ("name", "ＡＭＡＳＳ"),
        ("path", "％41MASS/take.bvh"),
        ("path", "%2525252541MASS/take.bvh"),
        ("modifications", "Converted from CC%20BY%20NC%204.0"),
        ("modifications", "Ported from GNU Affero General Public License"),
        ("name", "LaFAN\u20111"),
        ("creator", "Motion\u00a0Million"),
        ("modifications", "Adapted from GPLv3 code"),
        ("modifications", "Linked under LGPLv2.1 terms"),
        ("modifications", "Converted from AGPLv3 release"),
        ("modifications", "Derived from G\u2011P\u2011L 3.0 source"),
    ],
)
def test_reject_before_clip_read(tmp_path, key, value):
    notice = tmp_path / "mit.txt"
    notice.write_text("MIT License\nCopyright 2026 Studio\n")
    valid = {**source("Base"), "path": "missing.glb", "notice_file": str(notice)}
    bad = {**source("Candidate"), key: value}
    with pytest.raises(LicenseError):
        audit([valid, bad])
    # Also verify compile_manifest fails before attempting to open missing.glb.
    manifest = {"target": "Base", "sources": [valid, bad], "postures": {}}
    with pytest.raises(LicenseError):
        compile_manifest(manifest, tmp_path / "out")


def test_notices(tmp_path):
    notice = tmp_path / "notice.txt"
    notice.write_text("Copyright 2026 Artist\nPermission granted\n")
    sources = list(
        audit(
            [
                source(),
                dict(source("Toolkit"), license="MIT", notice_file=str(notice)),
                dict(source("Style"), license="CC-BY-4.0", attribution="Credit the dancer"),
                dict(source("Capture"), license="CMU-Mocap-Commercial", attribution="Carnegie Mellon"),
            ]
        ).values()
    )
    emit(tmp_path, sources, {}, {})
    text = (tmp_path / "ATTRIBUTION.txt").read_text()
    assert "Copyright 2026 Artist\nPermission granted" in text
    assert "https://creativecommons.org/licenses/by/4.0/" in text
    assert "Credit the dancer" in text and "Carnegie Mellon" in text
    records = json.loads((tmp_path / "provenance.json").read_text())["sources"]
    assert records[1]["notice"].startswith("Copyright")
    assert records[2]["license_url"] in text
    assert all(
        r["modifications"] in text
        and r["version"] in text
        and r["creator"] in text
        and r["source_url"] in text
        for r in records
    )


def test_reject_swapped_and_corrupt_bvh(tmp_path, monkeypatch):
    import fetch_100style

    forward = b"HIERARCHY\nROOT Hips\nMOTION\n0 0 1 0 0 0\n"
    backward = b"HIERARCHY\nROOT Hips\nMOTION\n0 0 -1 0 0 0\n"
    digest = hashlib.sha256(forward).hexdigest()
    verify("Neutral_FW.bvh", forward, digest)
    for replacement in (backward, forward[:-1]):
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            verify("Neutral_FW.bvh", replacement, digest)

    # Exercise both download and cache-hit paths of fetch_100style.main().
    monkeypatch.setattr(fetch_100style, "FILES", {"Neutral_FW.bvh": ("fake-key", digest)})
    monkeypatch.setattr(fetch_100style.subprocess, "check_output", lambda *a, **kw: backward)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch_100style.main(tmp_path)
    assert not (tmp_path / "Neutral_FW.bvh").exists()

    (tmp_path / "Neutral_FW.bvh").write_bytes(backward)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch_100style.main(tmp_path)


def test_target_cannot_be_omitted_from_credits(tmp_path):
    target = {
        **source("TargetRig"),
        "path": str(tmp_path / "rig.glb"),
        "motion": str(tmp_path / "missing_motion.glb"),
        "optional_cached": True,
    }
    (tmp_path / "rig.glb").write_bytes(b"placeholder")
    manifest = {"target": "TargetRig", "sources": [target], "postures": {}}
    with pytest.raises(LicenseError, match="Target source"):
        compile_manifest(manifest, tmp_path / "out")
