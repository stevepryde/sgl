"""Fail closed on declared inputs, including inactive and generator inputs."""

import json
import re
import unicodedata
from pathlib import Path
from urllib.parse import unquote, urlsplit

ALLOWED = {
    "CC0-1.0",
    "Public-Domain",
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Zlib",
    "CC-BY-4.0",
    "CMU-Mocap-Commercial",
}
LINKS = {
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CMU-Mocap-Commercial": "https://mocap.cs.cmu.edu/",
}


class LicenseError(ValueError):
    pass


def _decode_text(text):
    # Normalizing can reveal another escape, including a full-width percent.
    # Bound the work and reject inputs still encoded after four passes.
    value = unicodedata.normalize("NFKC", text)
    for _ in range(4):
        decoded = unicodedata.normalize("NFKC", unquote(value))
        if decoded == value:
            return value.casefold()
        value = decoded
    if unquote(value) != value:
        raise LicenseError("Excessive URL encoding in source declaration")
    return value.casefold()


def reject_restricted(name, text):
    normalized = _decode_text(text)
    spaced = re.sub(r"[^a-z0-9]+", " ", normalized).strip()
    compact = spaced.replace(" ", "")
    if re.search(
        r"amass|lafan1|motionmillion|motionverse|unreal|unitycompanion"
        r"|noncommercial|noderivatives|generalpubliclicense|affero|ccbync|ccbynd",
        compact,
    ) or re.search(
        r"\b(?:(?:a|l)\s*)?g\s*p\s*l(?:\s*v?\d|\b)"
        r"|\bcc by nc\b|\bcc by nd\b|\bnon commercial\b|\bno derivatives\b"
        r"|\b(?:cc|by|sa)\s+(?:nc|nd)\b|\b(?:nc|nd)\s+(?:sa|nd|nc|\d)",
        spaced,
    ):
        raise LicenseError(f"{name}: prohibited source or terms")


def _walk_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                yield k
            yield from _walk_strings(v)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _walk_strings(item)


def audit(entries, *, compiled=False):
    records = {}
    for entry in entries:
        for field in ("name", "license", "creator", "source_url", "modifications"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                raise LicenseError(f"{entry.get('name')}: missing {field}")
        name, license_id = entry["name"], entry["license"]
        if name in records or license_id not in ALLOWED:
            raise LicenseError(f"Duplicate source or unsupported license: {name} ({license_id})")
        url = urlsplit(entry["source_url"])
        if url.scheme not in ("http", "https") or not url.hostname:
            raise LicenseError(f"{name}: invalid source_url")
        identity = entry.copy()
        # Quaternius names its CC0 glTF export folder Unreal-Godot.
        if license_id == "CC0-1.0" and entry["creator"] == "Quaternius":
            for field in ("path", "motion"):
                if field in identity:
                    identity[field] = identity[field].replace("/Unreal-Godot/", "/")
        for value in _walk_strings(identity):
            reject_restricted(name, value)
        record = entry.copy()
        version = entry.get("version") or entry.get("commit")
        if version:
            record["version"] = version
        elif not entry.get("path"):
            raise LicenseError(f"{name}: supply version or commit for non-file input")
        if license_id in LINKS:
            record["license_url"] = LINKS[license_id]
        if license_id == "CC-BY-4.0":
            record["terms"] = (
                "No additional legal or technological restrictions apply to the CC BY 4.0 material."
            )
        if license_id in ("CC-BY-4.0", "CMU-Mocap-Commercial") and (
            not isinstance(entry.get("attribution"), str) or not entry["attribution"].strip()
        ):
            raise LicenseError(f"{name}: missing attribution")
        if "notice_file" in entry or license_id not in LINKS.keys() | {"Public-Domain"}:
            try:
                # A compiled record travels with its original notices. Resolving
                # source paths again can silently pick up an unrelated licence.
                if compiled:
                    notice = entry["notice"]
                else:
                    notice = Path(entry["notice_file"]).expanduser().read_text()
            except (KeyError, TypeError, OSError, UnicodeError) as e:
                raise LicenseError(f"{name}: missing or unreadable notice_file or embedded notice") from e
            if not isinstance(notice, str) or not notice.strip():
                raise LicenseError(f"{name}: empty notice")
            reject_restricted(name, notice)
            record["notice"] = "\n".join(line.rstrip() for line in notice.strip().splitlines())
        records[name] = record
    if not records:
        raise LicenseError("No sources")
    return records


def emit(directory, sources, outputs, recipe):
    lines = ["Motion credits", ""]
    for record in sources:
        lines += [
            f"{record['name']} — {record['creator']} ({record['version']})",
            record["source_url"],
            record["license"],
        ]
        lines.extend(
            record[k]
            for k in ("license_url", "attribution", "modifications", "terms", "notice")
            if k in record
        )
        lines.append("")
    lines += [
        "Adapted at 60 Hz with retargeting, augmentation, contact correction and compression.",
        "See provenance.json for inputs, transformations and output bindings.",
    ]
    (directory / "ATTRIBUTION.txt").write_text("\n".join(lines) + "\n")
    (directory / "provenance.json").write_text(
        json.dumps(
            {"sources": sources, "outputs": outputs, "recipe": recipe}, indent=2, ensure_ascii=False
        )
        + "\n"
    )
