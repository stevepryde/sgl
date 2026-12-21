"""Cache only the Neutral BVHs and cuts from The 100STYLE Dataset - Ian Mason.

Source: https://zenodo.org/records/8127870
Author's BVH links: https://www.ianxmason.com/100style/
CC BY 4.0: https://creativecommons.org/licenses/by/4.0/
"""

import argparse
import hashlib
import subprocess
from pathlib import Path

DEFAULT_CACHE = Path("target/mocap")
FILES = {
    "Neutral_ID.bvh": (
        "1Vnz5wnFmOztNzaSBHjSt9v6y0pl0FK8X",
        "71aead2e3246bdb47a5b839cb3e60e0574e9a1a046c071cc147e2922a35f259f",
    ),
    "Neutral_FW.bvh": (
        "1-TqZdIJvpr-QVvAmYJREUZkuAgpAQSfd",
        "2f28800baa299547c42c257d1c926172542a1e69b46a3d3e6aa0aded0e9b40f6",
    ),
    "Neutral_FR.bvh": (
        "1vkA3jzorKZ-8UsLGFxKur8imqhyFfnXR",
        "f46ca526027a3654c8939a0123413f6008906fb32125d5e885eafcaa830831cb",
    ),
    "Neutral_BW.bvh": (
        "1pmJ3GAceoi04kCmXsHvC56TJzKDEHh02",
        "cfa225ff3a29a38d11ecd1b72fa0d917ca6c3dc3b24b3d09a4cb5c28ee9dc5b9",
    ),
    "Neutral_BR.bvh": (
        "1eCSLTiE0jAjVxM2A8Ln15iM3rieSkp1v",
        "5661951058a5ec50e02a6708a5f9d3ccd09ff768051584cac9611aee8402ea13",
    ),
    "Neutral_SW.bvh": (
        "1HzUccloKCjQgpObQ0ZXTEDW7-RllNwHX",
        "07225ded6df11c4eb97a7b42e6121a9e985ae7e8d0f56f9ca971429f9c507ad9",
    ),
    "Neutral_SR.bvh": (
        "1emz3b6EVwKskWyG4Fv8eDHPWRGv3Trbn",
        "804046d4d29109515fa3f6268f85873bab1dc3d08b87dabbe644eddbf00aec71",
    ),
    "Neutral_TR1.bvh": (
        "1AnK7HGtuQR4aSVkyWKnZObgapd41KE1N",
        "11e5f654daae97e3cc80432a7a89965749337b32571cad6ad71a1d1e6e8ff746",
    ),
    "Frame_Cuts.csv": (
        "1d0VM8k4UjA4dDmaviuZMjAf-WQNLUwnZ",
        "e3c1d2beab6486e083622cef6a5402fe9b20edc75a9963ea30675c67ec29ee82",
    ),
}


def verify(name: str, data: bytes, expected_sha256: str) -> None:
    if name.endswith(".csv"):
        valid = data.startswith(b"STYLE_NAME,") and b"\nNeutral," in data
    else:
        valid = data.startswith(b"HIERARCHY")
    if not valid:
        raise ValueError(f"Unexpected content for {name}")
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {name}: expected {expected_sha256}, got {digest}")


def main(cache: Path = DEFAULT_CACHE):
    cache.mkdir(parents=True, exist_ok=True)
    for name, (key, expected_sha256) in FILES.items():
        path = cache / name
        cached = path.is_file()
        data = (
            path.read_bytes()
            if cached
            else subprocess.check_output(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    f"https://drive.usercontent.google.com/download?id={key}&export=download",
                ]
            )
        )
        verify(name, data, expected_sha256)
        if not cached:
            path.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, default=DEFAULT_CACHE, help="Cache directory (default: %(default)s)"
    )
    main(parser.parse_args().cache.expanduser())
