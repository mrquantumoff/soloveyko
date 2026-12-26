"""Builds the updater's `latest.json` for a release from its signed installer assets.

Each build flavor gets its own variant key, `{os}-{arch}-{flavor}{bundle}` (for example
`linux-x86_64-cudadeb`), matching the `?variant=` the app sends to the Quadrant updates API.
The API keeps only the first `-` segment after the arch, so variants contain no dashes.

    python3 updater_manifest.py <version> <download-base-url> <dir with assets and .sig files>
"""

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

BUNDLES = [
    (".AppImage", "linux", "appimage"),
    (".deb", "linux", "deb"),
    (".rpm", "linux", "rpm"),
    (".exe", "windows", "nsis"),
    (".msi", "windows", "msi"),
    (".app.tar.gz", "darwin", "app"),
]
ARCHES = {"x86_64": "x86_64", "amd64": "x86_64", "x64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}


def platform_key(asset: str) -> str | None:
    """The manifest key for an installer, or None for files the updater doesn't install."""
    for ext, os_name, bundle in BUNDLES:
        if asset.endswith(ext):
            arch = next((a for token, a in ARCHES.items() if re.search(rf"(?<![A-Za-z0-9]){token}(?![A-Za-z0-9])", asset)), None)
            if arch is None:
                return None
            flavor = "cuda" if "-cuda" in asset else ""
            return f"{os_name}-{arch}-{flavor}{bundle}"
    return None


def manifest(version: str, base_url: str, assets: dict[str, str]) -> dict:
    """`assets` maps each installer's file name to its signature."""
    platforms = {}
    for name, signature in sorted(assets.items()):
        key = platform_key(name)
        if key is None:
            continue
        if key in platforms:
            raise SystemExit(f"Two installers map to {key}: {platforms[key]['url']} and {name}")
        platforms[key] = {"signature": signature.strip(), "url": f"{base_url.rstrip('/')}/{name}"}
    if not platforms:
        raise SystemExit("No signed installers found")
    return {
        "version": version.removeprefix("v"),
        "pub_date": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "platforms": platforms,
    }


def main() -> None:
    version, base_url, folder = sys.argv[1:4]
    sigs = {p.name.removesuffix(".sig"): p.read_text() for p in Path(folder).glob("*.sig")}
    print(json.dumps(manifest(version, base_url, sigs), indent=2))


if __name__ == "__main__":
    main()
