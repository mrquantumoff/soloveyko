"""Builds the installers for the system this runs on into dist/ and signs them for the updater.

    python3 tools/release/package.py <webgpu|cuda|directml|coreml>

    Linux    Soloveyko_<version>_linux_<arch>-<flavor>.deb, .rpm and .AppImage
    Windows  Soloveyko_<version>_windows_<arch>-<flavor>.exe
    macOS    Soloveyko_<version>_macos_<arch>-<flavor>.dmg, and .app.tar.gz, which the updater installs

`cuda` on Windows also has DirectML. cargo-packager and cargo-generate-rpm are installed when missing.
Installers are signed when TAURI_SIGNING_PRIVATE_KEY is set: the key was made with Tauri's signer, whose
format cargo-packager shares. Linux packages need at least the glibc they were built with.
"""

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "target/release"
STAGE = ROOT / "target/package"
DIST = ROOT / "dist"
# cargo-packager keeps the tools it downloads here, apart from those of other projects.
TOOLS = ROOT / "target/packager-tools"
APP = ROOT / "crates/app"
ICONS = [APP / "icons" / name for name in ("32x32.png", "128x128.png", "128x128@2x.png", "icon.icns", "icon.ico")]

FLAVORS = {
    "Linux": {"webgpu": "webgpu", "cuda": "cuda"},
    "Windows": {"directml": "directml", "cuda": "cuda,directml"},
    "Darwin": {"coreml": "coreml"},
}
PACKAGER, GENERATE_RPM = "0.11.8", "0.21.1"

# ONNX Runtime looks for its CUDA provider beside the executable; the executable's rpath covers the rest
# (see .cargo/config.toml).
BESIDE_THE_APP = {
    "Linux": ["libonnxruntime_providers_shared.so", "libonnxruntime_providers_cuda.so"],
    "Windows": ["DirectML.dll", "onnxruntime_providers_shared.dll", "onnxruntime_providers_cuda.dll"],
    "Darwin": [],
}
# Releases up to 0.5 needed only WebKitGTK and GTK, and their updater installs no new dependencies. So the
# library those may not bring, libxkbcommon-x11, comes along with the two it shares private structures with.
XKB = ["libxkbcommon.so.0", "libxkbcommon-x11.so.0", "libxcb-xkb.so.1"]
DEB_DEPENDS = [
    "libasound2t64 | libasound2",
    "libxcb1",
    "libwayland-client0",
    "libwayland-egl1",
    "libvulkan1 | libegl1",
    "xdg-desktop-portal | libgtk-3-0t64 | libgtk-3-0",
]
# The CUDA runtime comes from the user's system, like the deb's and rpm's.
CUDA_RUNTIME = ["libcuda.so*", "libcudart.so*", "libcublas.so*", "libcublasLt.so*", "libcurand.so*", "libcudnn*", "libcufft*", "libnvrtc*"]


def run(*command, tries=1, **options):
    """Runs a command. The ones that download tools get a few tries, because GitHub answers 504 now and then."""
    print("+", *command, flush=True)
    for left in reversed(range(tries)):
        try:
            return subprocess.run([str(c) for c in command], check=True, cwd=ROOT, **options)
        except subprocess.CalledProcessError:
            if not left:
                raise
            time.sleep(20)


def cargo_tool(name: str, version: str) -> None:
    run("cargo", "install", "--locked", f"{name}@{version}", tries=3)


def stage(system: str, flavor: str) -> None:
    """Collects the native libraries the packages carry."""
    shutil.rmtree(STAGE, ignore_errors=True)
    (STAGE / "bin").mkdir(parents=True)
    (STAGE / "lib").mkdir()
    for name in BESIDE_THE_APP[system]:
        if (flavor == "cuda" or name == "DirectML.dll") and system != "Darwin":
            shutil.copy(RELEASE / name, STAGE / "bin" / name)
    if system != "Linux":
        return
    linked = subprocess.run(["ldd", RELEASE / "soloveyko"], check=True, capture_output=True, text=True).stdout
    paths = dict(re.findall(r"^\s*(\S+) => (/\S+)", linked, re.M))
    for name in XKB + (["libwebgpu_dawn.so"] if flavor == "webgpu" else []):
        shutil.copy(paths[name], STAGE / "lib" / name)
        (STAGE / "lib" / name).chmod(0o644)


def config(version: str, system: str) -> dict:
    """cargo-packager's configuration."""
    files = {str(STAGE / "bin"): "/usr/bin", str(STAGE / "lib"): "/usr/lib/soloveyko"}
    return {
        "productName": "Soloveyko",
        "version": version,
        "identifier": "dev.soloveyko.app",
        # The Windows setup looks for the previous install under this name.
        "publisher": "soloveyko",
        "description": "Word-synced Apple Music lyrics with local AI",
        "longDescription": "Turns plain lyrics into word-synced Apple Music TTML with alignment models that run on this computer.",
        "category": "Music",
        "licenseFile": str(ROOT / "LICENSE"),
        "icons": [str(i) for i in ICONS],
        "binaries": [{"path": "soloveyko", "main": True}],
        "binariesDir": str(RELEASE),
        "outDir": str(STAGE / "out"),
        "resources": [{"src": str(f), "target": f.name} for f in (STAGE / "bin").iterdir()] if system == "Windows" else [],
        "deb": {
            "section": "sound",
            "depends": DEB_DEPENDS,
            "desktopTemplate": str(ROOT / "packaging/linux/soloveyko.desktop"),
            "files": files,
        },
        "appimage": {"files": files, "excludedLibs": CUDA_RUNTIME},
        "windows": {"allowDowngrades": True},
        "nsis": {
            "installMode": "currentUser",
            "installerIcon": str(APP / "icons/icon.ico"),
            "template": str(ROOT / "packaging/windows/installer.nsi"),
        },
        "macos": {"minimumSystemVersion": "11.0"},
    }


def cuda_stand_ins() -> Path:
    """Empty libraries for the parts of the CUDA runtime this system lacks: linuxdeploy fails on a library it
    can't find, even one it is told to leave out."""
    folder = STAGE / "stand-ins"
    folder.mkdir(exist_ok=True)
    for provider in (STAGE / "bin").glob("*.so"):
        for name in re.findall(r"^\s*(\S+) => not found", run("ldd", provider, capture_output=True, text=True).stdout, re.M):
            run("cc", "-shared", "-nostdlib", f"-Wl,-soname,{name}", "-o", folder / name, "-x", "c", "/dev/null")
    return folder


def packager(settings: dict, *formats: str) -> list[Path]:
    # linuxdeploy and its plugins are AppImages, and CI runners have no FUSE. Its strip can't read the
    # libraries of newer distributions, which come stripped. VERSION goes into the AppImage's desktop file.
    env = {**os.environ, "APPIMAGE_EXTRACT_AND_RUN": "1", "NO_STRIP": "1", "VERSION": settings["version"], "XDG_CACHE_HOME": str(TOOLS)}
    env.pop("NSISDIR", None)
    if "appimage" in formats:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(cuda_stand_ins()), env.get("LD_LIBRARY_PATH")]))
    # Given as text, because cargo-packager 0.11 can't find a configuration file's folder.
    run("cargo", "packager", "-c", json.dumps(settings), "-f", ",".join(formats), tries=3, env=env)
    return [p for p in (STAGE / "out").iterdir() if p.is_file() or p.suffix == ".app"]


def appimage_launcher(arch: str) -> None:
    """Puts our launcher where cargo-packager looks for one before downloading its own."""
    path = TOOLS / f".cargo-packager/AppImage/AppRun-{arch}"
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "packaging/linux/AppRun", path)
    path.chmod(0o755)


def rpm(version: str) -> Path:
    """Packs what crates/app/Cargo.toml describes with this build's files."""
    icons = {"32x32": "32x32.png", "128x128": "128x128.png", "256x256": "128x128@2x.png"}
    files = [
        (RELEASE / "soloveyko", "/usr/bin/soloveyko", "755"),
        (ROOT / "packaging/linux/soloveyko.desktop", "/usr/share/applications/soloveyko.desktop", "644"),
        *((APP / "icons" / name, f"/usr/share/icons/hicolor/{size}/apps/soloveyko.png", "644") for size, name in icons.items()),
        *((f, f"/usr/bin/{f.name}", "755") for f in (STAGE / "bin").iterdir()),
        *((f, f"/usr/lib/soloveyko/{f.name}", "644") for f in (STAGE / "lib").iterdir()),
    ]
    # Strings are written the same in JSON and TOML.
    assets = ", ".join(f'{{ source = {json.dumps(str(source))}, dest = "{dest}", mode = "{mode}" }}' for source, dest, mode in files)
    out = STAGE / "soloveyko.rpm"
    # A prerelease follows "~", which sorts before the release itself; "-" isn't allowed.
    version = version.replace("-", "~")
    run("cargo", "generate-rpm", "-p", "crates/app", "-s", f'version = "{version}"', "-s", f"assets = [{assets}]", "-o", out)
    return out


def macos(app: Path) -> list[Path]:
    # Ad-hoc signed: there's no Developer ID.
    run("codesign", "--force", "--deep", "--sign", "-", app)
    archive, image, folder = STAGE / "Soloveyko.app.tar.gz", STAGE / "Soloveyko.dmg", STAGE / "dmg"
    run("tar", "-czf", archive, "-C", app.parent, app.name)
    folder.mkdir()
    shutil.move(app, folder / app.name)
    (folder / "Applications").symlink_to("/Applications")
    run("hdiutil", "create", "-volname", "Soloveyko", "-srcfolder", folder, "-ov", "-format", "UDZO", image)
    return [archive, image]


def sign(file: Path, key: str) -> None:
    env = {**os.environ, "CARGO_PACKAGER_SIGN_PRIVATE_KEY": key}
    env["CARGO_PACKAGER_SIGN_PRIVATE_KEY_PASSWORD"] = os.environ.get("TAURI_SIGNING_PRIVATE_KEY_PASSWORD", "")
    run("cargo", "packager", "signer", "sign", file, env=env)


def main() -> None:
    system = platform.system()
    flavor = sys.argv[1] if len(sys.argv) > 1 else ""
    if flavor not in FLAVORS[system]:
        raise SystemExit(f"Pick a flavor for {system}: {', '.join(FLAVORS[system])}")
    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"]["version"]
    arch = {"AMD64": "x86_64", "arm64": "aarch64"}.get(platform.machine(), platform.machine())

    # Native libraries of another flavor would otherwise be left from an earlier build.
    for name in BESIDE_THE_APP[system]:
        (RELEASE / name).unlink(missing_ok=True)
    run("cargo", "build", "--release", "--locked", "-p", "soloveyko", "--features", FLAVORS[system][flavor])
    stage(system, flavor)
    cargo_tool("cargo-packager", PACKAGER)
    settings = config(version, system)
    if system == "Linux":
        cargo_tool("cargo-generate-rpm", GENERATE_RPM)
        appimage_launcher(arch)
        made = [*packager(settings, "deb", "appimage"), rpm(version)]
    elif system == "Windows":
        made = packager(settings, "nsis")
    else:
        made = macos(next(p for p in packager(settings, "app") if p.suffix == ".app"))

    shutil.rmtree(DIST, ignore_errors=True)
    DIST.mkdir()
    label = {"Linux": "linux", "Windows": "windows", "Darwin": "macos"}[system]
    key = os.environ.get("TAURI_SIGNING_PRIVATE_KEY")
    for file in made:
        extension = ".app.tar.gz" if file.name.endswith(".app.tar.gz") else file.suffix
        target = DIST / f"Soloveyko_{version}_{label}_{arch}-{flavor}{extension}"
        shutil.copy(file, target)
        if key:
            sign(target, key)
    for file in sorted(DIST.iterdir()):
        print(f"{file.stat().st_size:>12} {file.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
