"""Dependency updates: explicit installs, verified archives, no in-place binary updates."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
import urllib.request
import zipfile


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "GGUF-Converter-GUI"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def latest_release():
    release = json.loads(fetch("https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest"))
    if platform.machine().lower() not in ("amd64", "x86_64"):
        raise RuntimeError("Automatic CPU installation currently supports x64 only; use Browse for other builds.")
    if platform.system() == "Windows":
        candidates = [a for a in release["assets"] if a["name"].endswith("-bin-win-cpu-x64.zip")]
    elif platform.system() == "Linux":
        candidates = [a for a in release["assets"]
                      if "-bin-Linux-" in a["name"] and a["name"].endswith("-x86_64.zip")]
    else:
        raise RuntimeError("Use Browse to select an sd-cli build for your platform.")
    if len(candidates) != 1:
        raise RuntimeError("Could not uniquely identify the CPU release archive. Install manually.")
    return release, candidates[0]


def installed_release(executable):
    try:
        return json.loads((Path(executable).parent / ".gguf-release.json").read_text())["tag"]
    except (OSError, ValueError, KeyError):
        return None


def script_changes(directory, sources):
    changes, errors = {}, []
    for name, url in sources.items():
        try:
            data = fetch(url)
            path = Path(directory) / name
            if not path.exists() or path.read_bytes() != data:
                changes[name] = data
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    return changes, errors


def install_scripts(directory, changes):
    # Keep a unique backup of every replaced helper, including local modifications.
    backup = Path(tempfile.mkdtemp(prefix="helpers-backup-", dir=directory))
    for name, data in changes.items():
        path = Path(directory) / name
        if path.exists():
            shutil.copy2(path, backup / name)
        fd, staged = tempfile.mkstemp(dir=directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
            os.replace(staged, path)
        finally:
            if os.path.exists(staged):
                os.remove(staged)
    return str(backup)


def install_release(directory, release, asset):
    payload = fetch(asset["browser_download_url"])
    digest = asset.get("digest", "")
    if not digest.startswith("sha256:"):
        raise RuntimeError("Release asset has no SHA256 digest; refusing automatic installation.")
    if hashlib.sha256(payload).hexdigest() != digest.split(":", 1)[1]:
        raise RuntimeError("Release archive SHA256 mismatch.")
    root = Path(directory) / "tools" / "stable-diffusion.cpp"
    root.mkdir(parents=True, exist_ok=True)
    # New directory each time: never overwrite the user's selected installation.
    target = Path(tempfile.mkdtemp(prefix="cpu-", dir=root))
    try:
        archive = target / "release.zip"
        archive.write_bytes(payload)
        with zipfile.ZipFile(archive) as zipped:
            for entry in zipped.infolist():
                resolved = (target / entry.filename).resolve()
                if not resolved.is_relative_to(target.resolve()):
                    raise RuntimeError("Unsafe path in release archive.")
                if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                    raise RuntimeError("Symlinks are not allowed in release archives.")
            zipped.extractall(target)
        name = "sd-cli.exe" if platform.system() == "Windows" else "sd-cli"
        executables = list(target.rglob(name))
        if len(executables) != 1:
            raise RuntimeError("Release does not contain exactly one sd-cli.")
        executable = executables[0]
        if platform.system() != "Windows":
            executable.chmod(executable.stat().st_mode | 0o111)
        (executable.parent / ".gguf-release.json").write_text(json.dumps({
            "tag": release["tag_name"], "asset": asset["name"], "digest": digest
        }, indent=2))
        archive.unlink()
        return str(executable)
    except Exception:
        shutil.rmtree(target)
        raise
