#!/usr/bin/env python3
"""Cross-platform launcher: python start.py [web_ui options]."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    directory = Path(__file__).resolve().parent
    python = Path(sys.executable)
    for name in (".venv", "venv", "env"):
        candidate = directory / name / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if candidate.is_file() and (os.name == "nt" or os.access(candidate, os.X_OK)):
            python = candidate
            break
    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    try:
        return subprocess.call(
            [str(python), "-u", str(directory / "web_ui.py"), *sys.argv[1:]],
            cwd=directory, env=environment,
        )
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        print(f"Could not launch Model Workshop with {python}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
