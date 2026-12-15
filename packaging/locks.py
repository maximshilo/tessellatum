"""The release builds' lock files, ``packaging/locks/<platform>-requirements.txt``: every package a release build
installs, pinned, so two builds of one tag install the same versions.

    python packaging/locks.py write windows-x64 locks/windows-x64-requirements.txt
    python packaging/locks.py check packaging/locks/windows-x64-requirements.txt

``write``, run by ``.github/workflows/lock.yml`` in a fresh virtual environment after ``pip install -e .
pyinstaller``, saves the packages that Python has, as ``pip freeze`` lists them, under a header saying where they
came from. ``check``, run by the release workflows after installing with ``-c`` the platform's file, fails if that
Python has a package the file doesn't pin, has one at another version, or lacks one it pins: a dependency added to
or dropped from pyproject.toml without a new lock file stops the release instead of going out unpinned. Both print
the packages to the build log.

The file names hold "requirements" so Dependabot's pip updater finds them (``.github/dependabot.yml``).
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

# The platforms a release is built for (the release workflows' ``platform`` names) and how the notes name them.
PLATFORMS = {"windows-x64": "Windows", "linux-x64": "Linux", "macos-arm64": "macOS"}

LOCKS = Path(__file__).resolve().parent / "locks"


def lock_path(platform: str) -> Path:
    return LOCKS / f"{platform}-requirements.txt"


def normalized(name: str) -> str:
    """A package name as pip compares them (PEP 503): ``Foo_Bar`` and ``foo-bar`` are one package."""
    return re.sub(r"[-_.]+", "-", name).lower()


def pins(text: str) -> dict[str, tuple[str, str]]:
    """The packages ``text`` (a lock file, or ``pip freeze``'s output) pins: normalized name -> (name as written,
    version). Comments, blank lines and lines without ``==`` are skipped."""
    out: dict[str, tuple[str, str]] = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        name, sep, version = line.partition("==")
        if sep and name.strip():
            out[normalized(name)] = (name.strip(), version.strip())
    return out


def unpinned(text: str) -> list[str]:
    """``pip freeze`` lines that name a package without a version, such as one installed from a path or a URL."""
    lines = [line.strip() for line in text.splitlines()]
    return [line for line in lines if line and not line.startswith(("#", "-e ")) and "==" not in line]


def problems(lock_text: str, freeze_text: str) -> list[str]:
    """What keeps the installed packages (``freeze_text``) from being exactly the lock file's (``lock_text``)."""
    locked, have = pins(lock_text), pins(freeze_text)
    out = [f"{line}: installed without a version" for line in unpinned(freeze_text)]
    for key, (name, version) in sorted(have.items()):
        if key not in locked:
            out.append(f"{name} {version} is installed but the lock file doesn't pin it")
        elif locked[key][1] != version:
            out.append(f"{name} {version} is installed but the lock file pins {locked[key][1]}")
    for key, (name, version) in sorted(locked.items()):
        if key not in have:
            out.append(f"{name} {version} is pinned but not installed")
    return out


def installed() -> str:
    """This Python's packages, as ``pip freeze`` lists them, without the editable install of Tessellatum itself."""
    run = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--exclude-editable"], check=True, capture_output=True, text=True
    )
    return run.stdout


def header(platform: str) -> str:
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    return (
        f"# Every package a {PLATFORMS[platform]} release build installs ({platform}, Python {version}), pinned.\n"
        "# Made by .github/workflows/lock.yml (pip install -e . pyinstaller in a fresh environment, then pip freeze);\n"
        "# updated by Dependabot or by running that workflow again. The release build fails if it installs anything\n"
        "# else (packaging/locks.py check).\n"
    )


def write(platform: str, path: Path) -> None:
    if platform not in PLATFORMS:
        raise SystemExit(f"unknown platform {platform!r}: one of {', '.join(PLATFORMS)}")
    body = "".join(f"{line.strip()}\n" for line in installed().splitlines() if line.strip())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((header(platform) + body).encode("utf-8"))  # "\n" endings on every platform
    sys.stdout.write(header(platform) + body)


def check(path: Path) -> None:
    have = installed()
    sys.stdout.write(have)
    found = problems(path.read_text(encoding="utf-8"), have)
    if found:
        sys.stderr.write(f"The installed packages don't match {path.name}:\n")
        sys.stderr.write("".join(f"  {problem}\n" for problem in found))
        sys.stderr.write("Run .github/workflows/lock.yml and commit its files (see Development in the wiki).\n")
        raise SystemExit(1)
    print(f"Every installed package is the version {path.name} pins ({len(pins(have))} packages).")


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 3 and args[0] == "write":
        write(args[1], Path(args[2]))
    elif len(args) == 2 and args[0] == "check":
        check(Path(args[1]))
    else:
        raise SystemExit("usage: locks.py write PLATFORM FILE | locks.py check FILE")
