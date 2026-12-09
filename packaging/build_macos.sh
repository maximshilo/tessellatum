#!/usr/bin/env bash
# Build a standalone Tessellatum.app for macOS (no installer required).
# Usage: ./packaging/build_macos.sh
#
# Releases have no macOS app for now: the release workflow (.github/workflows/release.yml)
# has its macOS build turned off, since GitHub's runners for it went unacquired too often.
# This script makes the same build it did. Check it with
# `dist/Tessellatum.app/Contents/MacOS/Tessellatum --self-test DIR`; run the result from
# a terminal to see any error.
# The Dock icon is src/tessellatum/resources/icon.icns, rendered with the other
# platforms' icons from the logo's SVG masters by packaging/icons/make_icons.py.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ ! -d .venv ]; then
    python3 -m venv .venv
fi

./.venv/bin/pip install --upgrade pip
./.venv/bin/pip install -e ".[dev]"
# The models too large for the source (src/tessellatum/resources/models.json), checked, for the build to include.
./.venv/bin/python -m tessellatum.cli models download --to src/tessellatum/resources
./.venv/bin/pyinstaller --noconfirm --clean \
    --workpath build/_pyinstaller_scratch --distpath dist \
    packaging/tessellatum.spec

echo
echo "Build complete: dist/Tessellatum.app  <-- run THIS one"
echo "(build/_pyinstaller_scratch is just intermediate scratch space -- ignore it)"
echo "Copy it to /Applications (or anywhere) and double-click to launch it."
