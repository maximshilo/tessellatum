"""Regenerate the images the README, the wiki and the repository's social preview show, with the current pipeline.

Run from the repository root after a change that visibly alters the pages (and before a release):

    .venv\\Scripts\\python docs\\make_assets.py

It writes:

- ``docs/assets/banner.png``: the README's banner;
- ``docs/assets/social-preview.png``: 1280 x 640, for the repository's Settings > Social preview (uploaded by hand:
  GitHub has no API for it);
- ``docs/gallery/<name>.jpg``: one strip per sample image -- the original, the coloring page and the page painted in.

Every picture comes from ``tests/sample_images/`` (CC0 or public domain, see its ``SOURCES.md``), so the outputs are
safe to publish. Pillow writes no metadata into them.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tessellatum import api  # noqa: E402

SAMPLES = ROOT / "tests" / "sample_images"
RESOURCES = ROOT / "src" / "tessellatum" / "resources"
LOGO = RESOURCES / "app-icon" / "512.png"  # rendered from logo.svg by packaging/icons/make_icons.py
FONTS = RESOURCES / "fonts"
ASSETS = ROOT / "docs" / "assets"
GALLERY = ROOT / "docs" / "gallery"

# Gallery entries: output name, sample image, difficulty preset, and a Background choice if not As is (Leave blank
# needs the subject model: tessellatum-cli models download) and an Edges choice if not Smooth. The README shows the
# first few (see its Gallery).
GALLERY_ITEMS = [
    ("photo-lion", "l-photo-lion.jpg", "Medium"),
    ("painting-portrait", "l-painting-face-girl-with-a-pearl-earring.jpg", "Medium"),
    ("painting-dark-portrait", "l-painting-face-juan-de-pareja.jpg", "Medium"),
    ("cartoon-line-art", "m-cartoon-bold-lines-girl.png", "Medium"),
    ("comic-text", "m-comics-upside-downs-writing-pig.jpg", "Medium"),
    ("photo-castle", "l-photo-switzerland-castle.jpg", "Medium"),
    ("photo-cat", "l-photo-cats-face.jpg", "Medium"),
    ("photo-architecture", "l-photo-palermo-castle.jpg", "Hard"),
    ("photo-sunset", "l-photo-sunset-silhouette-reflections.jpg", "Medium"),
    ("illustration-scan", "m-cartoon-complex.jpg", "Medium"),
    ("cartoon-grays", "m-cartoon-bold-lines-reaper.png", "Medium"),
    ("photo-background-blank", "l-photo-palermo-castle.jpg", "Medium", "Leave blank"),
    ("photo-straight-edges", "l-photo-lion.jpg", "Beginner", "As is", "Straight"),
    ("photo-stained-glass", "l-photo-lion.jpg", "Medium", "As is", "Smooth", "Stained glass"),
]

PAPER = (255, 255, 255)
BACKDROP = (246, 245, 241)
INK = (27, 27, 26)
ACCENT = (13, 116, 104)  # Viridian, the app's accent (gui/theme/tokens.py)
MUTED = (98, 97, 92)
PANEL_HEIGHT = 560
GAP = 14
LABEL_BAR = 46


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Inter, the app's typeface (bundled with it), else Segoe UI or Arial, else Pillow's own scalable font."""
    inter = FONTS / ("Inter-SemiBold.ttf" if bold else "Inter-Regular.ttf")
    for name in (str(inter), *(("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf"))):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def make_page(sample: str, preset: str, background: str = "As is", edges: str = "Smooth", make: str = "Paint by numbers"
              ) -> tuple[Image.Image, api.Page]:
    """The sample's page at its level (and ``background``, ``edges`` and ``make``), as the app previews it, and the picture at
    the page's size."""
    picture = api.open_picture(SAMPLES / sample)
    settings = api.settings(preset, background=background, edges=edges, make=make)
    page = api.make_page(picture, api.framed(settings, picture.upright), preview=True)
    if page.warnings("png") and page.warnings("png")[0].code.startswith("subject"):
        raise SystemExit(f"{sample}: {page.warnings('png')[0].message}")
    drawn = page.image()
    source = ImageOps.exif_transpose(Image.open(SAMPLES / sample)).convert("RGB")  # upright, as the page
    return source.resize(drawn.size, Image.LANCZOS), page


def fit_height(img: Image.Image, height: int) -> Image.Image:
    return img.convert("RGB").resize((round(img.width * height / img.height), height), Image.LANCZOS)


def strip(panels: list[Image.Image], labels: list[str]) -> Image.Image:
    """Panels side by side at one height, each labeled underneath."""
    sized = [fit_height(p, PANEL_HEIGHT) for p in panels]
    width = sum(p.width for p in sized) + GAP * (len(sized) - 1)
    out = Image.new("RGB", (width, PANEL_HEIGHT + LABEL_BAR), PAPER)
    draw = ImageDraw.Draw(out)
    label_font = font(24)
    x = 0
    for panel, label in zip(sized, labels):
        out.paste(panel, (x, 0))
        draw.rectangle([x, 0, x + panel.width - 1, PANEL_HEIGHT - 1], outline=(214, 213, 207), width=1)
        draw.text((x + panel.width / 2, PANEL_HEIGHT + LABEL_BAR / 2), label, fill=MUTED, font=label_font, anchor="mm")
        x += panel.width + GAP
    return out


def blend_across(left: Image.Image, right: Image.Image, start: float, end: float) -> Image.Image:
    """``left`` turning into ``right`` from ``start`` to ``end`` of the width (a smooth step)."""
    width, height = left.size
    t = np.clip((np.arange(width) / width - start) / (end - start), 0, 1)
    t = t * t * (3 - 2 * t)
    mask = Image.fromarray(np.tile((t * 255).astype(np.uint8), (height, 1)), "L")
    return Image.composite(right, left, mask)


def hero(source: Image.Image, page, size: tuple[int, int], center: tuple[float, float], width: float) -> Image.Image:
    """The lion: the photograph, then its page, then the page painted in, across the picture.

    The crop has ``size``'s aspect ratio, so the picture is scaled, never stretched: ``width`` of the picture's width
    (less if the picture is too short for that), around ``center`` (fractions of the picture), kept inside it.
    """
    painted = page.image("completed").convert("RGB")
    lines = page.image("page").convert("RGB")
    w, h = lines.size
    crop_w = min(width * w, h * size[0] / size[1])
    crop_h = crop_w * size[1] / size[0]
    left = min(max(center[0] * w - crop_w / 2, 0), w - crop_w)
    top = min(max(center[1] * h - crop_h / 2, 0), h - crop_h)
    box = (left, top, left + crop_w, top + crop_h)
    parts = [im.resize(size, Image.LANCZOS, box=box) for im in (source, lines, painted)]
    first = blend_across(parts[0], parts[1], 0.18, 0.28)
    return blend_across(first, parts[2], 0.55, 0.63)


def banner(width: int, height: int, art: Callable[[tuple[int, int]], Image.Image], title_size: int, subtitle_size: int,
           small_size: int) -> Image.Image:
    """The title on the left, ``art`` (called with the size it fills) on the right."""
    out = Image.new("RGB", (width, height), BACKDROP)
    art_width = round(width * 0.58)
    out.paste(art((art_width, height)), (width - art_width, 0))
    # A soft edge where the backdrop meets the picture.
    fade = round(width * 0.06)
    x0 = width - art_width
    region = out.crop((x0, 0, x0 + fade, height))
    backdrop = Image.new("RGB", region.size, BACKDROP)
    ramp = Image.fromarray(np.tile(np.linspace(255, 0, fade).astype(np.uint8), (height, 1)), "L")
    out.paste(Image.composite(backdrop, region, ramp), (x0, 0))
    draw = ImageDraw.Draw(out)
    left = round(width * 0.05)
    y = round(height * 0.24)
    # The logo before the name, as tall as its capitals and descenders; the two smaller if they'd reach the picture.
    room = (width - art_width) - left
    while True:
        logo_size = round(title_size * 1.15)
        title_font = font(title_size, bold=True)
        if left + round(logo_size * 1.22) + title_font.getlength("Tessellatum") <= room or title_size <= 24:
            break
        title_size -= 2
    logo = Image.open(LOGO).convert("RGBA").resize((logo_size, logo_size), Image.LANCZOS)
    top, bottom = title_font.getbbox("Tessellatum")[1::2]
    out.paste(logo, (left, y + (top + bottom) // 2 - logo_size // 2), logo)
    draw.text((left + round(logo_size * 1.22), y), "Tessellatum", fill=INK, font=title_font)
    y += round(title_size * 1.3)
    for line in ("Any picture into a printable", "paint-by-numbers page"):
        draw.text((left, y), line, fill=ACCENT, font=font(subtitle_size))
        y += round(subtitle_size * 1.25)
    y += round(subtitle_size * 0.7)
    draw.rectangle([left, y, left + round(width * 0.05), y + 4], fill=ACCENT)
    y += round(small_size * 1.2)
    for line in ("Computer vision  ·  Color science", "On-device neural networks"):
        draw.text((left, y), line, fill=MUTED, font=font(small_size))
        y += round(small_size * 1.35)
    return out


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    GALLERY.mkdir(parents=True, exist_ok=True)
    pages = {}
    only = set(sys.argv[1:])  # the names of the gallery pages to make again, and no banner (all, when none is named)
    for name, sample, preset, *background in GALLERY_ITEMS:
        if only and name not in only:
            continue
        source, page = make_page(sample, preset, *background)
        pages[name] = (source, page)
        level = preset
        if background and background[0] == "Leave blank":
            level += ", background left blank"
        if len(background) > 1 and background[1] == "Straight":
            level += ", straight edges"
        labels = ["Original", f"Coloring page ({level}: {page.colors} colors, {page.regions:,} regions)", "Painted"]
        if len(background) > 2:  # a Make that is not paint by numbers: a pattern, and the guide to its glass
            labels = ["Original", f"Pattern ({background[2].lower()}, {preset}: {page.regions:,} pieces, {page.colors} glasses)",
                      "Color guide"]
        panels = [source, page.image("page"), page.image("completed")]
        strip(panels, labels).save(GALLERY / f"{name}.jpg", quality=86, optimize=True, progressive=True)
        print(f"{name}: {page.colors} colors, {page.regions} regions")

    if only:
        return
    source, page = pages["photo-lion"]

    def art(size: tuple[int, int]) -> Image.Image:
        return hero(source, page, size, center=(0.535, 0.52), width=0.75)

    banner(1600, 560, art, 96, 40, 28).save(ASSETS / "banner.png", optimize=True)
    banner(1280, 640, art, 82, 36, 26).save(ASSETS / "social-preview.png", optimize=True)
    print("banner and social preview written")


if __name__ == "__main__":
    main()
