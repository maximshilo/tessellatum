# Command line and Python API

Tessellatum makes pages without its window too: `tessellatum-cli` from a terminal, or `tessellatum.api` from Python.
Both make the same pages and write the same files as the app's Export, byte for byte (a test checks it), and take
the same settings: a preset, a settings file, any setting by name.

## Where it is

- **The downloaded app** (Windows, Linux): `tessellatum-cli` is in the app's folder, beside `Tessellatum`. On Windows
  it is `Tessellatum\tessellatum-cli.exe`, a console program: run it from Command Prompt, PowerShell or Windows
  Terminal (`Tessellatum.exe` itself is a windowed app and can't print to a terminal; given a command, it says where
  the command line is).
- **From source or pip** (any system, macOS included): `pip install -e .` installs `tessellatum-cli`, and
  `tessellatum COMMAND ...` works the same.
- **macOS app:** the release's `Tessellatum-<version>-macos-arm64.zip`, where it has one, or a `Tessellatum.app` built
  with `packaging/build_macos.sh`, takes
  the commands from Terminal at `Tessellatum.app/Contents/MacOS/Tessellatum convert ...`; a symlink named
  `tessellatum-cli` to it gives the short name. Unsigned, macOS asks once before it runs.

## Making pages: `convert`

```
tessellatum-cli convert cat.jpg                                   # cat.pdf, beside it
tessellatum-cli convert photos -o pages -p Beginner,Medium        # two levels of every picture in photos
tessellatum-cli convert "holiday\*.jpg" -f pdf,png,palette --dpi 300
tessellatum-cli convert work.tessellatum -f png --variant completed,tinted
tessellatum-cli convert cat.jpg --crop 0.1,0,0.9,1 --straighten 2.5 -o cat-framed.pdf
tessellatum-cli convert photos -r -o pages --json > report.jsonl
```

**Inputs.** Pictures (PNG, JPEG, BMP, WebP, TIFF, GIF, as Open reads them), projects (`.tessellatum`: the picture with
its settings, framing, detail strokes and region edits), folders (the pictures and projects in them; `-r` for
subfolders too) and patterns (`*`, `?`, `[...]`, expanded by the program, so they work in Command Prompt and
PowerShell, which leave them as typed). Every input is found, and every file named, before any page is made; each
input is made once, in sorted order. A pattern or a name matching nothing is reported, and the rest are made.

**Outputs.**

| argument | default | |
|---|---|---|
| `-o PATH` | beside each input | a folder (made if missing; with `-r`, its subfolders repeat the input's), or a file name when the run writes one file |
| `-f LIST` | `pdf` | `pdf`, `png`, `svg`, `palette`, `project`, by commas |
| `--variant LIST` | `page` | `page`, `completed` (painted in), `tinted` (the painting guide), `lines` (without numbers), `values` (painted in grays), for PDFs, PNGs and SVGs |
| `--dpi N` / `--pixels N` | 600 dpi | a PNG's resolution, or its long edge in pixels |
| `--tile [SHEET]` | off | a PDF's page over overlapping sheets of `a4`, `letter`, `a3` or `tabloid`, after a map of how they join; alone, `letter` for a paper sized in inches, else `a4` (put it after the inputs, or give the sheet) |
| `--overlap MM` | 10 | how much of the page neighboring tiled sheets both print, 0 to 50 |
| `--palette-format F` | `gpl` | `gpl` (GIMP, Krita, Inkscape), `ase` (Adobe), `swatches` (Procreate; past 30 colors, several files) |
| `--overwrite` | off | replace files that exist; otherwise they are skipped and reported, so a run made again makes only what is missing |
| `-n`, `--dry-run` | off | say what would be written, write nothing |

Files are named `NAME.pdf`; with several levels `NAME-Beginner.pdf`; a variant adds `-completed`, `-tinted`, `-lines` or `-values`. Two
inputs that would write the same file (`a/cat.jpg` and `b/cat.png` into one folder) are refused, never overwritten.
Every file is written to a temporary name beside it and renamed into place: a failure or Ctrl-C never leaves half a
file.

**Settings**, each over the one before:

| argument | |
|---|---|
| (the defaults) | the app's settings as installed: Medium, A4, paper and paint |
| `-s FILE` | a settings file (`tessellatum-cli settings` writes one) or a project, whose settings are taken. A project given as an input brings its own settings here |
| `-p NAME[,NAME...]` | a difficulty preset, built in or one of your own; several (or `all`) make several levels of each picture |
| `--paper PAPER` | a paper by name (`A3`, `Letter`, `"40 x 50 cm canvas"`) or a size (`210x297mm`, `21x29.7cm`, `8.5x11in`) |
| `--set NAME=VALUE` | any setting by name (`tessellatum-cli settings --list`), repeatable: `--set num_colors=30 --set line_art=off` |

A setting a preset sets, changed with `--set`, makes the level Custom with the preset's other values, as moving its
slider in the app does. A wrong name, value or file is found before any page is made, with what is wrong said (and a
"did you mean").

**Framing.** A photo is turned as its camera held it (its EXIF orientation tag) unless `--no-exif`. Then, as the Frame
Picture dialog applies them: `--mirror` (left to right), `--turn 90|180|270` (clockwise), `--straighten DEGREES` (up to
45, counterclockwise for more), `--crop L,T,R,B` (the part kept, as shares from 0 to 1 of the picture turned). Any of
them replaces a project's own framing; its strokes and edits stay where they were painted.

**What it says.** A line on stderr for each file, with the page's paper, regions, colors, difficulty and painting
time, and the Export dialog's warnings; a counter on a terminal; a closing count. `-q` says only errors, `-v` also
each page as it is made. Nothing is ever asked.

## JSON Lines

With `--json`, stdout carries one JSON object per line for each file written, skipped or failed (and for each input
that failed before any file), as each is done; stderr then says only errors. The lines are UTF-8 whatever the
console's code page.

```json
{"schema": 1, "status": "written", "input": "C:/pictures/lion.jpg", "output": "C:/pages/lion-Medium.png",
 "format": "png", "variant": "page", "level": "Medium", "preset": "Medium", "paper": "A4", "size_mm": [277.0, 184.7],
 "regions": 1457, "colors": 24, "difficulty": {"score": 6, "parts": ["small regions (half under 11 mm²)",
 "numbers beside their regions (48%)"]}, "hours": [10, 25], "warnings": [{"code": "low-dpi", "message": "Under 150
 dpi, the lines and numbers print soft: 100 dpi is for a screen.", "values": {"dpi": 100.0, "low_dpi": 150.0}}],
 "error": null}
```

| field | |
|---|---|
| `schema` | 1. Fields are only added within a schema; one removed or changed in meaning makes it 2 |
| `status` | `written`, `skipped`, `failed`, or `planned` (a dry run) |
| `input`, `output` | absolute paths with `/`; `outputs` lists every file of a palette written as several |
| `format`, `variant`, `level` | as asked; `level` is the preset named with `-p`, or null |
| `preset`, `paper`, `size_mm` | the page's difficulty (Custom when changed), its paper, its printed size |
| `regions`, `colors`, `difficulty`, `hours` | the page's facts, as the Analysis page tells them: the score 1 to 10 and what makes it so; the painting time, quick to slow |
| `warnings` | each `code` (`low-dpi`, `small-numbers`, `procreate-split`, `one-sheet`), `message` and `values`; first, on a page asked to leave its background blank but made as is, why: `subject-model-missing`, `subject-runtime-old`, `line-art`, `no-subject`, `subject-fills-frame` |
| `error` | null, or `code` and `message`: `not-found`, `unreadable`, `too-large`, `bad-project`, `bad-settings`, `bad-resolution`, `exists`, `same-output`, `cannot-write`, `no-qt`, `internal` (a bug: please report it) |

## Exit codes

| code | |
|---|---|
| 0 | every file written, or skipped as existing |
| 1 | an input or a file failed; the others were still written |
| 2 | the command line or a settings file is wrong, found before any page was made |
| 130 | stopped by Ctrl-C; the files written stay, none half written |

## Settings files: `settings`

```
tessellatum-cli settings -p Hard --paper A3 --set num_colors=30 > hard-a3.json
tessellatum-cli convert photos -s hard-a3.json
tessellatum-cli settings --list            # every setting: range, unit, default, whether the presets set it
tessellatum-cli settings --list --json
```

`settings` layers its arguments as `convert` does and prints the result as a settings file: every setting by name, the
paints included; never a framing, detail strokes or region edits, which belong to one picture.

## Downloaded models: `models`

```
tessellatum-cli models                     # each model, and whether it is here
tessellatum-cli models download            # once, into the app's data folder (or --to FOLDER)
```

The app's own downloads include every model. A copy run from the source lacks the one too large for it, Background:
Leave blank's subject model; `models download` fetches it from the project's `models-1` release, checked against its
SHA-256, into the folder the app and the API look in. Without it, `--set background="Leave blank"` makes the page as
is and warns `subject-model-missing`.

## Python API

```python
from tessellatum import api

picture = api.open_picture("cat.jpg")                  # or: picture, settings = api.open_project("work.tessellatum")
settings = api.settings("Beginner", paper="A3", num_colors=12, line_art="off")
page = api.make_page(picture, api.framed(settings, picture.upright), progress=print)
print(page.regions, page.colors, page.difficulty, page.hard_parts, page.hours)
api.save_pdf(page, "cat.pdf")
api.save_png(page, "cat.png", dpi=300, variant="completed")
api.save_palette(page, "cat.ase")
for warning in page.warnings("png", dpi=100):
    print(warning.code, warning.message)
```

| | |
|---|---|
| `open_picture(path)`, `open_project(path)` | a `Picture` (`name`, `size`, `upright`: the camera's turn), and a project's `Settings` |
| `settings(preset, base=, paper=, presets_file=, **values)` | settings layered as the panel layers them |
| `read_settings(path)`, `settings_text(settings)` | settings files, read and written |
| `framed(settings, framing)` | the picture framed (`Framing`: mirrored, quarter turns, straightened, cropped) |
| `make_page(picture, settings, progress=, cancel=, preview=)` | a `Page`, made as the Export makes it (or, with `preview=True`, as the app previews it: smaller, quicker); `progress` gets shares 0 to 1, `cancel` returning True raises `Cancelled` |
| `Page.image(variant)` | the page drawn as a Pillow image: `page`, `completed`, `tinted`, `lines`, `values` |
| `save_pdf`, `save_png`, `save_svg`, `save_palette`, `save_project` | files, written whole or not at all; `save_pdf(page, path, tile="A4", overlap_mm=10)` prints the page over sheets (`tile=True`: Letter for a paper sized in inches, else A4) |
| `Page.sheets(tile, overlap_mm)`, `Page.warnings(format, dpi=, palette_format=, tile=)` | how many sheets a tiled PDF takes, (columns, rows); what an export is warned of |
| `setting_names()`, `PRESETS`, `PAPERS`, `VARIANTS` | what can be set |
| `download_models(progress=, cancel=)` | the models the source doesn't hold, downloaded into the app's data folder (see `models` above); their files. `progress(key, done, total)`; a failure raises `WriteError` (`download-failed`), a cancel `Cancelled` |
| `TessellatumError` | every error's base, with a `code` (as in the JSON): `PictureError`, `ProjectError`, `SettingsError`, `WriteError`, `Cancelled` |

The API needs no Qt except to draw a PNG (QtPdf, off screen when no window runs, the same pixels either way). It is
**provisional** through 2.x: changes are named under "API" in the changelog, and anything removed is deprecated for a
minor release first. One page at a time per process is the supported use.
