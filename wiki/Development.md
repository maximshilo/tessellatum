# Development

## Workflow

- Never commit to `main` directly.
- A milestone (a planned set of tasks) gets its own branch off `main`. Each task is a feature branch off the
  milestone's branch, with a pull request back into it, merged when the tests pass. When the milestone is finished
  and tried by hand, one pull request merges its branch into `main`. A change outside any milestone is a feature
  branch off `main`.
- Bump the version in both `pyproject.toml` and `src/tessellatum/__init__.py`, and add an entry to `CHANGELOG.md`.
- Push the branch and open a pull request. The **tests** workflow runs the suite on Windows, Linux and macOS for every
  pull request, into `main` or a milestone's branch, and every push to `main`. The **benchmark** workflow makes a few
  benchmark pages on Linux and checks their quality metrics against committed numbers (see Benchmarks below).
- Changes to the pipeline (`src/tessellatum/core/`) are benchmarked for speed and quality against the branch they
  merge into before review.

## Tests

```
.venv\Scripts\python -m pytest tests/
```

The suite (2,500+ tests) covers every pipeline stage, the guarantees a page makes (each boundary drawn once, every
region enclosed and numbered, no number on ink), the vector PDF against the raster page, the GUI (driven headless on
Qt's offscreen platform) and the benchmark harness itself. The region and rendering stages are checked for
pixel-identical output against the original implementations kept in `tests/reference_impl.py` and
`tests/reference_line_art.py`; a change meant to alter their output updates the reference deliberately.
`tests/test_page_properties.py` checks the page's rules on pictures Hypothesis generates (shapes, gradients, noise,
text, line art and mixes, on every preset): touching regions differ, every region is numbered and in one piece, the
legend's colors stay apart, the brush reaches into every region of a plain picture, and the same picture makes the
same page. It is derandomized (`derandomize=True`), so every run tests the same pictures and a failure reproduces.

**The subject model.** Leave blank's cut-out (91 MB) isn't in the repository: fetch it once into the checkout with
`.venv\Scripts\python -m tessellatum.cli models download --to src\tessellatum\resources` (git ignores it there), or
into the app's data folder with no `--to`. The tests that need it skip without it, saying why; CI downloads it into a
cache keyed on `resources/models.json`. A new model, or a new version of one, is a new file in a `models-N` release
(a pre-release, so the app's own releases and their notes ignore it) and its line in `models.json`.

**Interface tests.** They build the real window on Qt's offscreen platform and drive it as a user would: clicks, keys,
menu commands, jobs run to the end or held mid-way by a fake pipeline, file dialogs answered by the test. A window
gets no settings store (`MainWindow()` keeps nothing), so a test never reads or writes the user's settings; one that
needs a store uses a throwaway `.ini` file in a temporary folder. Offscreen fonts are about 40% wider than native ones,
so a test checks layout by relation (a row stacks where it doesn't fit; the inspector folds away below a width), never
by pixels; what the window looks like is checked on a desktop session, below. `tests/test_parity.py` holds the
window to every capability the app had before its workspace was rebuilt (1.0.21): each is still reachable.

## Dependency traps

What the libraries do that their documentation doesn't say, each found the hard way. Each is the symptom, then the
rule the code follows.

- **OpenCV 5 dropped the cascades.** `cv2.CascadeClassifier`, `cv2.groupRectangles`, the cascade files and
  `cv2.saliency` are gone. The anime-face cascade runs on the app's own kernel (`core/faces.py`), checked against
  OpenCV 4's outputs recorded from a scratch environment (inputs made with NumPy alone, so both versions see the same
  pixels). Compare a re-implementation of a removed API that way, and read OpenCV 4's source when outputs differ.
- **OpenCV 5's `cv2.dnn.ENGINE_ORT` loads without error and runs OpenCV's own engine:** the pip wheel is built
  without ONNX Runtime (`cv2.getBuildInformation()` says so). A model that loads proves nothing. Models that need
  ONNX Runtime are run by it directly (`core/text.py`, the cut-out in `core/subject.py`).
- **ONNX Runtime keeps its CPU memory arena.** With the arena on (the default), a session held about 1 GB after
  pictures of a dozen sizes; off, about 40 MB, for about 10% more time and the same output. Every session turns it off
  (`enable_cpu_mem_arena = False`). Measure a model's memory over several input sizes, not one.
- **ONNX Runtime's arithmetic differs between systems.** The cut-out's mask differs slightly on Linux and Windows, so
  a Leave blank page does too (the smoke test's cat: 476 regions on Linux, 533 on Windows); pages without it differ
  far less, line art not at all. Numbers that have to match exactly are recorded on the system that checks them
  (`benchmarks/smoke.json` is the Linux runner's).
- **A model's own preprocessing is in its model card,** not in the wrapper that usually runs it: PP-OCRv6's
  `inference.yml` asks for ImageNet's mean and deviation where RapidOCR feeds it 0.5 and 0.5, and finds clearly more
  text that way. Read the card before measuring a model through a wrapper.
- **OpenCV's precise distance transform varies in its last bit.** `cv2.distanceTransform` with `DIST_MASK_PRECISE`
  can return the same distance one unit in the last place apart on repeated calls with the same input, so an `argmax`
  over it picks either of two equally far pixels and the page stops being the same twice. Its distances are square
  roots of whole numbers: compare them squared and rounded (`labels._farthest`), so ties go to the first pixel in
  reading order. The benchmark flags a case whose repeats differ.
- **numba's cache is per source file.** Editing anything in `core/kernels.py` makes the next process recompile every
  kernel it calls, which can double the first page's time. A slowdown on the first page after touching the kernels is
  compilation: warm up before timing (the benchmark does a warm-up run per case).
- **PDFium drops what a path costs past its cell limit.** Its rasterizer keeps at most 1024 x 4096 coverage cells per
  path and silently drops the rest, filling the row where it stopped to the page's edge. `core/export.py` keeps every
  path within `PATH_CELL_BUDGET` (`_stroke_groups`, `_nests`, `_fill_bands`); a new large path in the PDF goes through
  them. To check a large render, render the same PDF in tiles through a swapped `/MediaBox` and compare.
- **QtPdf's clipped render is offset.** `setScaledClipRect` renders the clip 3-28 device pixels from where a whole
  sheet puts it, growing with the distance from the corner. Widths read from a clip are right, positions aren't: a test
  that checks positions renders the whole sheet (`tests/pdf_reading.py`).
- **Qt's offscreen platform has no fonts.** Every glyph is a box, so a screenshot shows nothing readable, though tests
  that read a widget's text work. To look at a widget, build it on the native platform and `grab()` it without
  `show()` (see "Layout at every size" and "Screenshots").
- **`git archive` leaves out what git ignores.** A git ref's benchmark run is extracted that way, so it lacked the
  downloaded cut-out model and its Leave blank pages left nothing blank (until 2.0.84). The harness now copies the
  checkout's downloaded models in, and the **benchmark** workflow checks a ref's page is the checkout's.

## Translations

Every string the interface shows goes through `gui.i18n.translate(context, text)` (Qt's
`QCoreApplication.translate`), its context the module it is in; a string kept in a constant is marked with
`QT_TRANSLATE_NOOP` and translated where it is shown. The core has no Qt, so its words (the settings' registry, the
versions' and stages' names) are translated as they are shown, with `i18n.term`, under the context `settings`.
Placeholders are named and filled after the translation, and the string `translate` returns writes the numbers it is
filled with in the locale's format.

```
.venv\Scripts\python packaging\update_translations.py            # what is collected, by context
.venv\Scripts\python packaging\update_translations.py de fr      # write or update translations/tessellatum_de.ts, _fr.ts
.venv\Scripts\python packaging\update_translations.py --release  # compile them into the app's .qm files
```

A `.ts` file is edited in Qt Linguist. Updating keeps every translation still in use and marks the ones whose string
is gone as vanished rather than deleting them. Two checks help a translation:
- `TESSELLATUM_PSEUDO_LOCALE=1` runs the app in a pseudo-locale: every string accented and about 40% longer, in
  brackets. Text without brackets isn't translatable, and a label that clips has a fixed width.
- `-reverse` lays the window out right to left.

The tests check that every string the interface asks for is in the catalog and that the pseudo-locale leaves no English
shown (`tests/test_i18n.py`).

## Adding to the app

The registry (`core/settings.py`) is the one list of the settings: the panel, the presets, undo, projects, recovery,
the search, the Python API, the command line and the [Settings reference](Settings-Reference) are made from it. What a
new setting, stage or edit needs is below, each step with the test that notices when it is missing.

### A setting

1. **Its entry in `core/settings.py`.** A number is a `Setting` (its owner, range, step, unit and tooltip); a switch is
   a `Choice` of kind `BOOL`, named in `SWITCHES`. Either also has its line in the registry's descriptions: its
   category and section in the panel, its level, its unit kind, the words it is searched by, and when it means nothing.
   *Checked by* `tests/test_registry.py` (every entry described, every field of the owners a setting or a choice's).
2. **Its field on the object it sets.** `Handling` (`core/pipeline.py`), `DifficultyParams` (`core/difficulty.py`, set
   by the presets), `PageStyle` (`core/render.py`) or `FactsSettings` (`core/page_facts.py`). A switch, or any choice,
   also has its field in `DocumentSettings` and its line in `CHOICE_FIELDS` (`app/snapshot.py`); what a project keeps
   and what the API takes are read from it. *Checked by* `tests/test_settings.py` (every field the pipeline takes is
   offered or set otherwise) and `tests/test_project.py` (every choice kept).
3. **The stage that reads it declares it** in its `reads` (`handling.name`, say; see below), then the code that uses
   it. *Checked by* the stage itself: reading a field it doesn't declare raises `UndeclaredRead`.
4. **The version, and the reference made again:** `.venv\Scripts\python docs\make_settings_reference.py` brings
   [Settings reference](Settings-Reference) up to date. *Checked by* `tests/test_settings_reference.py`.

A number then has its slider in its section of the panel, and a switch its checkbox, with nothing written for them in
the interface: a new number touches three source files (the registry, the module that owns it, the version), a switch
four (and `app/snapshot.py`), plus the code that uses it. A choice of one of a list, or anything shown otherwise, also
needs its widget in `gui/controls_panel.py`: made, named in `choice_widgets` (where the panel places it, by its
section), kept in the settings store, and read into and out of a snapshot (`tests/test_registry.py` checks every
choice has a widget).

### A pipeline stage

A page is made in stages (`core/stages.py`). A stage's result has a key made of what it was made from: its inputs'
keys, the values it was given and the settings fields it declares. A cached stage is kept under that key, so it is made
again exactly when one of those changes, and no key is written by hand.

1. **Its step:** a function given its inputs' values, its values, and a guarded copy of each settings object it reads
   (`params`, `handling`, `style`), in `core/pipeline.py` or the module that does the work.
2. **Its `Stage(name, step, reads=..., cached=..., cancellable=...)`** beside the others in `core/pipeline.py`. `reads`
   lists every field the step reads (`params.num_colors`, `handling.text`, `style.tone`).
3. **Run where it belongs.** `_make_page` is the order of the page's parts (`_seen`, `_colors`, `_cut`, `_drawn`); each
   runs its stages with `Stage.run(cache, image, *inputs, settings=..., check_cancelled=...)`.
4. **If the painter waits for it,** its key and words in `pipeline.STAGES`, which the status bar shows as the page is
   made, started with `stages.start(key)`.

*Checked by* `tests/test_stages.py` (keys, the read guard, and no key written by hand anywhere in the pipeline),
`tests/test_stage_cache.py` (the stages announced in order, made again when what they read changes, and the page the
same made from kept stages as from scratch), `tests/test_regions_equivalence.py` (the region and rendering stages
pixel for pixel against `tests/reference_impl.py`) and `tests/test_page_properties.py` (the page's rules). A change to
the pipeline is also benchmarked against the branch it merges into (below).

### An edit kind

1. **`core/edits.py`:** its name in `KINDS` (and in `COLORED` if it carries a color), how many points it takes
   (`_POINTS`), and what it does in `apply_edits`, with a reason for each way it can miss (`NO_REGION`, `TOO_THIN`...).
2. **`gui/region_edits.py`:** how the edits list says it (`EditRow.text`), and its reasons in words (`reason_text`).
3. **`gui/edit_controller.py`:** the tool or command that makes it, with the command in `gui/actions.py`.
4. **`app/project.py`:** nothing, if it is a kind, its points and a color. A new field is read and checked there, and an
   edit an older version of the app couldn't read raises `FORMAT_VERSION`.

*Checked by* `tests/test_edits.py` (what it does to the regions), `tests/test_region_editor.py` (the tool on the
window), `tests/test_frame.py` (kept on the picture whatever its framing) and `tests/test_project.py` (kept in a
project).

### The window

`gui/main_window.py` builds and lays out the widgets; its work is in five controllers, each a plain class that reads the
window as its host: `page_controller` (pages made, their freshness, the pages kept), `file_controller` (opening,
saving, recovery), `export_controller`, `brush_controller` and `edit_controller`. A controller asks the window for its
dialogs (`ask_open_path`, `ask_export_path`, `_ask_unsaved`...), which tests answer in the window's place, and has
tests of its own with a fake host (`tests/test_*_controller.py`). `tests/test_main_window.py` checks that every
`window.x.y` the app's start-up names is there, since no test starts the app itself.

## Layout at every size

```
.venv\Scripts\python docs\check_layout.py OUT_DIR                        # 100-200%, 1280×720 and 1920×1080
.venv\Scripts\python docs\check_layout.py OUT_DIR --pseudo --scales 1 1.5 --sizes 1280x720 2560x1440
```

It draws the window, the export dialog and the Preferences at each interface scale (a process each, with
`QT_SCALE_FACTOR`) and window size, saves the screenshots and writes `layout.md`: whether the window fits and which
text is cut. It needs a desktop session (Qt's offscreen platform has no fonts); the **layout** workflow runs it on
the three platforms.

## Screenshots

```
.venv\Scripts\python docs\make_screenshot.py --set OUT_DIR                 # 9 views x 2 themes x 2 sizes
.venv\Scripts\python docs\make_screenshot.py --compare REF_DIR OUT_DIR     # a set against its references
```

The set is the welcome, the Generation and Colors pages, a region selected, the analysis, two comparisons, the export
dialog and the Preferences, in the light and dark themes, at 1280×720 and 1920×1080. `--compare` fails when more than
1% of a shot's pixels differ by more than a few levels. Fonts and anti-aliasing differ by platform, so references are
kept per platform and display, and the comparison runs locally, not in CI: it checks that a change meant to leave the
window alone did.

## Verification matrix

What has been checked where:

| | Windows 11 | macOS (CI, Apple silicon) | Linux (CI, X11 under Xvfb) |
|---|---|---|---|
| Test suite | every pull request | every pull request | every pull request |
| Test suite, oldest dependency versions (Python 3.11) | | | every pull request |
| Test suite, newest dependency versions | every week (**newest**) | | every week (**newest**) |
| Benchmark smoke test (two images' quality, a ref's page) | | | every pull request touching the pipeline (**benchmark**) |
| Standalone build and self-test | every release, and every pull request touching the packaging | same | same |
| Layout at 100-200%, both themes | `check_layout.py`, 1280×720 to 3840×2160 | the **layout** workflow, to 2560×1440 | the **layout** workflow, to 2560×1440 |
| Pseudo-locale (strings 40% longer) | locally and in CI | in CI | in CI |
| Keyboard-only use; names and roles for assistive technology | tested; the UI Automation tree walked once | tested headless | tested headless |
| Screen readers (Narrator, NVDA, VoiceOver, Orca) | not yet | not yet | not yet |
| Real display scaling, mixed-DPI monitors | not yet (scales set with `QT_SCALE_FACTOR`) | Retina not checked | not yet |
| Native file dialogs, the app menu | by hand | menu roles tested; not by hand | not by hand; Wayland not checked |

## Benchmarks

```
.venv\Scripts\python benchmarks\bench.py run main WORKTREE
.venv\Scripts\python benchmarks\bench.py compare main-<commit> worktree-<commit>-dirty
.venv\Scripts\python benchmarks\ui_bench.py OUT_DIR       # the app's responsiveness, through the real window
```

See [Quality and performance](Quality-and-Performance) for what is measured, and `benchmarks/README.md` for every
metric and tolerance. The **benchmark** workflow's smoke test checks two images' pages against the numbers in
`benchmarks/smoke.json`, each within its tolerance. They are the Linux runner's numbers, since pages differ a little
between systems; a change meant to alter those pages commits the numbers the failing run uploads
(`benchmarks/README.md`, "Smoke test").

## Releasing

1. Merge the version bump (with its `CHANGELOG.md` entry) into `main`.
2. Tag the merge commit and push the tag:
   ```
   git tag -a v1.2.3 -m "Tessellatum 1.2.3"
   git push origin v1.2.3
   ```
3. The **release** workflow builds the standalone app with PyInstaller on Windows and Linux (Ubuntu 22.04, for the
   oldest glibc), checks that each build makes and exports a page
   (`Tessellatum --self-test`, `src/tessellatum/selftest.py`) and that its `tessellatum-cli` converts a picture to a
   PDF, a PNG and a palette with a JSON report, and publishes them as one GitHub release:
   `Tessellatum-1.2.3-windows-x64.zip` and `-linux-x64.tar.gz`. The macOS build (Apple silicon) is apart, since
   GitHub's macOS runners went unacquired for hours at a time and held every release up: once the release is out, run
   **release-macos** (Actions > release-macos > Run workflow, or `gh workflow run release-macos.yml -f tag=v1.2.3`).
   It builds the tag on macOS, checks the build as the others are checked, attaches
   `Tessellatum-1.2.3-macos-arm64.zip` to the release and changes its notes' macOS line to say how to open it. Its notes
   (`packaging/release_notes.py`) are every version's `CHANGELOG.md` section since the previous release's tag, then the
   pinned packages that changed since it, then how to download and run the app. A pull request that touches the
   packaging builds and checks both without publishing.

### Pinned dependencies

A release build installs the exact versions in its platform's lock file, `packaging/locks/<platform>-requirements.txt`
(Python 3.12), into a fresh virtual environment, so two builds of one tag install the same packages;
`packaging/locks.py check` lists them in the build log and fails the build if the environment has anything else. To refresh the files after `pyproject.toml`'s dependencies
change, or to move every pin at once, run **lock** (Actions > lock > Run workflow), download its `lock-*` artifacts
and commit their files in a pull request, whose release builds then check them. Dependabot moves pins in between,
in one pull request a week (`.github/dependabot.yml`, which also keeps the workflows' actions current), and that
pull request's release builds check them the same way.

The tests run at both ends of what `pyproject.toml` allows. Pull requests test the newest versions, and the Linux
Python 3.11 job tests the oldest: the oldest release each lower bound allows, resolved with uv. A lower bound is the
oldest release the whole suite passes with, so raise it when a test needs a newer one. Every Monday the **newest**
workflow runs the suite against the newest release of everything on Windows and Linux, so a new OpenCV, NumPy, ONNX
Runtime, Numba or PySide6 that breaks something shows up between pull requests; a failure opens an issue.

## Keeping the docs current

The README, these wiki pages and the gallery describe the project as it is, so they change with it:

- **Wiki:** these pages live in the main repository under `wiki/`, and the **wiki** workflow publishes them to the
  GitHub wiki on every push to `main` that touches them. Edit them there, in the same pull request as the change they
  describe; edits made in GitHub's wiki editor are overwritten.
- **README:** the landing page; brief, with the details here.
- **Images:** `docs/make_assets.py` regenerates the gallery, the README banner and the social preview with the current
  pipeline, through the Python API (its pages made as the app previews them), and `docs/make_screenshot.py` the app screenshot (and, with `--set`, the screenshots above). Run them
  when the pages change visibly, and before a release. The social preview is uploaded by hand in the repository's
  settings.
- **Logo and icons:** edit the logo in `packaging/icons/make_logo.py`, then run it and `make_icons.py` (both in
  `packaging/icons/`) to write the SVG masters and every platform's icon into `src/tessellatum/resources/`, and
  `docs/make_assets.py` for the banner.
