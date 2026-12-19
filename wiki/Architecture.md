# Architecture

## Layers

```mermaid
flowchart TB
    GUI["Presentation: MainWindow · workspace · actions · ControlsPanel · PreviewWidget · theme (PySide6)"]
    API["Python API: tessellatum.api (Qt-free) · app/exporting (the one export path)"]
    APP["Application: Document · DocumentSettings · JobManager (QtCore, no widgets)"]
    W["Concurrency: job threads (QThread) · warm-up thread · thread pool"]
    O["Orchestration: pipeline.py · settings.py · difficulty.py · print_size.py"]
    AN["Picture analysis: ink · faces · subject · text"]
    RG["Color and regions: color · quantize · regions · texture · tones · marks"]
    DR["Drawing and output: boundaries · labels · render · legend · painting · redraw · ink_outline · export"]
    K["Compute kernels: kernels.py (Numba) · parallel.py"]
    GUI --> APP
    GUI --> API
    API --> O
    APP --> W --> O
    APP --> O
    O --> AN & RG & DR
    AN & RG & DR --> K
```

The core (`src/tessellatum/core/`) never imports the GUI, and imports Qt only where a PNG is drawn (`export.py`
renders the page's PDF with QtPdf, loaded when it's called), so the pipeline is a plain function of an image and three
settings objects, which is what lets the tests and the benchmark harness call it directly. `tests/test_layers.py`
checks that the layers stay apart. All work runs off the UI
thread. The application layer (`src/tessellatum/app/`) holds what the user edits, apart from any widget, so it is
tested without a window.

The Python API (`src/tessellatum/api.py`) is the public, Qt-free way in: open a picture or a project, make settings as
the panel makes them, make the page as the Export makes it, write PDF, PNG, palette and project files. It and the
window's Export write through the same module, `app/exporting.py` (the legend's recipes and facts, the palette's
names, the export's warnings as data, every file written to a temporary name and renamed into place), so a file the
API writes is byte for byte the one the window exports; a test checks it. It imports only `core/` and the Qt-free
`app/` modules; a test imports it with PySide6 blocked and writes a PDF and a palette. Only a PNG needs Qt: QtPdf
draws it, off screen when no application runs, and the same pixels either way (tested).

## Repository

```
src/tessellatum/
  main.py          entry point: the window, or the command line's commands handed over before Qt loads
  cli.py           the command line, tessellatum-cli (on the API)
  convert.py       its convert command: inputs, output names, the run
  api.py           the public Python API (Qt-free)
  core/            the pipeline: 38 modules
  app/             the document and its settings snapshot (QtCore only)
  gui/             the Qt interface: 33 modules, and theme/ (tokens, style, icons, motion)
  resources/       the four models kept in the source and their licenses (MODELS.md); models.json, the models
                   downloaded instead (the subject cut-out); fonts/ (Inter, OFL) and icons/
                   (Lucide, ISC); the logo (logo.svg, logo-small.svg) and the app's icons rendered from it
                   (app-icon/ 16-512 px, icon.ico, icon.icns, icon.png)
tests/             pytest suite and the benchmark images (CC0 / public domain)
benchmarks/        speed and quality harness, quality spec and report
packaging/         PyInstaller spec, build scripts, release notes and the translations tool
docs/              README images and the scripts that regenerate them
wiki/              these pages (published to the GitHub wiki on every push to main)
```

## Main modules

| Module | Role |
|---|---|
| `core/pipeline.py` | Orchestration: working size, stage cache, the full generation, drawing a page at print size |
| `core/stages.py` | The stages a page is made in: each declares the settings fields it reads, its result's cache key is derived from what it was made of, and a read it doesn't declare raises |
| `core/settings.py`, `core/difficulty.py` | The settings registry: every user setting, slider or choice, with its range, default and description; the five presets |
| `core/print_size.py` | The print model: A4, A3 and A2 geometry, pixels per millimetre, unit conversions |
| `core/looks.py` | The page's look: the picture mapped (Grays) after detection and before quantize, the palette put back on the look and kept 4 ΔE00 apart |
| `core/quantize.py`, `core/color.py` | Bilateral filter, k-means palette, CIEDE2000 merge, a palette from the painter's paints and the colors they mix; exact color conversion |
| `core/paints.py`, `core/paint_kits.py` | The painter's paints: read from text and from palette files; generic sample kits to start from |
| `core/mixing.py`, `spectral_data.py` | Mixing recipes and a palette's two-paint mixes by Kubelka-Munk theory over reflectance curves; spectral.js's data (MIT) |
| `core/ink.py`, `faces.py`, `subject.py`, `text.py` | Line-art decision and ink; the three detectors; lettering. `subject.py` also holds Leave blank's cut-out (BiRefNet-lite on ONNX Runtime, its session loaded on first use and let go with `release_cutout`) |
| `core/models.py` | The models downloaded rather than kept in the source, as `resources/models.json` names them (file, size, SHA-256, URL, license): looked for in the app's resources, then the user's data folder (`AppDataLocation/models`), each checked against its SHA-256 once per file state, a damaged one never used; downloaded over verified HTTPS (the system's certificates and `certifi`'s) to a `.part` file, checked, then moved into place. The window, `tessellatum-cli models download` and `api.download_models()` download; nothing does unless asked. The release workflow and the build scripts fetch them into the bundle, CI into a cache keyed on the manifest; `packaging/export_subject_model.py` rebuilds the cut-out byte for byte from its authors' weights |
| `app/datadir.py`, `gui/model_download.py` | Where the app keeps its data (QtCore's `AppDataLocation`, as the window names it); the dialog that downloads a model, in a thread, with progress, Cancel and Try Again |
| `core/regions.py`, `texture.py`, `tones.py`, `marks.py` | Regions, brush rule, line-art regions; edge vote; face tones and marks |
| `core/straight.py` | Edges: Straight: the regions made facets (each boundary between two junctions simplified by Douglas-Peucker with the junctions fixed, the regions filled again inside the straight outlines by `redraw.scaled_regions`, the brush rule applied again), a stage between the regions and the painter's edits; and the facts of such a page (its sides, its masking tape) |
| `core/mosaic.py` | Edges: Mosaic: the page's regions (made with the tile as the brush) are the edges; a direction field from their distance turns the tiles, and Lloyd's algorithm under the Chebyshev metric in each tile's turned frame lays them one size, finer in faces (a Numba kernel assigns the cells); each tile is a region with the legend color nearest the picture there |
| `core/strokes.py` | The painter's detail strokes ("more", "simpler" or "erase"; and, with Leave blank, "keep" and "blank", which move the cut-out instead, `cut_with_strokes`), kept in the picture's frame (points as shares of its width and height, the brush as a share of its long edge), each drawn into its own box at any page size; applied in order to the app's own weights and to a smoothing level, each by the stroke's own strength (steps of 2 for the weights, a quarter or a half of the vote's reach for the smoothing), clamped to their ranges at every stroke, the eraser putting back the app's |
| `core/edits.py` | The painter's region edits (recolor, merge, split along a 4-connected line, the parts colored from the picture and each checked for area and brush reach), each naming its regions by points in the picture's frame, never by id; made in order on a page's regions after the regions stage (which keeps its cache key without them), each coming back with its outcome (made, or why not) and, if made, its footprint: the pixels it changed as they were when it was made (a box and a mask), for the eraser. `split_preview` runs the same split on a copy of a page's map (its regions' boxes found once a page, `region_boxes`), so the parts shown while a line is drawn are the parts replay makes there; a recolor takes the palette color within the color margin or adds its own, and a region joins the regions of its color it touches, never across printed ink |
| `core/framing.py` | The picture's framing: mirrored, quarter turns clockwise, straightened (Lanczos, cut to the largest rectangle of the turned picture's shape inside it, so no corner is blank) and cropped (shares rounded to whole pixels); mirroring, turns and crops move pixels exactly. A setting of the document, in its generation key; the document keeps one framed array per framing for the stage cache. Points go between the picture's frame and the framed one both ways; the pipeline gets the strokes and edits in the framed frame (an edit with a point outside it isn't made: "outside the frame"), while the document and projects keep them as painted. The EXIF orientation tag's eight values as framings |
| `core/boundaries.py`, `labels.py`, `render.py` | One line per boundary; number placement; page rendering |
| `core/painting.py`, `legend.py`, `color_names.py`, `redraw.py`, `export.py`, `svg.py`, `swatches.py` | Painted versions and the lines version; legend and its color names; print-size redraw; PNG and PDF; SVG, translated from the PDF writer's own content streams (its operators, glyph outlines from the font's `glyf` table, regions' shapes by color); palette files |
| `core/tiling.py` | A page larger than the printer's sheet as a PDF of overlapping sheets: the fewest, centered on the page; the page drawn once as a form XObject that each sheet clips to its window; numbers a window's edge crosses drawn again in the margin so they print whole; an assembly map, names, overlap marks and a measuring bar |
| `core/kernels.py`, `parallel.py` | Numba-compiled pixel loops; the shared thread pool |
| `api.py` | The public Python API (provisional through 2.x, `__all__`): `open_picture`, `open_project`, `settings` (base < preset < paper < values, a preset-owned value making the difficulty Custom), `read_settings`/`settings_text` (settings files), `framed`, `make_page` (at the export size, as vectors), `Page` (regions, colors, paper, printed size, difficulty, hard parts, hours, warnings), `save_pdf`, `save_png`, `save_svg`, `save_palette`, `save_project`; errors under `TessellatumError`, each with a code |
| `cli.py` | The command line, `tessellatum-cli` (and `tessellatum COMMAND`): argparse, the API imported only once the arguments are read (`--help` loads neither the pipeline nor Qt); `settings` prints the settings the arguments layer as a settings file, or lists every setting, choice, paper and preset from the registry; human messages on stderr, data on stdout as UTF-8 bytes; exit codes 0, 1, 2, 130; the help kept as written in `tests/cli_help/` |
| `convert.py` | `tessellatum-cli convert`, in two passes: first the inputs (files, projects, folders, patterns expanded on every system, each once), each level's settings and every output's name, with a wrong command line or two inputs naming one file found before any page is made; then each input opened, framed (the camera's turn, then the flags, or a project's own framing) and made once per level, its files written through the API, a file that exists skipped. Each file reported as it is done, on stderr and as a JSON Lines record (schema 1) on stdout; a failure reported and the run going on |
| `app/exporting.py` | The one export path: the legend's recipes and printed facts, palette names, export warnings as data, atomic PDF, PNG and palette writes; the window's Export and the API both call it |
| `app/snapshot.py`, `app/document.py` | `DocumentSettings`, every setting as one immutable value; `Document`, the picture, its settings and the page made of them |
| `app/presets.py` | `PresetStore`: presets of one's own, the difficulty's settings by name, in a versioned JSON file in the preferences folder; a file that can't be read is left out with a warning and kept aside |
| `app/history.py` | `History`: undo and redo on a `QUndoStack`, each change keeping the settings (or the picture) before and after it whole; the edits made in one go and a slider's drag are one step; the clean state for saving |
| `app/jobs.py` | `JobManager` and `Job`: every background step, its identity, and the checks on its result |
| `app/project.py` | Project files: a zip of a manifest (format version, settings by registry name, paints, detail strokes, region edits, the picture's framing, export options, the picture's name, size and SHA-256), the picture's original bytes and a thumbnail; atomic save (temporary file beside it, read back, `os.replace`); reading in memory with member names, sizes, JSON and the picture all checked; migration of older versions and a clear refusal of newer ones |
| `app/recovery.py` | Recovery: a session per window, locked with a `QLockFile` while it runs; its unsaved work written atomically as a project plus a small JSON note to the app's data folder; snapshots of sessions whose lock is free (the process gone) offered at the start, then discarded or pruned (age, count) |
| `app/results.py` | `ResultCache`: the pages made (and their print layouts), by the picture's content hash, the settings' generation key and the pipeline's version, within a memory budget measured from their buffers; the page shown and its undo and redo neighbors protected |
| `gui/actions.py` | Every command as one `QAction`: text, icon, shortcut, menu |
| `gui/main_window.py`, `workspace.py` | The window: toolbar, activity bar, sidebar, canvas and inspector in a splitter; over the canvas, the views' bar and the tools bar (Frame, Brush, Regions: the tools that change the page, room for more); focus mode, reflow, the layout kept between runs. The window builds and lays out the widgets; its work is in five controllers (pages, files, export, brushes, edits), plain classes that read it as their host and ask it for the dialogs, which tests answer in its place |
| `gui/brush_controller.py` | The detail brush and Keep and Blank, for the window: the brush on and its size, the strokes painted on the page and kept on the picture, the detail areas shown, the brush commands' states; the window lays out the brush's button and island |
| `gui/edit_controller.py` | The region tools and the palette's edits, for the window: recoloring, merging and splitting regions, a color changed or merged everywhere, painting over regions, the edits' marks and list, the page without its edits, the edit commands' states; the window lays out their menus and island |
| `gui/overlays.py` | The images drawn over the page in the canvas: a mask highlighted, the analysis's diagnostics, the numbers' leader lines |
| `gui/page_controller.py` | The pages made, for the window: a page started and cancelled and what each job comes to, whether the page shown is the one the settings make (its freshness), the page redrawn or made again by itself after a change, the pages kept for undo and redo, the notices and why a page went wrong, the page facts and the analysis |
| `gui/file_controller.py` | The document's life, for the window: a picture opened from a file, an example, a paste or a drop; projects opened, saved and closed; the unsaved work asked about; crash recovery's snapshots and restore; the recent projects and pictures; the window's title; the subject model's download. The file dialogs and the questions are asked through the window, which tests answer in its place |
| `gui/export_controller.py` | The export, for the window: the dialog's state, writing the page or the palette in the background, the preview's page laid out to print (for the export and the zoom), the legend's recipes. It reads the window through `ExportHost`, so its tests stand a fake in for the window |
| `gui/palette_inspector.py`, `core/measures.py` | The palette inspector: the legend's colors in a list or grid, sorted without renumbering, found by number or name, copied; the coverage per color, measured off the GUI thread by an inspection job from the region map (`measures.color_coverage`: pixels and regions per color, summing to the painted area); the color picked highlighted in the canvas's annotation layer. `core/measures.py` depends on NumPy and OpenCV alone, so the benchmark loads it by its path (as it loads `print_size.py`): the slivers, corners' tips, undersized and unnumbered regions and the numbers' sizes the benchmark scores are the functions the Analysis page shows, one implementation |
| `gui/analysis.py` | The Analysis page of the sidebar (`ControlsPanel.add_page`, a page that isn't settings): `measures.measure_page` run by an analysis job while the page is open, once a page; its measures, its issues (regions to pick, through the region inspector), and overlays drawn in the canvas's diagnostics layer, off until asked for |
| `gui/brush_island.py` | The detail brush's tools over the canvas while it is on: the three brushes as buttons on the Edit menu's own commands, a size slider on a log scale with a dot as large as the brush, Clear and Done, and below them the brush's two strengths (0 to 3 steps for the regions and for the smoothing, named for the brush on); it floats over the top of the canvas, following its geometry, and shows the brushes by their icons alone where their names don't fit |
| `gui/regions_island.py` | The region tools over the canvas while one is on (its base, `FloatingIsland`, shared with the brush's island): Recolor, Merge, Split and Eraser as buttons on the Edit menu's own commands, the color Recolor paints with (a swatch button whose menu the window fills as it opens), Clear and Done. Where the canvas is narrow, the island folds as the brush's does (the tools by their icons, then Clear, Done and the color too), and then puts the color, Clear and Done on a second row. The canvas hands a tool the left button's press, moves and release in shares of the page (`set_region_tool`); a Recolor drag samples the region map along each move, so no region it crosses is skipped, tints those it has crossed in the color painted, and on release adds one recolor per region, anchored at its pixel farthest from its edges, as one step to undo; a Merge drag finds the regions its first touches free of printed ink once, as it starts, outlines the one under the pointer if it is one of them (a forbidding cursor over any other), and merges into it on release. An edit made shows at once, before its page is made: what it changes on the page shown (regions tinted in their new color, a split's line) is drawn into one overlay, added to by the edits after it, and taken away when the page made with them is shown or the edits change otherwise (undo, remove, clear). The Eraser is a brush on the canvas, as the detail brush's: its stroke, rasterized at the region map's size, takes away every edit whose footprint it touches (an edit not made, or newer than the page shown, by its point or line), one step to undo. Show Edits draws, while the island is up, each made edit's footprint (outlined, lightly tinted) and a dashed ring at each edit not made, whose reason the canvas's resting-pointer tip gives (`mark_text`, as `level_text` gives the detail under the brush) |
| `gui/region_inspector.py` | The region inspector, under the palette: a click maps the canvas's page point to the region map's pixel (any view, since every view is laid over the page's pixels); the region's measures on paper from `measures.region_stats` (every region's area and box, in one pass, measured with the coverage by the inspection job) and `widest_brush_px` (a distance transform of the region's box alone); its number from the page's labels; the region outlined over its box alone, so a pick builds no page-sized image. A pick is kept across a page whose region map is equal, else dropped |
| `gui/region_edits.py` | The region edits under the region inspector (and Split, the canvas's line tool: a line dragged in the interaction layer, 4-connected once rasterized, handed over in shares of the page, Esc dropping it): each edit's row (what it asked, and on the page shown whether it was made, its color now, or why not), Remove (Delete) and Clear All; the row pointed at outlines its region on the canvas. Edit > Regions' Recolor and Merge menus open over the region picked, filled by the window as they open: the legend's colors and a color of one's own (or the paints the legend lacks, with the paints alone), and the regions the one picked touches free of printed ink (`edits.touching`), most shared edge first, the one hovered outlined. An edit is anchored at its region's pixel farthest from its edges (`edits.anchor`), the region picked again there on the page it asks for |
| `gui/fields.py` | The fields a setting is edited in, built from its registry entry: slider and exact entry (locale numbers, inline range errors, keyboard steps), millimetres or inches with the value kept in millimetres, the changed-value marker and its reset, the reason it is off, drag start and end for undo; the segmented control for two to four choices |
| `gui/status.py`, `notifications.py` | The status bar (state, progress, the page's figures, the zoom); the notifications over the page and the diagnostics log, which records each job as it ends and the app's own warnings and errors from any thread |
| `gui/preferences.py` | `Preferences` (global, in the window's `QSettings` under `preferences/`, outside the document and its undo) and the Preferences dialog; the interface scale is applied by `main` through `QT_SCALE_FACTOR` before the application exists |
| `gui/welcome.py` | The welcome page shown in the canvas while no picture is open: open buttons, the bundled examples (`resources/examples/`, each credited in its `README.md`), the recent projects and pictures (missing ones greyed, with Remove); the window takes drops and pastes itself (`_handed_over`: local file URLs, image data, a path pasted as text) |
| `gui/accessibility.py`, `gui/vision.py` | What Qt doesn't do on its own for the keyboard and screen readers: a control focused inside a scroll area is scrolled into view (on `QApplication.focusChanged`, however the focus came), the scroll areas around controls are no Tab stop, and the parts Qt makes (overflow and clear buttons) get names. The color-vision simulation: a 3×3 matrix on linear RGB per deficiency, applied by the canvas to the pixels it shows after scaling (part of the key of what it shows), never to the page's images |
| `gui/i18n.py`, `packaging/update_translations.py` | Localization: `translate` (Qt's, with a context per module) returns a string whose `format` writes numbers in the locale's format; `term` translates the core's words under the context `settings`; `install` loads the system language's `.qm` and Qt's own; a pseudo-locale for testing. `fields.ChoiceCombo` and the segmented control show a choice translated and give the code its value. The tool collects every `translate`/`QT_TRANSLATE_NOOP` from the source and the registry's and commands' words from the data into `.ts` files, and compiles them |
| `gui/shortcuts.py` | The keyboard reference (Help > Keyboard Shortcuts, and the Preferences' Shortcuts page): built from the window's `QAction`s, each with its menu (the action's `menu` property), in the platform's notation, plus the keys that work in one widget; searched in shown and portable notation. A widget that uses Esc itself (a field, the settings search, the palette, the region list) accepts its `ShortcutOverride`, so Cancel's Esc doesn't take it while a page is made |
| `gui/search.py` | Settings search: the registry's entries ranked against what is typed (label, aliases, tooltip, section), and the field and results at the top of the sidebar; the panel's `reveal` shows a setting where it lives |
| `gui/export_dialog.py` | The export dialog: the export's options beside a thumbnail and a summary of the file, non-blocking warnings, and the choice between the page made again and the page as previewed when the preview is out of date |
| `gui/controls_panel.py`, `preview_widget.py`, `paints_dialog.py` | The settings sidebar (a page per category, laid out by the registry's sections and levels: the advanced settings in one folded group per page; a reset per section), the canvas (the views, the original mapped onto the page's pixels; zoom and pan; the rulers, grid and sheet bounds; the
scene in layers: artwork, guides, annotation, diagnostics, interaction, each drawn over the ones below so a highlight
never draws the page again, and none of them but the artwork from the page's own data, which exports never read; the detail brush, whose stroke is drawn in the interaction layer as it is painted and handed over in shares of the page, so the window adds it to the document's settings as one undoable edit, and whose strokes and the page's detail areas are tinted in the annotation layer), the comparison (a second canvas side by side, sharing the first's images and following its zoom and scroll, or a view drawn over the page clipped to one side of a divider; the previous version looked up with `ResultCache.peek`, which counts no hit and reorders nothing), the paints' list (swatches, a color picker, sample kits) |

## Data model

- **Settings:** three frozen dataclasses, `DifficultyParams` (how granular), `PageStyle` (how lines and numbers print)
  and `Handling` (what is done with line art, faces and text). Being hashable, they key the stage cache, and the GUI
  compares them to decide whether an export can reuse the preview.
- **Result:** `GeneratedPage`, holding the page and legend images plus three descriptions of how the page was made:
  `PageModel` (region map, colors, ink, strokes and numbers, to redraw it at print size), `PageDrawing` (its geometry,
  for the vector PDF) and `Painting` (which paint goes where, for the painted versions).

- **Document.** `DocumentSettings` holds every setting the panel shows (the preset, each slider's value, tone,
  paper, medium, legend, paints, switches, export options) as one frozen, comparable value, and works out the three
  pipeline objects from it. The panel announces each edit as a new snapshot; the window's `Document` keeps it with a
  revision count, the picture (with a content hash worked out off the GUI thread) and the page made of it, with the
  settings it was made with, so it knows whether the page is still what the settings would make: the legend and the
  export options don't count, as changing them doesn't make the page again.
- **Settings registry.** `core/settings.py` describes every setting once, Qt-free: the 42 sliders (`Setting`: the
  field it sets, range, step, unit; six of them the page facts' assumptions, `page_facts.FactsSettings`, which change
  nothing about the page) and the 19 choices (`Choice`: the difficulty, paper, Coloring on, the look, its colors and
  Subject in color, Colors from, paints, Always use, mixing, tone, legend, the page facts on the legend, Fewest paints,
  background, the edges and the three handling switches), each with its category and section, level
  (intent, precise, advanced), unit kind, aliases for search, update policy (`update_policy`: the legend, the page facts' settings and their place on
  the legend apply at once; the page's style but for its paper, the lines, numbers and tone, a moment after the last change, as the stage
  cache keeps the regions and only the drawing runs again; the rest with Generate, or a second after the last change
  if Preferences > Generate automatically says so: always, or while the picture's last page made afresh took under
  2 s, timed from its job), an enablement predicate over the document's choices that returns the reason to show, and its
  persistence key (unchanged from earlier versions). Validation (`check`) refuses a value with a reason and never
  clamps. Tests check that every field of `DifficultyParams`, `PageStyle`, `Handling` and `FactsSettings` is covered once (two
  internal fields named as such), that the presets' values match `difficulty.py`, that every entry has a control in
  the panel, and that a settings file written by earlier versions loads.
- **Commands.** `gui/actions.py` defines each command once; the window builds the menu bar from it, the panel's
  buttons trigger the same `QAction`s, and each action is enabled with its button.

## Runtime

- **Jobs.** The UI thread never runs the pipeline. Every slow step is a `Job` run by the window's `JobManager`
  (`app/jobs.py`) on a thread of its own: the preview (with its three versions), the preview laid out at print size
  (for the zoom and the export), a page made afresh to export, writing the file (the PDF, the PNG drawn in pixels with
  QtPdf, a palette; not cancellable), the legend's recipes, and the page shown made without its region edits (for
  Page Without Edits, kept with the results). A job records the document's revision, picture and
  settings when it starts; its task gets a progress callback and a cancel flag and never touches a widget. Its outcome
  comes back through a queued signal and is checked on the GUI thread: it is delivered only if the job is still the
  newest of its kind, wasn't cancelled, and is of the picture the document still holds (plus the job's own check,
  such as "the print layout is of the preview still shown"). A result made while a setting changed is delivered with
  the settings it was made with, so the document knows it is out of date. One job of each kind runs at a time: a new
  one cancels the last and starts when it has stopped, so two jobs never compute the same stage side by side.
  A task's progress callback (`jobs.Progress`) also takes the pipeline's stages (`progress.stage(event)`, passed to
  `generate`'s `stage_callback`): the manager passes them on for the current job (the status bar says "Choosing the
  colors… 42%"), and the job keeps the ones done, with their times and whether they were kept, for the diagnostics.
  A job asked to stop records when, so the log says how long it took. Failures keep their traceback and exception
  class; `app/errors.py` says them in words that say what to try (memory: a smaller paper, an easier difficulty, a
  lower resolution; a file: open elsewhere, a full disk, a missing folder). Closing the window cancels every job without waiting; the threads aren't children of
  the window, and the application waits for them, bounded, when it quits. Tests drive the manager with tasks they
  hold and release (`tests/test_jobs.py`).
- **Other threads.** A warm-up thread compiles the kernels at start-up (a failure is logged); a shared thread pool
  runs row stripes and per-region work in parallel, which is effective because OpenCV, NumPy and every Numba kernel
  release the GIL.
- **Cancellation.** Cooperative: the pipeline polls a cancel flag between stages, inside the long ones (a cancellable
  stage is given the check, never part of its key) and between numbers.
- **Caching.** A per-image stage cache (a weak reference to the image, LRU, 9 entries per page kept, 2 pages by
  default, set in Preferences) keeps resizes, detections, palettes and the region stage's output. A page is made in
  stages (`core/stages.py`), which `_make_page` runs in order: what is found on the picture, its colors, its regions
  and edits, the drawing. Each result's key is derived from the keys of the results it was made of, the values it was
  given and the settings fields its stage declares, and the step is given a guarded copy of the settings that raises
  on any other field, so no key can leave out what its result depends on; none is written by hand
  (`tests/test_stages.py`). The regions are made of the picture in its look, its palette, the ink, the detail, the
  faces, the text and the subject kept, and of nothing the style says but the paper, so a change to the lines or
  numbers draws the page again from the regions kept (on line art, the regions merged for want of room
  for a number are merged again, after the cache). Their arrays are read-only, so nothing downstream can change a kept
  result; generation is deterministic, which the keys rely on, and tests check a page drawn from kept regions against
  one drawn from scratch, pixel for pixel (`tests/test_stage_cache.py`).
- **Result cache.** Whole pages are kept as well, in `app/results.py`, under a key of three parts: the picture's
  content hash, so the same pixels find their pages however they were opened; the settings' generation key, the
  pipeline's own settings objects, so the legend's detail and the export options are left out and equal settings
  however reached share a key; and the pipeline's version, the app's plus a hash of the model files. Generation is
  deterministic, so a key always stands for one page. Each entry is measured from its arrays and images. Least
  recently used entries go first once over the budget (Automatic: a quarter of RAM, at most 2 GB), except the page
  shown and the pages its undo and redo go to, which are protected. A page put in is made read-only, since everyone
  who shows, exports or restores it shares it. The window looks a key up on every change to the settings and on every
  undo or redo: a hit is shown without a job (about 0.1 s), and a miss for a state that had a page is made again in the
  background. The history keeps settings and pictures, never pages (`tests/test_results.py`).
- **Progress.** Each stage reports its measured share of the work, so the progress bar is real; with a
  `stage_callback`, the pipeline also announces each stage by name as it starts and ends (`StageEvent`), with how
  long it took and whether the stage cache had it.

## Theme

`gui/theme/` gives the interface its look, separately from what it shows:

- **Tokens** (`tokens.py`): every color, size and duration, as a light and a dark set of the same names (surfaces,
  text, borders, the Viridian accent, states, status colors), plus the font and its weights, spacing, radii, icon sizes and
  motion durations. `CONTRAST_PAIRS` lists every text/surface and boundary/surface pairing the interface draws, and
  a test checks each against WCAG AA (4.5:1 for text, 3:1 for boundaries) in both schemes.
- **Style** (`style.py`): a `QPalette` and one application stylesheet built from the tokens, on Qt's Fusion style
  on every platform; native file and color dialogs and window frames stay the system's. Widgets carry object names
  and roles (`sectionHeader`, `role="hint"`, `primary`), never colors: a widget's own stylesheet would freeze its
  colors through a theme switch.
- **ThemeManager** (`__init__.py`): follows `QStyleHints.colorScheme` live, or the user's Light/Dark choice (kept in
  `QSettings` under `appearance/theme`), and re-applies the palette and stylesheet on every change. It also reads
  the system's reduced-motion setting (Windows, macOS, GNOME), with an override, so animations can be skipped.
- **Icons** (`icons.py`): Lucide SVGs recolored from `currentColor` to a token's color per state (normal, selected,
  disabled), cached per size and pixel ratio; stylesheet arrows are recolored copies in a temporary folder.

The page, its versions and its legend are never themed: the canvas shows their own pixels.

## Packaging

`pyproject.toml` declares the package and its dependencies (PySide6 6.11.2 or newer, OpenCV 5, NumPy 2, Pillow,
Numba, ONNX Runtime), each from the oldest release the suite passes with.
PyInstaller builds a standalone "onedir" app from `packaging/tessellatum.spec`, bundling the models, the font and
the icons (the self-test checks the last two are there, and the app's icons). The app's icons are rendered from the
logo's two SVG masters by `packaging/icons/make_icons.py` (the masters themselves by `make_logo.py`, from the
geometry and colors in it): the 16 to 24 px sizes from the simplified master, the larger from the full one, each size
drawn for itself in the Windows `.ico`, the macOS `.icns` and the window icon. A test checks the committed icons are
what the masters render. The release
workflow builds it on GitHub Actions for every version tag (see [Development](Development)).
