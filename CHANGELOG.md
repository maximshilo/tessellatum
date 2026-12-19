# Changelog

All notable changes to Tessellatum are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).
Each release's notes on GitHub are its section below.

## [2.0.120] - 2026-12-19

### Added
- The benchmark takes `--make` (Paint by numbers, Stained glass, Faux stained glass, Punch needle) and scores every page by
  the share of its regions a glazier couldn't cut (`uncuttable_fraction`, `uncuttable_pieces`), so a glass page is judged
  against the paint page of the same picture. Its quality goals for glass and punch needle are in
  `benchmarks/QUALITY_BENCHMARKS.md`, with the measured results (22 images, 66 cases per make): of 1,025 pieces of glass 1
  can't be cut, against 3,025 of 47,713 on paint pages; no region under the smallest; paint pages unchanged pixel for
  pixel. The price, named there: about 4 more ΔE00 than a paint page, and the face features of three small faces.

### Fixed
- `core/measures.py` takes no part of the package again (the stained-glass analysis imported `glass`), so the benchmark can
  load it beside any version; `measure_page` takes a function that finds the pieces that can't be cut.

## [2.0.119] - 2026-12-19

### Added
- Punch needle, a fourth Make: today's page at the size of a loop. The brush is at least the **Loop size** (10 mm by
  default, from 3 to 16; the smallest region is two loops by two) and no region is smaller in a face or the subject.
  The pattern is **printed mirrored**, as a punch needle is worked from the back: the PDF, PNG, SVG and the tiled sheets
  flip its lines, marks and the places of its numbers (a number still reads left to right), while the screen and the
  color guide show the front. The legend and the Analysis page say so, and count the **yarn**: the loops, each one's
  yarn (twice the loop's height and a step along the row), the **Stitch spacing** (2 mm) and **Yarn to spare** (20 %)
  set under Document > Advanced > Page facts, each color's beside its swatch. Line art is made to paint by numbers, as
  with glass. The API's page tells the yarn (`page.yarn()`).

## [2.0.118] - 2026-12-19

### Added
- Stained glass in every state a page meets. The Analysis page lists **Pieces that can't be cut** (a merge or recolor
  can leave a piece with a deep inside curve or a ring; the edit is kept, and the piece is counted so a Split can cut
  it). A look, Straight edges, a region edit, Leave blank, a tiled PDF, an SVG, a PNG and a saved project all go with
  a pattern, tested together. The API's page tells a pattern's facts (`page.glass()`).

### Fixed
- Stained glass with the background left blank: on the broad brush of glass (up to 25 mm) the smoothing carried the
  subject's pieces past its cut-out edge (a quarter of the page at 16 mm). The pieces now keep to the subject.

## [2.0.117] - 2026-12-19

### Added
- The legend and the facts of a stained glass pattern. Each swatch of the legend carries its glass's letter (A, B ... AA)
  in place of a number, the palette inspector, the region inspector and the edit menus call a color by it, and Find a
  color finds it. With Page facts on the legend, it says what a piece's number means (12B: the twelfth piece, cut from
  glass B), the pieces and glasses, the glass to buy (the pieces' area and Glass to spare more for the cuts, 20 %) and
  the lead, and each glass's area to buy beside its swatch. The Analysis page lists the same (Pieces, Glass to buy,
  Lead) in place of the painting time and the paint, which a pattern has none of. Glass to spare is a setting in
  Document > Advanced > Page facts. A page of Paint by numbers is unchanged.

## [2.0.116] - 2026-12-19

### Added
- The color guide of a stained glass pattern: its Completed version shows each piece in its glass with the finished
  lead drawn over it (Finished lead, 4 mm, in Lines and numbers, in the lead's dark gray), as the panel will look, on
  screen, in the PNG and in the PDF, tiled over sheets too. Values shows the same panel in grays.

### Changed
- A pattern's lines run unbroken under the marks a face prints: a painted page lets its ink end a line, but a
  glazier's cut doesn't end there.

## [2.0.115] - 2026-12-19

### Added
- The pattern of a page made as Stained glass or Faux stained glass: its lines print at the width of the lead
  (Pattern line, 1.6 mm, in Lines and numbers; Line width stands aside, saying why), and on Stained glass each piece
  is numbered by its place on the page, reading like a book, with its glass's letter beside it ("12B": the twelfth
  piece, cut from glass B), so that the pieces and the sheets of glass are found by one mark. A piece keeps its
  number on the page drawn larger, in an export and in the tiled sheets. A page of Paint by numbers is unchanged.

## [2.0.114] - 2026-12-19

### Added
- Make, the first choice on the Generation page: Paint by numbers (the page as always), Stained glass, and Faux stained
  glass. A page of Stained glass is held to what a glazier can cut: no piece narrower than the Narrowest piece or
  smaller than the Smallest piece (the brush and the smallest region are at least those, and no piece is smaller in
  a face or the subject), and every piece with an inside curve deeper than Deepest inside curve of its opening, or
  with a ring round another piece, is cut in two by a straight line across it, a stage of its own. On the 17
  photographs and paintings of the benchmark, at Beginner on A3, 13 % of the pieces can't be cut as the regions make
  them and 0.2 % after, at 18 % more pieces and 0.1 s. Faux stained glass makes the page as Paint by numbers does, for painting on a pane. Line art
  is made to paint by numbers, and says so. Project format 9 (an older project opens as Paint by numbers).

## [2.0.113] - 2026-12-18

### Added
- The wiki's Quality and Performance page scores Edges: Straight against Smooth on the benchmark and holdout images,
  with its cost and where it shows (faces at Beginner).

## [2.0.112] - 2026-12-18

### Fixed
- A page of Edges: Straight no longer keeps regions smaller than the smallest region: straightening cuts a region's
  corners, which left some below the size the page promises (the lion at Medium: its smallest was under the Smooth
  page's). They are merged into a neighbor as the region stage merges them, by the same weights (more room for the
  faces and subject), and the sides left are still straight.

## [2.0.111] - 2026-12-18

### Added
- The wiki's gallery shows a page in straight edges (the lion at Beginner); `docs/make_assets.py` makes it with the
  gallery's other strips.

## [2.0.110] - 2026-12-18

### Changed
- **Straightness** runs from 1 to 8 mm and is 3 by default (it was 1 to 15 and 5): measured on the lion, the portrait
  and the roses, past about 3 mm a boundary between two junctions is already one side, so more changed almost nothing.
- The Straight sides row counts a side where a page's line leaves its straight run by more than 2 pixels (it counted
  the rounded corners of the lines too, nearly twice as many) and gives the middle side's length instead of how many are
  short: on a busy page nearly every side is short, which told nothing.

## [2.0.109] - 2026-12-18

### Added
- Edges: Straight is tested with everything it meets: a blank background (the cut-out's edge stays as cut), a look,
  the detail brush, a page drawn larger and printed on sheets, and line art (its notice).
- The benchmark takes `--edges Straight` and `--straightness` for a page of facets, scored as any page is.

## [2.0.108] - 2026-12-18

### Added
- A page of Edges: Straight lists its **Straight sides** (how many its boundaries make, and how many are under 15 mm,
  fiddly to mask with tape) and, on paper, the **Masking tape** along every boundary once, with the page facts on the
  Analysis page.

## [2.0.107] - 2026-12-18

### Added
- **Edges: Straight.** A new choice on the Generation page, in a Shape section beside Detail: Smooth, as every page
  has been, or Straight, where every boundary between two regions is a few straight sides, so the regions are facets
  to mask with tape or paint with crisp corners, like cut paper. Straightness sets how far a side may stray from the
  boundary it replaces (1 to 15 mm on the printed page, 5 by default). Each boundary is simplified on its own, with
  the junctions held, so two neighbors keep sharing one line; the regions are filled again inside the straight sides
  and the brush's rule holds again, so no part of a facet is narrower than the brush. A cartoon's lines are its own and
  stay, and the page says so; a boundary beside a blank background or ink is left as it is. Edits are made on the
  facets. Smooth pages are exactly the pages they were. It works from the command line (`--set edges=Straight`) and the
  API; projects keep it (project format 8; a project saved before it opens as Smooth).

## [2.0.106] - 2026-12-14

### Fixed
- The wiki's Architecture page said the core never imports Qt; it does where a PNG is drawn (`export.py` renders the
  page's PDF with QtPdf, loaded when it's called). The page now says so, and names the test that keeps the layers
  apart.

## [2.0.105] - 2026-12-14

### Added
- A test that keeps the package's layers apart, as the Architecture page draws them: the core imports neither the
  application layer nor the GUI, and the application layer doesn't import the GUI, not even inside a function. It
  also checks that the imports run as the modules load form no cycle, so each cycle the package has stays broken by an
  import inside a function.

## [2.0.104] - 2026-12-14

### Fixed
- A number could land a pixel higher or lower from one run to the next on the very same page (on Times Square at
  Medium, made at 2,400 px). Where two places for its box are as roomy as each other, the precise distance transform
  that measures their room can differ in its last bit between calls; those distances are now squared and rounded
  before they are compared, as they already were for a leader's end, so the first place in reading order wins every
  time.

## [2.0.103] - 2026-12-14

### Changed
- The wiki's Quality and performance page has its numbers measured afresh: 0.1.17 against 2.0.101 in one session on
  an idle machine, on the 22 benchmark images and the 10 holdout images apart (at Max, the setting both share, 395 → 20
  target misses on the benchmark images and 188 → 39 on the holdout), with what carries over to pictures nothing was
  tuned on and what doesn't; the preview times over all 32 images (median 0.9 s at Beginner to 4.8 s at Realistic).
  The page also describes `--holdout` and `--stability`. The README and the wiki's home page say a preview takes
  about 1–5 s.

## [2.0.102] - 2026-12-14

### Added
- The wiki's Design decisions page: why Tessellatum works the way it does (models find what matters and rules build
  the page, limits set in millimeters at print size, everything on your computer, every change measured, edits kept
  as places), and the ideas it tried and left out, each with the evidence behind it. Linked from the wiki's home
  page and sidebar.

## [2.0.101] - 2026-12-14

### Added
- A holdout set: ten more images in `tests/sample_images/holdout/` (a group portrait, a cat, a sea cliff, townhouses,
  a still life in low light, a Van Gogh, snowy slopes, a 1938 lettered poster, a bold-line cartoon and a hand-colored
  comics page), each CC0 or public domain, annotated like the others. No tuning looks at their pages:
  `bench.py run --holdout` adds them to a change's last run, and the verdict judges them apart from the 22 tuned
  images, so a gain that shows only on the tuned images reads as fitted to them.
- Each case records the set its image is in; results from before it count as one set. Two images of the same name
  are refused, since they would share their cases.
- `make_subject_masks.py --images` makes the subject masks for another folder of images.

## [2.0.100] - 2026-12-14

### Changed
- The window's longest functions are split by part, their lines moved as they were: the settings panel's
  construction (353 lines) into a builder for each section and one that connects its controls, and its layout's
  scroll areas and footer; the Preferences dialog's into one per page; the canvas's into its scene and its tools; the
  palette inspector's color pane; the frame dialog's layout and connections; the main window's tools bar and what the
  document's changes connect to. 12 functions are over 100 lines now, down from 20, all in the pipeline.
- Each import made inside a function to break a cycle says so (`cli` and `convert`, `main` and `selftest`); the
  theme's stylesheet imports its icons' module rather than the package, which imports it.

## [2.0.99] - 2026-12-14

### Changed
- The wiki's Development page lists the dependency traps the project has found: what OpenCV 5 dropped, its ONNX engine
  that runs OpenCV's own, ONNX Runtime's memory arena and its arithmetic that differs between systems, a model card's
  preprocessing, the precise distance transform's last bit, numba's per-file cache, PDFium's cell limit, QtPdf's
  clipped render, Qt's offscreen fonts and what `git archive` leaves out. Each is the symptom and the rule the code
  follows.
- `MODELS.md` says how a model is replaced: in the source, or the downloaded one.

## [2.0.98] - 2026-12-14

### Added
- A benchmark smoke test in CI: the **benchmark** workflow makes the cat's face and the bold-line girl at Medium on
  Linux, for every pull request that touches the pipeline, and checks every judged quality metric against the numbers
  committed in `benchmarks/smoke.json`, each within three times its measured noise. It also makes a Leave blank page
  from the checkout and from the same commit as a git ref, which must be the same page: the check that would have
  caught a ref's runs lacking the cut-out model before 2.0.84. `benchmarks/smoke.py` checks, compares and records the
  numbers, which are the Linux runner's own: a photograph's page differs a little on Windows, its Leave blank page
  more (the cut-out's ONNX Runtime arithmetic). No page changes.

## [2.0.97] - 2026-12-14

### Added
- The benchmark measures how steady a page is: `bench.py run --stability` also makes a page from seven small changes to
  the picture (L* ±2 and ±5, a JPEG re-encode at quality 85, a 1 px shift, a 0.97 scale) and scores how far each is from
  the case's page: where the region boundaries lie (boundary F1, through the shift and the scale), how many regions
  there are, and which legend colors are kept. It informs only, with no tolerance or target.
  Its baseline, on the 22 benchmark images at Medium: bold-line cartoons keep 97-98% of their boundaries and most of
  their colors; a photograph's page, at the median, 64% of its boundaries and half its legend's colors, whichever of
  the changes is made. No page changes.

## [2.0.96] - 2026-12-14

### Changed
- A new setting asks for fewer files. The Python API's names for the choices and the choices and switches a project
  keeps are read from the one list of them (`snapshot.CHOICE_FIELDS`) rather than listed again, and the panel's
  switches start from the registry's defaults, so a new switch needs nothing in the interface. Measured on throwaway
  settings: a number touches three source files and a switch four, with the version (a switch touched seven before).
  A project lists its choices in the registry's order; projects read as before, old and new.
- The Development page of the wiki says what a new setting, pipeline stage or edit kind needs, step by step, with the
  test that notices each step missing, and how the window's controllers fit.

## [2.0.95] - 2026-12-14

### Changed
- Making pages moves out of the main window into a controller of its own (`gui/page_controller.py`): starting a page
  and cancelling it, what each job comes to, whether the page shown is the one the settings make, the page redrawn or
  made again by itself after a change, the pages kept for undo and redo, the notices, the page facts and the analysis.
  The window's own setup is split into the canvas and the panels around it. With the export, the brushes, the edits
  and the files, five controllers now hold the window's work, and the window builds and lays out what they use: it
  goes from 4,670 lines and 305 methods before this work began to 1,586 and 98. Nothing a page does or says changes.

## [2.0.94] - 2026-12-14

### Changed
- Opening, saving and closing the document move out of the main window into a controller of their own
  (`gui/file_controller.py`): a picture opened from a file, an example, a paste or a drop, projects opened and saved,
  the unsaved work asked about, crash recovery, the recent projects and pictures, the window's title and the subject
  model's download. The file dialogs are asked through the window, as the export's are. The window is about 490 lines
  and 34 methods shorter, and now meets the plan's size targets. Nothing opening or saving does or says changes.

## [2.0.93] - 2026-12-14

### Changed
- The region tools and the palette's edits move out of the main window into a controller of their own
  (`gui/edit_controller.py`): recoloring, merging and splitting regions, a color changed or merged everywhere,
  painting over regions, the edits' marks and list, the page without its edits, and the edit commands' states. The
  images drawn over the page (highlights, diagnostics, leader lines) move to `gui/overlays.py`, shared by the window
  and the controllers. The window is about 1,230 lines and 87 methods shorter. Nothing an edit does or says changes.

## [2.0.92] - 2026-12-13

### Changed
- The detail brush, Keep and Blank move out of the main window into a controller of their own
  (`gui/brush_controller.py`): which brush is on and how large, the strokes painted, the detail areas shown and the
  brush commands' states. Where the painter's strokes and edits are kept on a framed picture is now
  `Framing.kept_on_picture`, beside `to_picture`. The window is 300 lines and 17 methods shorter. Nothing the brush
  paints or says changes.

## [2.0.91] - 2026-12-13

### Changed
- The export moves out of the main window into a controller of its own (`gui/export_controller.py`): the dialog's
  state, writing the page or the palette, the preview's page laid out to print, and the legend's recipes. The window is
  421 lines and 21 methods shorter, and the export is tested on its own, with a fake window. Nothing the export writes
  or says changes.

## [2.0.90] - 2026-12-13

### Changed
- Making a page is now stages from end to end: the colors, the palette on the look, the regions, the edits and the
  background's sketch join the detections, the regions' step given a guarded copy of the settings it reads and the
  cancel check. No stage-cache key is written by hand any more, and a test keeps it so. `_make_page` is the order of
  its stages (24 lines, from 318). Every page is unchanged.

### Fixed
- Changing the difficulty's detail weight where strong "more" and "simpler" strokes overlap drew the page from colors
  chosen at the old weight: the colors were kept without it, though the detail such strokes leave depends on it.

## [2.0.89] - 2026-12-13

### Changed
- Making a page is being split into named stages (`core/stages.py`), each declaring the settings it reads; a stage's
  cache key is derived from its inputs' keys, its values and those settings, rather than written by hand, and reading
  a setting it doesn't declare is an error. The detections (line art, ink, faces, subject, cut-out, text), the working
  sizes and the look come first; every page is unchanged.

### Fixed
- With a look and the subject kept in color, an eraser stroke over a Keep stroke drew the page from the blend made
  before it: the blend was kept under the Keep and Blank strokes alone, though the eraser moves the cut too.

## [2.0.88] - 2026-12-13

### Changed
- The oldest versions the package allows are now ones it is tested with: PySide6 6.11.2, OpenCV 5.0 and NumPy 2.0
  (were 6.8, 4.9 and 1.26). At the old bounds the suite failed: OpenCV 4 made different pages and found a subject
  in plain pictures, OpenCV 4.9 couldn't load with NumPy 2, and PySide6 before 6.11.2 left a deleted menu reachable
  and a shortcut table's corner button unnamed.
- CI: the Linux Python 3.11 job installs the oldest release each lower bound allows, so the bounds stay true.

### Added
- Dependabot opens one pull request a week for the release builds' pinned versions and one for the workflows'
  actions; the pinned versions' pull requests run the release builds, which check them.
- A weekly **newest** workflow runs the suite against the newest release of every dependency on Windows and Linux,
  and opens an issue when it fails.

### Fixed
- Tests: a canvas test sent a bare focus-out event, which crashed PySide6 6.8; it now sends a focus event, as Qt
  does.

## [2.0.87] - 2026-12-13

### Added
- Release builds install exact versions: one lock file per platform in `packaging/locks/`, made in a fresh
  environment on each release platform by a new **lock** workflow, so two builds of one tag install the same
  packages. After installing, a release build lists its packages in the log and fails if it has any the lock file
  doesn't pin, at another version, or lacks one it pins.
- The release notes list the pinned packages that changed since the previous release.

## [2.0.86] - 2026-12-13

### Added
- Tests: the page's rules checked on pictures Hypothesis generates (shapes, gradients, noise, text, line art and
  mixes, on every preset): touching regions differ in color, every region is numbered and in one piece, the legend's
  colors stay apart, the brush reaches into every region of a plain picture, and the same picture makes the same
  page. The pictures are derandomized, so every run tests the same ones.

### Changed
- CI: the test jobs may run for 90 minutes instead of 60. A slow Windows runner reached its hour 85% of the way
  through a passing suite.

## [2.0.85] - 2026-12-13

### Removed
- Code nothing used, found by a dead-code audit and each checked against the whole repository: a job's unused
  queue time and cancel query, the US paper list, an issue list's region lookup, an old name for the settings
  fields, two lists of mode names, a recent-files setter, and theme tokens the stylesheet never applied (the type
  scale, a control height, two font weights, the accent's name).

### Changed
- The stylesheet takes its strong font weight from the theme's tokens instead of repeating the number; the
  stylesheet itself is unchanged.
- Development: Hypothesis, vulture and coverage join the `dev` extras, with vulture's and coverage's settings in
  `pyproject.toml`.

### Fixed
- Tests: the self-test's tests pass when run on their own. The cleanup after each test asked the application for its
  windows, which a plain GUI application (the self-test's) doesn't have.

## [2.0.84] - 2026-12-12

### Changed
- Python 3.11 or newer is required (3.10 reached its end of life in October 2026, and CI never tested it). The
  package now asks for ONNX Runtime 1.25 or later everywhere, the first that runs the subject cut-out's deformable
  convolution. CI tests the oldest Python allowed, 3.11 on Linux, beside 3.12 on Windows, Linux and macOS.

### Removed
- The "ONNX Runtime too old" notice of Leave blank and Subject in color (code `subject-runtime-old` in the API's and
  the command line's warnings): with ONNX Runtime 1.25 required, it can no longer happen.

### Fixed
- Benchmarks: a git ref's Leave blank run makes its pages with the subject cut-out's model, as the checkout's run
  does. The model is git-ignored, so the ref's extracted source had none, and the case runner looked in the app's
  models folder only after making the page: the ref's pages left nothing blank, and a comparison with the checkout
  measured the model's absence.

## [2.0.83] - 2026-12-12

### Changed
- Mixing recipes are said to be estimates where they're shown and explained: the palette inspector's recipe line has
  a tooltip ("Recipes are estimates from your paints' screen colors; real tubes vary by brand and batch, so mix a
  small test patch first."), and the wiki's How It Works and Techniques pages say a recipe is mixed from the paints'
  screen colors, not measured pigments. The User Guide adds: mix a small test patch first.

## [2.0.82] - 2026-12-12

### Added
- Change Color and Merge Color Into on the canvas, with the region tools: **Shift+click** a region with Recolor to
  paint every region of its color, and **Shift+drag** with Merge from a region onto any region of another color, near
  or not, to merge its whole color into that one. Each color is tinted or outlined whole while the button is down,
  and Esc drops it. The edits are the menus' own: listed, one step to undo, kept in projects.

## [2.0.81] - 2026-12-12

### Added
- **Always use** (Regions, under Colors from, with The picture): colors the page always has, exactly, picked from
  your paints, the sample kits or any color, up to 12. K-means holds them fixed while it finds the rest of the colors
  around them (Lloyd's algorithm, seeded as k-means++), the merge merges the picture's colors near one into it, and
  one of your paints keeps its name on the legend. A color the picture has nothing near isn't on the page, and the
  page says so. Kept in projects and settings files (`always_use`).
- Measured on the 15 photographs at Medium: with three of the Basic acrylics fixed, the page's mean ΔE00 from the
  picture is +0.16 on average; with three colors picked from the picture, −0.11. With none, pages are as they were.

## [2.0.80] - 2026-12-12

### Added
- **Edit > Colors > Change Color…** and **Merge Color Into…** (also on a color's right-click menu in the palette):
  every region of the color picked becomes another color, its legend number kept (a paint, a color of your own, or
  with mixing what your paints mix to nearest it), or joins another legend color, the legend a color shorter and no
  line dividing the color. A change within the color margin of another legend color merges into it. Both are region
  edits: listed, undone, kept in projects and made again on a page made again.

### Changed
- Projects are format 7: an older Tessellatum refuses one as a newer version's rather than as broken.

## [2.0.79] - 2026-12-12

### Added
- **Fewest paints** (Document > Legend, with Name and recipe; off by default): the legend's recipes mixed from as few
  of your paints as still mix every color the whole list mixes, the legend starting with the paints they need
  ("Paints needed: … (4 of 12)."). On the sample photos and paintings at Medium, the 12 basic acrylics' recipes name a
  median of 6 tubes (4-8) instead of 8-12, every mixable color still mixable. In One paint, its paint, white and black
  always stay. From the command line and the API: `--set fewest_paints=on`.

## [2.0.78] - 2026-12-12

### Added
- **Edit > Colors > Use These Colors as My Paints** (also on a color's right-click menu in the palette): your paints
  become the page's colors, named as the legend names them, and Colors from becomes My paints with mixing off, in one
  step to undo. The pages you make next take their colors from those only: a series of pictures in one palette.

## [2.0.77] - 2026-12-12

### Added
- **Crop to Subject** in Frame Picture: the crop set about the picture's subject, with a twentieth of its size more
  a side, in the crop's shape if it has one, for you to adjust. Found on the picture as framed so far, by the subject
  cut-out model when it is downloaded (it keeps the whole subject on all 12 annotated sample pictures), else by the
  smaller subject model. Where no subject stands out, it says so and leaves the crop.

## [2.0.76] - 2026-12-11

### Changed
- The README's screenshot shows the window as it is now: the sidebar's width today, and the Show row folded into
  its list, as it is at that size with the Values view.

## [2.0.75] - 2026-12-11

### Changed
- **Subject in color** takes the subject's colors from **My paints**, and their mixes with **Mix colors from my
  paints**, each mix with its recipe: in a look, Colors from and mixing are back on while Subject in color is. The
  background keeps the look's steps it has without the paints. In One paint, the recipes mix from the look's paint,
  white and black, and your paints.

## [2.0.74] - 2026-12-11

### Added
- User Guide: **Preparing your picture**, what to do (and not) to a picture before making its page, from the feature
  research's measurements.
- Quality benchmarks: **Pages in a look**, the looks' targets and their measurements over the 17 photos and
  paintings.

## [2.0.73] - 2026-12-11

### Added
- **Subject in color** (with a look): the subject keeps its own colors, the background takes the look. The subject is
  cut out as Background: Leave blank cuts it (the subject model; Keep and Blank correct it), feathered over half a
  millimeter; a color on both sides of its edge becomes two, the subject's and the look's. Without a subject to cut
  out, the whole page is in the look, and the page says why. `--set subject_in_color=on`.

## [2.0.72] - 2026-12-11

### Added
- **Sepia** and **Duotone**, looks: Sepia, every color the warm brown as light as it, near-black brown to cream;
  Duotone, a run between two colors picked beside the look, the shadows' and the lights', as a two-ink print. From
  the command line and the API: `--set look=Duotone --set "look_colors=#5A143C;#FADCA0"`.

## [2.0.71] - 2026-12-11

### Added
- **One paint**, a look: every color one paint mixed with white or black, as light as it, by the same Kubelka-Munk
  model as the recipes. The paint is picked beside the look: one of your paints, a sample kit's tube, or any color.
  With Name and recipe, the legend says how to mix each color from the paint, Titanium white and Mars black (a picked
  color is no tube: hex and RGB instead). From the command line and the API: `--set look="One paint"
  --set look_colors="burnt sienna"` (a kit's tube by name, or a hex code).

## [2.0.70] - 2026-12-11

### Added
- **Look** (Colors page): the colors the page is made in. **Colors**, the picture's own, as before; **Grays**, every
  color the gray as light as it (its CIE L*), a study in values. Faces, subject, text and line art's ink are found on
  the picture in its colors, then the colors, regions and edits are made of it in the look. While a look is on,
  Colors from and mixing are off (the paints listed are kept). From the command line and the API:
  `--set look=Grays`, `settings(look="Grays")`.
- **Look's color margin** (Colors page, set by the level): how far apart a look's colors keep, in place of the color
  margin: 6 ΔE00 at Beginner down to 4 at Realistic, so a coarse page in grays has fewer, clearer values.
- Projects keep the look: format 6, which an older Tessellatum refuses rather than make the page in colors.

### Benchmarks
- `bench.py run --look Grays`: every page made in a look, scored against the picture in that look.

## [2.0.69] - 2026-12-10

### Added
- A fifth version of the page, **Values**: the page painted in grays, each region in the gray as light as its legend
  color (its CIE L*), to check the painting's values, light against dark. Two colors of the same lightness show as one
  gray. On the canvas (View > Values, Ctrl+6), in every export (PNG, PDF, SVG, tiled PDF), and from the command line
  and the API as the variant `values`. The legend stays in color.

## [2.0.68] - 2026-12-09

### Added
- The app for macOS again (Apple silicon), from 2.0.67: built apart from the release, after it, by a workflow run by
  hand (`release-macos`), so GitHub's macOS runners, sometimes unavailable for hours, no longer hold the release up. It
  is checked as the Windows and Linux builds are (the self-test, the command line, the bundled models), attached to the
  release, and the release's notes say how to open it (it isn't notarized).

## [2.0.67] - 2026-12-09

### Benchmarks
- The subject scored on its exact mask: `subject ΔE00, exact` and `subject SSIM, exact`, and the faces only where they
  lie in it (`face ΔE00 in subject`, `face SSIM in subject`). The outline and the face boxes take in some background,
  which a page leaving its background blank leaves as paper: on Nicole Mann at Medium, Leave blank, the outline's
  subject ΔE00 reads 15.2, the exact mask's 3.8.
- `Leave blank misjudged`: a page asked to leave its background blank that did where the manifest's new `leave_blank`
  says it shouldn't (no subject stands out, line art), or didn't where it should. `case.json` also records
  `left_blank` and the notice's code.

## [2.0.66] - 2026-12-09

### Added
- When a page can't leave its background blank, the banner over it says why, once a picture. Where the subject model
  is missing (a copy run from the source), its **Download (91 MB)** button fetches it at once, in the background,
  with a progress bar and Cancel; a failed download says why in plain words (no connection, the server, a damaged
  file, the disk) with **Try Again**. Once it is here and checked, the page is made again with its background blank.
  Nothing is downloaded unless asked.
- The subject model's memory is let go when another Background is chosen.
- The gallery shows a page with its background left blank (Palermo, Medium).
- The benchmark makes pages with `--background "Leave blank"` too.

### Documentation
- The wiki tells Leave blank, its Keep and Blank brushes and its model: Architecture (`core/models.py`, the download
  dialog), Development (fetching the model into a checkout), Command Line and API (`models`, `download_models`, the
  new warning codes), Quality and Performance.

## [2.0.65] - 2026-12-09

### Added
- **Keep and Blank brushes** for Background: Leave blank (Edit > Detail Brush, and on the brush's island): Keep paints
  over what belongs to the subject but was left blank, and the page keeps and paints it; Blank leaves blank what was
  kept but isn't the subject. They are strokes like the detail brush's: saved in the project, one step to undo each,
  made again after each change, and the Eraser puts back the app's own cut. The lock keeper's page, the worst cut of
  the benchmark's twelve (0.78 of his exact outline: the raft he stands on and the pole's end kept), is fixed with two
  Blank strokes (over 0.9). They move neither the detail nor the smoothing, and wait, disabled with the reason, until
  the page leaves its background blank. With them painted, the page trusts the painter's cut where the app found no
  one subject.

## [2.0.64] - 2026-12-09

### Changed
- Leave blank tells a subject from a texture: a cut-out unsure of where its edge is (a brick wall filling the
  picture) finds no subject, and neither does one covering less than 5% of the picture (from 2%). The subjectless
  photographs of the benchmark, the forest, the lantern, the sunset, Times Square and the brick facade, all keep their
  backgrounds; every picture with a subject, the lion's close-up and the still life's several fruits among them, is
  cut out. The no-subject notice suggests cropping to a small subject (Frame).

## [2.0.63] - 2026-12-09

### Added
- **Background: Leave blank** paints the subject alone. It is cut out to its edge by the subject model (2.0.62), and
  the rest of the page is paper: its shapes are sketched in light gray lines with no numbers, in the page, its painted
  versions, the PDF, the SVG and the PNG. All the colors go to the subject, and the legend lists only those painted.
- No region crosses the subject's edge: the regions are built with each color doubled, one inside the cut and one
  outside, so the smallest size and the brush's rule hold on each side (Juan de Pareja's hair stays apart from the
  dark ground behind it).
- Where it can't, the page keeps its background as is and says why: with no subject model or an ONNX Runtime too old
  for it, on line art, or when no subject stands out or one fills the picture. The API and the command line report
  it as the page's first warning (`subject-model-missing`, `subject-runtime-old`, `line-art`, `no-subject`,
  `subject-fills-frame`).
- As is, Simpler and Simplest make the same pages as before and never run the subject model.

## [2.0.62] - 2026-12-09

### Added
- A subject cut-out for leaving a page's background blank (to come): **BiRefNet-lite**, a network made to separate a
  picture's subject from its background to the pixel, run at 768 x 768 by ONNX Runtime. It finds the subjects the
  app's small subject network gets wrong: the lion (0.99 of its exact mask, from 0.19), the castles (0.99 and 0.91,
  from 0.31 and 0.28). Only the coming Background choice will run it; every other page is unchanged.
- At 91 MB the model is too large for the source: it is published as a file of the project's `models-1` release
  (not an app release), and the app's Windows and Linux downloads include it, so they need nothing more. A copy run
  from the source downloads it once with `tessellatum-cli models download` (or `api.download_models()`) into the
  app's data folder. Every model file is checked against its SHA-256 (`src/tessellatum/resources/models.json`)
  before it is used; a damaged one is never loaded. `packaging/export_subject_model.py` rebuilds it, byte for byte,
  from its authors' release.
- `tessellatum-cli models`: lists the downloadable models and whether each is here.
- The benchmark scores the cut-out against the exact subject masks (`subject cut-out IoU`, informational).

### Changed
- ONNX Runtime 1.25 or later on Python 3.11 and later (the cut-out's deformable convolution needs it); on Python 3.10
  it stays 1.20, and the cut-out reports its runtime too old. `certifi` is a new dependency, so a model download
  also trusts Mozilla's certificates.
- The self-test of a build checks that it cuts out a subject.

### API
- `download_models()`: download the models the app's builds include but its source doesn't.

## [2.0.61] - 2026-12-08

### Added
- Exact subject masks for the 12 benchmark images that outline a subject (`tests/sample_images/subjects/`): where the
  subject's edge runs, pixel by pixel, with the edges no eye can place left unscored. Made from two reference subject
  models' findings within the hand outline and checked by eye against each picture
  (`benchmarks/make_subject_masks.py`). The benchmark scores the subject the app finds against them (overlap, the
  share cut off, the background taken in, the edges); they only inform. Pages are unchanged.

## [2.0.60] - 2026-12-08

### Fixed
- The tests free every window they open. Closing one had only scheduled its deletion, which never ran outside an event
  loop, so each window stayed in memory to the end of the run until the Linux CI runner ran out of it and was shut
  down part-way through the tests.

## [2.0.58] - 2026-12-08

### Changed
- The sample kits' paints made of one pigment carry its Colour Index code, as tube labels print it: "Titanium white
  (PW6)", "Ultramarine blue (PB29)", "Burnt umber (PBr7)" in **Basic acrylics (12)**, **Primaries (5)** and **Earth
  palette (8)**, so a kit's paint can be matched to a tube of any maker. Hues and mixtures (lemon yellow, sap green,
  the primary yellow, red and blue), pencils and grays keep their names. The names show in the paints list, the legend
  and its mixing recipes; a recipe line too long for the legend's column leaves the code off rather than cutting the
  name. Pages are unchanged.

## [2.0.57] - 2026-12-08

### Added
- **Print on**, in the export's options: a PDF of a page larger than your printer takes, printed over sheets of A4,
  Letter, A3 or Tabloid at the page's own size, overlapping by **Overlap** (10 mm by default), to tape together. A map
  of how they join comes first; each sheet is named (B2) with its neighbors, marked where it overlaps them, and
  carries a 50 mm bar (2 in on Letter and Tabloid) to check it printed at its size; a number a sheet's edge cuts
  prints whole on it. The export dialog says how many sheets, and warns when the page fits on one. Projects keep the
  choice. `--tile [SHEET]` and `--overlap MM` on the command line; `save_pdf(tile=, overlap_mm=)` and `Page.sheets`
  in the API.

## [2.0.56] - 2026-12-08

### Development
- `core/tiling.py` prints a page larger than the printer's sheet as a PDF of A4, Letter, A3 or Tabloid sheets that
  overlap (10 mm by default): the fewest sheets, upright or turned, centered on the page. Each sheet holds its window
  of the page at the page's own size; a number a sheet's edge crosses prints whole on it, out into the margin. The
  margins name the sheet ("B2: column B of 3, row 2 of 4") and its neighbors by the edges they share, mark where each
  overlap starts and ends, and carry a 50 mm bar (2 in on Letter and Tabloid) to check the print's size. An assembly
  map comes first and the legend last. The app, the command line and the API reach it in the next version.
- `export._page_content` and `_number_ops` split out of the page's sheet, and `_Document.form`: PDFs are unchanged.

## [2.0.55] - 2026-12-08

### Added
- **SVG** export, beside PNG, PDF and Palette: the PDF's page and legend as one vector drawing for Inkscape, a browser
  or a cutting machine's software, at the page's printed size, the legend under it. It is translated from the PDF
  writer's own drawing, so it is the same page; its numbers and words are the font's outlines, not text, so they look
  the same in every program. Under the page, hidden, each region is a closed shape grouped by color, to color the
  page in on a screen or to cut it. `-f svg` and `api.save_svg` write it too.

### Development
- `resvg_py` (pinned) renders the SVG in its tests, to compare it with the PDF's page.

## [2.0.54] - 2026-12-08

### Added
- A fourth version of the page, **Lines**: the page without its numbers and their leaders, its lines and what it
  prints of the picture itself, to trace onto a canvas or to paint from the picture. The bar over the canvas and
  View > Lines (Ctrl+5) show it; it exports as a PDF or a PNG with its legend, and `--variant lines` and
  `Page.image("lines")` give it.

## [2.0.53] - 2026-12-07

### Changed
- The tools that change the page have a bar of their own, under the views' bar over the canvas: **Frame** (Frame
  Picture's dialog, there beside the Edit menu and the Source page), **Brush** and **Regions**, each with its icon. The
  views' bar keeps the views, Compare and whether the page is up to date. The tools bar shows while a picture is open,
  and stays in focus mode.

## [2.0.52] - 2026-12-05

### Fixed
- The macOS app showed no menu bar of its own: with `tessellatum-cli` beside it, PyInstaller marked the bundle
  background-only. The bundle now says it is the window's app (and draws at the Retina display's resolution).

## [2.0.51] - 2026-12-04

### API
- `make_page(..., preview=True)` makes the page as the app's preview does, smaller and quicker; `Page.image(variant)`
  draws it as a picture.

### Changed
- `docs/make_assets.py` makes the gallery's pages through the API; they are the same pages.
- The README and the wiki count 2,500+ tests and name the command line and the API.

## [2.0.50] - 2026-12-04

### Added
- The downloaded app has its command line: `tessellatum-cli` (`tessellatum-cli.exe` on Windows, a console program)
  beside `Tessellatum`, sharing its libraries. The release checks each build's command line converts a picture.

## [2.0.49] - 2026-12-04

### Added
- `tessellatum-cli convert`: pages of pictures, projects, folders (`-r` with subfolders) and patterns (expanded on
  every system), written beside each input or into `-o`, as PDF, PNG (`--dpi`, `--pixels`), palette or project, in
  any of the page's versions (`--variant`). Several levels at once (`-p Beginner,Medium`, or `all`), settings from a
  file, a preset, a paper and `--set`; the framing from the camera and `--mirror`, `--turn`, `--straighten`, `--crop`.
  Existing files are skipped unless `--overwrite`; two inputs writing one file are refused; `--dry-run` says what
  would be written. Each file is reported with the page's facts and warnings, on stderr and with `--json` as JSON
  Lines on stdout (UTF-8). Exit codes: 0 done, 1 something failed (the rest still written), 2 a wrong command line,
  130 stopped, never leaving a half file.
- The wiki's new Command line and API page.

### Changed
- A picture that isn't one says so plainly, without Python's internals.

## [2.0.48] - 2026-12-04

### Added
- The command line, `tessellatum-cli` (also `tessellatum settings ...` where the app can print): `settings` prints the
  settings a preset, a settings file, a paper and `--set NAME=VALUE` make, as a settings file to edit and pass back,
  and `settings --list` lists every setting (range, unit, default, whether the presets set it), choice, paper and
  preset, yours included. `--help` and `--version` answer at once; a mistyped setting gets a "did you mean". Exit
  codes: 0 done, 1 failed, 2 a wrong command line or settings file, 130 stopped.

### Changed
- `tessellatum` hands a command to the command line before loading Qt; anything else opens the window as before.

## [2.0.47] - 2026-12-04

### Added
- **API:** a Python API, `tessellatum.api` (provisional through 2.x): open a picture or a project, make settings as the
  panel makes them (a preset, a paper by name or size, any setting by name), make the page as the Export makes it,
  and write it as a PDF, PNG, palette or project, with the page's regions, colors, difficulty, painting time and the
  Export dialog's warnings. It needs no Qt but to draw a PNG. Settings files (`settings_text`, `read_settings`) keep
  every setting but what belongs to one picture.

### Changed
- The window's Export writes through the same code as the API, so both write the same files, byte for byte. Every
  exported file is written to a temporary name beside it and renamed into place: a failed export leaves no half file.

## [2.0.46] - 2026-12-04

### Added
- Edit > Frame Picture… (Ctrl+Shift+C), also a button under the picture on the Source page: crop, turn, mirror or
  straighten the picture before its page is made, in a dialog showing the whole picture with the crop over it. The crop
  is dragged by its corners, edges or inside, or moved with the arrow keys; its shape is free, the picture's own or the
  paper's; Turn Left, Turn Right and Mirror take the crop with the picture; Straighten turns it up to 45 degrees, on a
  slider or by drawing a line along something that should be level; Reset goes back to the whole picture. One step to
  undo, kept in the project.
- A photo opens the way its camera held it: its EXIF orientation tag sets its framing, so a phone photo stored sideways
  opens upright.

### Changed
- The detail brush and the region tools paint and edit on the page as framed, and keep the strokes and edits on the
  picture itself, so they stay where they were painted when the framing changes. An edit the crop leaves out is listed
  as not made, "outside the picture's frame".
- The layout check also renders the Frame Picture dialog.

## [2.0.45] - 2026-12-04

### Added
- The picture's framing, under the page (no control for it yet): a picture mirrored, turned by quarter turns,
  straightened by up to 45 degrees and cropped before its page is made, kept with the settings and never changing the
  picture itself. Mirroring, turning and cropping move the pixels as they are, so a framed picture's page is the page
  of the picture cut in another app; straightening keeps the picture's shape with no blank corner. The detail strokes
  and region edits stay where they were painted on the picture whatever its framing, and an edit the frame leaves out is
  kept, and not made, until it is framed wider.
- The framing a camera's EXIF orientation tag asks for, worked out for every tag (not yet applied as a picture opens).

### Changed
- Projects are format 5, keeping the framing; older projects open as before, framed as they were stored.

## [2.0.44] - 2026-12-04

### Changed
- The README's screenshot shows the window as it is now, its settings panel a little wider for the page facts'
  settings.

## [2.0.43] - 2026-12-03

### Changed
- The painting time follows the sheet: it is worked out from the page as it is on paper, a moment for each region,
  the length of the regions' outlines painted along at 11 cm a minute and their area filled in at 11 cm² a minute a
  coat, so the same picture takes longer on a larger sheet (the cat at Medium: about 3-8 hours on 20 × 25 cm, 9-19 on
  A3, 15-40 on A2). The paces are fitted to kit makers' stated hours for their numbered sections and for small kits.
- Coloring on a screen, the page facts give a coloring time too, for a brush rather than a fill tool: 12 seconds a
  region for a quick painter, an assumption, on the Analysis page and on the legend.
- The time's settings are Time per region, Edge pace, Fill pace, Screen time per region and A slow painter takes,
  in place of Time per region (quick and slow) and Time to brush on paint.

## [2.0.42] - 2026-12-03

### Added
- Page facts on the legend (Document > Legend, off by default): the preview's legend and every export's print the
  page's facts over the swatches, wrapped to the legend's width, and each color's paint beside its swatch on its name's
  line ("7 ml in all" for a paint mixed into other colors too); a Number only legend gives each swatch a narrow column
  for it. An export works the facts out for the page it writes. Coloring on a screen, the difficulty alone. Off, every
  export is byte for byte as before.

## [2.0.41] - 2026-12-03

### Added
- Page facts on the Analysis page: how hard the page is to paint, from 1 to 10 with what makes it so, roughly how
  long it takes and how much paint in all; with colors mixed from your paints, how much of each paint to have. The
  palette inspector gives each color's paint. They are worked out once a page in the background, and follow a page
  facts setting at once. Coloring on a screen, the facts are the difficulty alone.

## [2.0.40] - 2026-12-03

### Added
- A page's painting time, as a range from a quick painter to a slow one (45 to 90 seconds a region, and 5 minutes
  for every 100 cm² of paint), fitted to kit makers' stated hours: a standard 40 × 50 cm kit 20 to 40 hours, a
  detailed one 40 to 80, a 30 × 40 cm one 10 to 20. And the paint each color takes on paper, in milliliters (its area in 2 coats at 100 cm² a
  milliliter, with 20% to spare), split among the paints a mixed color is mixed from by its recipe's parts. Worked
  out in the core (`core/page_facts.py`) for the page facts to come.
- Six settings for them, under Document > Advanced > Page facts: Time per region (quick and slow), Time to brush on
  paint, Paint coverage, Coats and Paint to spare. They change nothing about the page, and apply at once.

## [2.0.39] - 2026-12-03

### Added
- A page's difficulty, scored from 1 to 10 with what makes it hard (its colors, how small its regions are on paper,
  how many numbers sit beside their regions), worked out in the core (`core/page_facts.py`) for the page facts to
  come. The benchmark reports it as an informing column, `difficulty`: on the 22 pictures it rises from Beginner to
  Realistic on each, from a median of 4 to 7 on A4.

## [2.0.38] - 2026-12-02

### Fixed
- A test of the split preview waits for the preview to be worked out rather than a fixed time, which a slow CI
  runner overran.

## [2.0.37] - 2026-12-02

### Changed
- The README's screenshot shows the canvas bar with the Regions button. The gallery, banner and social preview are
  unchanged: pages without region edits are the same as before.

## [2.0.36] - 2026-12-02

### Added
- Before and after: hold \\ on the canvas to see the page without its region edits, until you let go; **View > Page
  Without Edits** does the same for the keyboard and screen readers. It is made once and kept with the results.
- The Keyboard Shortcuts list names the region tools' canvas keys: Alt+click, Esc, [ and ], and \\.

## [2.0.35] - 2026-12-02

### Added
- Split shows the parts a line would make while you draw it, in two tints; a line that would be refused (a part too
  small or too thin) turns red, its reason beside the pointer.

## [2.0.34] - 2026-12-02

### Added
- **Show Edits** on the region tools (on at first): every region edited is outlined on the canvas, and each edit
  that couldn't be made on this page is ringed; rest the pointer on a ring to see why.

## [2.0.33] - 2026-12-02

### Added
- **Eraser** on the region tools: paint over the page to take away the region edits made there, one step to undo for
  the stroke, sized with [ and ] as the detail brush. An edit is found where it was made: a recolored region that
  joined its neighbor isn't erased by painting over the neighbor.

### Changed
- On a canvas too narrow for the region tools on one row, even by their icons, the color, Clear and Done go on a
  second row.

## [2.0.32] - 2026-12-02

### Added
- An edit shows on the canvas the moment it's made, before its page is made: a recolored or merged region in its new
  color, a split's line. Edits made in a row all show; undo takes away what showed for the edit undone.

## [2.0.31] - 2026-12-02

### Added
- **Merge** on the region tools: drag from a region into a region beside it to join them. The region it would join
  is outlined while the drag is over it, and the cursor says where it can't join; letting go elsewhere, or Esc,
  merges nothing.

## [2.0.30] - 2026-12-02

### Added
- **Regions**, beside Brush above the canvas: the region tools float over the canvas, as the detail brush's do.
  **Recolor** paints a region with a click, or every region a drag crosses (one step to undo), in the color chosen
  beside the tools: one of the legend's, a color of your own, the color picked in the palette, or a region's, taken
  with Alt+click. **Split** moves there too; **Clear** and **Done** as on the brush.

### Changed
- The region inspector no longer has Recolor, Merge and Split buttons: it shows the region, its fix and the list of
  edits, and the tools are on the canvas. Edit > Regions keeps Recolor Region… and Merge Region… for the region
  picked, their menus opening over it.
- The status bar's words end in an ellipsis where they're longer than the room there is (the whole of them in a
  tooltip), rather than make the window wider than the screen; the brush's and the region tools' islands show Clear
  and Done by their icons on a canvas too narrow for their names.

## [2.0.29] - 2026-12-02

### Added
- Merge's menu outlines on the canvas the region each entry names as the pointer (or the arrow keys) reach it, so
  it's clear which neighbor a merge joins before choosing it. Pointing at an edit in Region Edits outlines its region,
  or rings where it was asked if the page couldn't make it.

## [2.0.28] - 2026-12-02

### Changed
- Region edits are made again far faster when there are many: each edit now looks only at the pixels round the
  regions it changes, never the whole page, so a page with hundreds of edits is made nearly as quickly as one
  with none. The pages are the same as before.

## [2.0.27] - 2026-12-01

### Added
- A region the Analysis page found too thin for the brush, too small, or with no number says so in the region
  inspector, beside **Merge into Neighbor** (also Edit > Regions): it joins the region to the one beside it that it
  shares the most edge with, so an issue goes from the list to fixed in two clicks.

### Changed
- The region inspector and Region Edits scroll under the color list where the window is short, rather than making
  the window taller than the screen; the layout check draws the window with a region picked and an edit made.

## [2.0.26] - 2026-12-01

### Added
- **Split** (the region inspector, or Edit > Regions > Split Region): drag a line across a region on the canvas to
  cut it in two, each part in the legend color nearest its own part of the picture. Esc drops the line being drawn;
  the detail brush and the split take turns with the left button. A split not made says why in Region Edits.

## [2.0.25] - 2026-12-01

### Added
- Region splits, in the pipeline: a region cut along a line drawn across it, each part in the palette color nearest
  its own pixels in the picture. A split that would leave a part too small, or too thin for the brush, isn't made,
  and says so. The tool that draws the line comes next.

## [2.0.24] - 2026-12-01

### Added
- Region editing: with a region picked, **Recolor** paints it in another legend color or a color of your own, and
  **Merge** joins it to a region beside it (also Edit > Regions). The page is made again at once, the region stays
  picked, and each edit is one step to undo. **Region Edits**, under the region, lists them: what each did, and why
  one wasn't made on the page shown, with Remove and Clear All.

## [2.0.23] - 2026-12-01

### Added
- Region edits in the document: each is one step to undo, they are kept in projects and in the work recovered after
  a crash, and opening another picture takes them away (undo brings them back). Projects are format 4; an older
  Tessellatum refuses one rather than make another page of it.

## [2.0.22] - 2026-12-01

### Added
- Region edits, in the pipeline: a region recolored (to a palette color, or to a color of its own added to the
  legend, mixed from the painter's paints when they mix) or merged into one it touches. Each names its regions by
  points in the picture, so a page made again, or at print size, makes them on the regions there now, and says which it
  couldn't make and why. The tools that make them come next.

## [2.0.21] - 2026-12-01

### Removed
- Releases have no macOS build for now: GitHub's Apple-silicon runners went unacquired for hours at a time, holding up
  every release. On macOS, run Tessellatum from source or build it with `packaging/build_macos.sh`; the last macOS
  download is 2.0.19's.

## [2.0.20] - 2026-12-01

### Changed
- Development: each milestone is built on its own branch, its tasks merged into it one by one, and reaches `main` in
  one merge after it has been tried by hand (the wiki's Development page).

## [2.0.19] - 2026-11-30

### Added
- The detail brush's tools have a second row for its two strengths, 0 to 3 steps each, named for the brush: More
  regions and Less smoothing with More Detail, Fewer regions and More smoothing with Simpler. A stroke with both at 0
  isn't made.
- With the brush on or View > Detail Areas, parts at the most detail have a solid outline and / hatching, parts at the
  least a dashed outline and \ hatching, drawn as wide at every zoom.
- Resting the pointer on the canvas says the smoothing there too, when strokes changed it.

## [2.0.18] - 2026-11-30

### Changed
- A detail stroke has two strengths, 0 to 3 steps each: how much it changes the regions, and how much the smoothing
  of their edges. More Detail gives more regions and less smoothing, Simpler fewer regions and more smoothing, so a
  stroke can give more regions and leave the edges alone, or smooth the edges and leave the regions (on fur, smoother
  edges merge some regions all the same). Smoothing is a level of its own: from none, four steps down, to twice the
  vote's reach and a quarter of its hold on the picture's edges, two steps up. Strokes saved before move a step each.

## [2.0.17] - 2026-11-30

### Changed
- The Brush button above the canvas turns the detail brush on and off, the one used last, rather than opening a
  menu. While it is on, its tools float over the top of the canvas: More Detail, Simpler, Eraser, the brush's size as
  a slider with a dot as large as the brush, Clear and Done. On a narrow canvas the brushes show by their icons.
  More Detail and Simpler have icons of their own, a plus and a minus.

### Added
- With the brush on, resting the pointer on the page says how much detail is under it, whether that is the limit,
  and what the app chose there if strokes moved it.

## [2.0.16] - 2026-11-30

### Changed
- Detail strokes add up. Each More Detail stroke over a place halves the smallest region there, each Simpler stroke
  doubles it, from what the app chose: so More over the subject it found gives it more still, and Simpler over a
  Simplest background simpler still. They stop at regions 16 times smaller than the page's smallest and 8 times
  larger, and a stroke the other way moves back a step at once. Before, a second stroke changed nothing, More did
  little over the subject found, and one Simpler stroke went straight to the Simplest background.
- Where strokes give more detail, the regions' edges are smoothed less with each step, and not at all at the top, so
  they follow the picture's own. No region is thinner than the brush at any level.
- View > Detail Areas, and the canvas while the brush is on, tint each part by how much detail it has: green for
  more, blue for less, deeper with each step.

### Added
- The Eraser (Edit > Detail Brush > Eraser, Ctrl+Shift+E): it takes the strokes away where it paints, back to the
  detail the app chose, so one mistake needs no Clear.

## [2.0.15] - 2026-11-29

### Fixed
- The benchmark's count of undersized regions weighs a region as its page was made: a pixel in the faces and subject
  counts as many times as Face and subject detail says (4 in every preset), not twice, and one in a simpler
  background a half or a quarter. Every photograph with a subject was reported with dozens to hundreds of undersized
  regions that are not (the dusk lantern's 6, the dog's 261 at Medium); they now have none. No page changes.

## [2.0.14] - 2026-11-29

### Added
- The detail brush. Edit > Detail Brush > More Detail (Ctrl+Shift+M) or Simpler (Ctrl+Shift+L), also in the Brush
  menu above the canvas: drag over a photograph or painting where the page should have more detail, as the faces and
  subject get, or fewer, larger regions. Each stroke is one undo step, and the page is made again a moment after the
  last. [ and ] size the brush, Space and the middle button still pan, and Clear Detail Strokes takes them away. Off
  on line art.
- View > Detail Areas (Ctrl+Shift+A) tints where the page has more detail, the faces and subject found as well as the
  strokes, so you can see what the app took for the subject.

## [2.0.13] - 2026-11-29

### Added
- Detail strokes, in the pipeline and in projects: "more" strokes give the part of the picture they cover the
  detail the faces and subject get, and "simpler" strokes the background's Simplest, whatever was found there. They
  are kept in the picture's own frame, so a preview and an export cover the same part of it, and in the document's
  undo history and in projects. The brush that paints them comes next.

## [2.0.12] - 2026-11-29

### Added
- A Background choice under Picture handling: As is, Simpler or Simplest. On a photograph or painting, the regions
  outside the faces and subject found are then at least twice or four times the smallest size, so a busy background
  takes a few broad areas to paint and the detail goes to the subject. Where no face or subject is found it changes
  nothing. Projects keep it; they are now format 3, which older versions decline to open rather than make another
  page.
- The benchmark's `--background` option makes every page with a Background choice.

## [2.0.11] - 2026-11-29

### Changed
- The region stage weighs every pixel of the page: how many times it counts toward its region's area, in quarters,
  rather than "in the faces and subject or not". A pixel can now count less than once, which the coming Background
  setting and detail brush use to make parts of a page simpler. No page changes.

## [2.0.10] - 2026-11-29

### Changed
- The benchmark's target for colors told apart on paper is judged on the pairs the page holds to it. A dark subject's
  or face's colors keep their screen distance, so dark skin, a black coat or a navy suit keep their shading, and line
  art keeps the artist's colors. Those pairs are reported apart instead of counted as misses. No page changes.

## [2.0.9] - 2026-11-28

### Fixed
- A small face in a photo gets colors of its own. A face a few percent of the picture or less was painted in the
  colors around it: the 1909 lock keeper's face in the greens and grays of the lock. The faces found now count as at
  least one color's average share of the picture when the colors are found. Larger faces are unchanged.

## [2.0.8] - 2026-11-28

### Fixed
- Dark, detailed photos (a forest, a garden at dusk) are no longer taken for line art, which printed their shadows as
  solid ink. A deep line now counts towards line art only as part of a stroke at least 20 mm long on paper, as a
  drawing's outlines are, not in the specks of shade between needles and leaves.

## [2.0.7] - 2026-11-28

### Changed
- The difficulty's count of regions to paint is measured on the 22 benchmark pictures rather than 13, most of them
  photographs: Medium now says about 650 on A4 (400 to 1,200 on most pictures) rather than 450 (200 to 1,250), and
  the other levels rise likewise.

## [2.0.6] - 2026-11-28

### Added
- Nine more benchmark images, 22 in all, each public domain or CC0 and annotated: photo portraits (two astronauts'
  official NASA portraits and a color photograph from 1909), a dog, roses, a forest valley, a brick house front, a
  still life of fruit and a phone photo at dusk. Every pipeline change is now judged on them too. Photo portraits are
  used in the tests and the benchmark only, not in the gallery.

## [2.0.5] - 2026-11-28

### Changed
- On a first run where the system measures in US units, Paper starts on Letter rather than A4; Reset puts it back
  there. A paper you chose is kept as before.

## [2.0.4] - 2026-11-28

### Added
- The usual paint-by-numbers kit canvases as papers: 30 × 40, 40 × 50, 50 × 65 and 60 × 75 cm, and 12 × 16, 16 × 20
  and 18 × 24 in, to print at a print shop.
- **Custom** paper, with **Width** and **Height** (100 to 1,189 mm, shown in millimeters or inches) under it: a page
  made for a sheet of your own size, every size on paper applying on it. A custom sheet the size of a named one makes
  the same page. Both are kept in the settings and in projects.

### Changed
- A canvas's or a custom sheet's legend prints on A4, or Letter for a size in inches, when the sheet is larger than A4.
- Projects are saved in format 2, so an older Tessellatum, which doesn't know the new sheets, says it can't open one
  rather than fail; projects of format 1 open as before.

## [2.0.3] - 2026-11-28

### Changed
- A PDF's legend always prints at its own sizes (its text 7 pt and more, its swatches 12 mm). Where a long legend
  doesn't fit its sheet, as 64 colors with their mixes on Letter, it goes on to another sheet, under a heading that
  says what it continues, rather than being scaled down. Legends that fit are unchanged.
- An A1 page's legend prints on an A4 sheet, to keep beside the canvas, rather than on a poster-sized one.

## [2.0.2] - 2026-11-28

### Added
- Four more papers: **A1** (594 × 841 mm), and the US sizes **Letter** (8.5 × 11 in), **Legal** (8.5 × 14 in) and
  **Tabloid** (11 × 17 in), each with 10 mm margins. Every size on paper (the brush, the smallest region, the lines,
  the numbers) applies on them as on A4; a page on A1 is made at about twice A2's pixels and takes about three times as
  long. Paper is now a drop-down, each paper's size in its tooltip.

### Changed
- Running out of memory suggests the next smaller paper of the same kind: A1 to A2, Tabloid or Legal to Letter.
- A difficulty's description says "on A4 paper" rather than "on an A4 page", which reads for every paper.

## [2.0.1] - 2026-11-27

### Changed
- The README, the wiki and the package metadata describe the page as a paint-by-numbers (color-by-number) page, to
  print and fill with paints, pencils or markers, or to color in your digital art app.

## [2.0.0] - 2026-11-27

A new workspace around the same pages. The window is rebuilt from the ground up: a design of its own in light and
dark, settings by goal, a canvas to inspect and compare pages, undo, projects and recovery, and keyboard,
screen-reader and translation readiness. The pipeline is unchanged: the same picture and settings make the same page
as 1.0.21.

**Upgrading from 1.0:** every setting kept by 1.0 loads as it was. Exports, the difficulty levels and every feature of
1.0 are still there, most of them in new places (the menus list every command). Export opens a dialog first; when the
preview is out of date it says so, and writes the page made again with the settings now, as 1.0 did, unless you choose
the page as previewed. Work can now be kept as a project (`.tessellatum`).

### Added

**Look and feel**
- A design of its own, light and dark: calm neutral surfaces, the page on a slightly darker canvas so it reads first,
  and one accent, **Viridian**, for what is selected, focused or primary. Every text and control color meets WCAG AA
  contrast in both themes, measured on the rendered window. The theme follows the system's setting live, or View >
  Appearance picks one.
- The **Inter** typeface (SIL Open Font License) and **Lucide** icons (ISC license), bundled with their licenses.
- A logo, **Tesserae**: a rounded tile cut into regions, as a page is. It is the app's icon on Windows, macOS and
  Linux and its window icon, and the README banner and social preview carry it.

**Workspace**
- A menu bar with every command (File, Edit, View, Generate, Help) and keyboard shortcuts; on macOS in the system's
  menu bar, with Cmd. **Help > Keyboard Shortcuts** (Ctrl+/) lists them all, searchable by name or keys.
- A toolbar (Open, Generate Preview, which turns into Cancel, Export); an activity bar choosing the sidebar's page:
  **Source**, **Generation**, **Colors**, **Document** and **Analysis** (Ctrl+Shift+1 to 5); the palette inspector on
  the right; a status bar with what the app is doing and the page's figures.
- Panels resized and folded (Ctrl+B, Ctrl+Alt+B), **Focus Mode** (Ctrl+Shift+F), the layout kept between runs, **View >
  Reset Layout**. On a narrow window the inspector folds away, then the sidebar; rows of choices and buttons stack
  rather than cut their words, and the view buttons become a list.
- A welcome page while no picture is open: Open Picture, Open Project, recent files, and four example pictures (public
  domain or CC0). Drop a picture or a project anywhere on the window, or paste one (Ctrl+V).
- Messages in a banner over the page rather than dialogs in the way; **View > Diagnostics** (Ctrl+Shift+D), a log of
  every step, warning and error, to copy into a bug report.
- **Preferences** (Ctrl+,): theme and motion, the interface's scale (90% to 200%), the canvas's background, units
  (mm or inches), memory for pages kept, redraw delay, automatic generation, recovery, shortcuts.

**Settings**
- Each page shows what most pages need first; the rest wait in a folded **Advanced** group, in parts of their own.
- **Find Setting** (Ctrl+F) finds a setting by name, by the words it may be called by, or by what it does, and takes
  you to it.
- Type an exact value beside every slider, in the system's number format; a value out of range says the range rather
  than being quietly clamped. A setting changed is marked, with what it was, and puts back with a click; a section
  has its own Reset.
- A setting that means nothing with the choices made is turned off, and says why under it.
- The difficulty says what it makes ("About 450 regions to paint on an A4 page"), and a level changed says how.
  **Presets of your own**: save, rename and delete them; **Back to** a level puts it back.
- The wiki's **Settings reference** lists every setting's range, default, preset values and when it applies.

**Generation and history**
- The bar above the page says whether the page is **Up to date**, **Out of date** (naming what changed),
  **Generating…**, **Cancelled** or **Failed**, keeping the earlier preview.
- Lines, numbers and tone draw the page again by themselves, from the regions already found (the lion at Medium in
  0.9 s rather than 1.6 s); everything else waits for Generate Preview, unless **Generate automatically** is on (Off,
  When it's quick, Always).
- The status bar names each step of a page as it is made; Cancel says at once when it will stop; a failure says what
  to try, with the details in the diagnostics.
- **Undo and Redo** (Ctrl+Z, Ctrl+Y or Ctrl+Shift+Z), each step named for what it did; a slider drag, a preset or a
  reset is one step, and so is opening another picture.
- Pages made are kept, so Undo, Redo and a setting put back show their page at once (about 0.1 s rather than 2 s),
  within a memory budget set in Preferences.
- **Projects**: Save Project (Ctrl+S) keeps the picture's own file, every setting, the paints and the export options in
  a `.tessellatum` file, saved atomically, checked when read, migrated forward, refused when newer. Open Recent lists
  projects and pictures; unsaved changes are asked about before they're lost.
- **Recovery**: unsaved work is kept every 2 minutes, and offered back after a crash (Restore, Discard, Keep for
  Later).

**Canvas and inspection**
- **Original** view (Ctrl+4) beside Page, Completed and Tinted; a zoom field to type a zoom; pan with the middle
  button or Space; **Rulers** (Ctrl+R), **Grid** (Ctrl+') and **Page Bounds**.
- **Compare**: two views side by side, following each other, or split with a divider to drag; with Page, Completed,
  Tinted, Original or the **Previous version**.
- The **palette inspector**: each color's share, area and regions; sort without renumbering; list or grid; find by
  number or name; copy hex, RGB or name; highlight a color's regions, or **Isolate** it.
- Click a region to inspect it on paper: area, size, widest brush, how its number is written; Enter on a color walks
  its regions.
- **Analysis**: the page measured as the quality benchmark measures it, its issues listed with their regions, and
  overlays for thin parts, small regions and leader lines.
- **View > Color Vision**: the canvas as seen with protanopia, deuteranopia, tritanopia, or in grayscale.
- Highlights, overlays, the simulation and the Original never reach an export.

**Export**
- Export opens a dialog first: the options beside a thumbnail and a line on what will be written, warnings that don't
  stop you, the page to write when the preview is out of date, names suggested from the picture, and Retry after a
  failure.

**Accessibility and languages**
- Every control reachable from the keyboard, in order, scrolled into view, with a name for screen readers; Esc does a
  field's job before it stops a page.
- Ready to be translated: every string through Qt's translation system, choices kept by value, numbers in the
  system's format, right-to-left layout. No translation ships yet.

**Development**
- A settings registry describing every setting once; a document model and background jobs apart from the window; a
  results cache keyed by content.
- `benchmarks/ui_bench.py` (the app's responsiveness through its real window), `docs/check_layout.py` and the
  **layout** workflow (every size, scale and theme on three platforms), `docs/make_screenshot.py --set/--compare`
  (screenshot regression), `docs/make_settings_reference.py`, and a feature-parity test against 1.0.21. 2,150+ tests.

### Changed

- The pipeline can announce each stage as it starts and ends (`generate(..., stage_callback=...)`), and keeps a
  page's regions so a change to its lines or numbers draws it again from them, pixel for pixel.
- A page fitted to the window keeps a margin from the canvas's edges; a window resized keeps the page's middle in
  place.
- Writing a PDF or a palette file and mixing recipes no longer hold up the window; closing the window while a page is
  made closes it at once.
- Recipes listed from your paints say so on the legend, so they don't read as the page's own paints.
- A picture opens up to 200 megapixels, in a file up to 512 MB, so that whatever opens can be kept in a project and
  recovered; a larger one says so.
- Tessellatum needs PySide6 6.8 or newer (to choose the theme over the system's).
- The same page on every platform is not a goal: a page is the same every time on one platform, and can differ
  slightly between Windows, macOS and Linux. Export a page to keep it exactly.

### Fixed

- Section titles white on the light panel after the system switched theme; grays that ignored the theme.
- The two mixing settings started enabled although colors came from the picture.
- The empty canvas's text was nearly black in dark mode.
- Tooltips spoke of "the A4 page" on A3 or A2.

## [1.0.21] - 2026-11-24

### Added

- **Mixed colors.** With Colors from: My paints, a new box, **Mix colors from my paints**, lets the page also take
  colors mixed from two of your paints (1 + 1, 2 + 1 or 3 + 1 parts, predicted as paint mixes), where the picture has
  colors none of your paints comes close to. Your paints come first, chosen as before; a mix is added only if the
  parts of the picture it would paint come out at least **3 ΔE00** closer on average (**Mix if closer by**) and are
  at least **1%** of the picture (**and it paints at least**), both settings. There is no fixed number of mixes: on
  the benchmark pictures a 5-paint kit gets about 6 and a 24-pencil box about 4, each bringing the page clearly
  closer. The legend lists them in a section of their own, **Mixed colors**, after **Your paints**, each with its
  name and recipe, in the preview, the PNG and the PDF; a palette file names each with its recipe.
- **An easier paints list.** Paints… is now a list of swatches: **Add color…** opens a color picker whose **Pick
  Screen Color** takes a color from anywhere on the screen (a photo of your swatches, or the picture in the preview),
  named for you; click a swatch to pick it again, double-click a name to change it, ✕ to delete. **Edit as text**
  still takes a pasted list.
- **Sample kits** to start from: Basic acrylics (12), Primaries (5), Colored pencils (24), Earth palette (8) and
  Grays (6), generic pigments in typical colors (approximate: real tubes differ), replacing the list or added to it.
- The benchmark makes pages from the kits (`Medium-KitPrimaries`) and with mixing (`Medium-Paints24-Mix`), and
  counts a page's mixed colors.

### Fixed

- The paints list no longer says "The first 256 are used" when exactly 256 are listed.

## [1.0.20] - 2026-11-24

### Added

- **Mixing recipes.** A fourth **Legend** option, **Name and recipe**, writes under each color's name how to mix it
  from the paints you list (Paints…): "3 Titanium white", "1 Ultramarine", one to three of them in whole parts adding
  up to 10 at most. The mixes are worked out as paint mixes, not as light does: each paint's color becomes a
  reflectance curve and the paints are mixed by Kubelka-Munk theory, so blue and yellow make green. A color no mix
  comes within 5 ΔE00 of says how far off its closest is. The paints need not be the page's colors: with Colors from:
  The picture, the page keeps the picture's colors and the legend says how to mix each. The model is spectral.js's
  (MIT), whose data ships with the app with its license.

## [1.0.19] - 2026-11-24

### Added

- **Colors from your own paints.** A new setting, **Colors from** (under Regions): **The picture**, as before, or
  **My paints**: the page's colors are chosen from the paints or pencils you list, at most as many as Colors asks for,
  the ones that paint the picture best (the faces and the subject counting twice), and the legend calls each by its
  own name. Every color on the page is then one you own, exactly. Two paints closer than the color margin are never
  both used, on screen or as printed. **Paints…** lists them: one a line, a hex code (`#5A6B2F`) or three RGB numbers,
  the rest of the line its name; or **Load palette file…** reads a GIMP (`.gpl`), Adobe (`.ase`) or Procreate
  (`.swatches`) palette, or a text file. The list is kept for next time.
- The benchmark makes pages from synthetic paint sets (`Medium-Paints24`: 24 paints spread over the gamut).

## [1.0.18] - 2026-11-24

### Added

- **Palette export** for coloring on a screen: Export > Format > **Palette** saves the legend's colors as a
  Procreate palette (`.swatches`), an Adobe Swatch Exchange file (`.ase`: Photoshop, Illustrator, Affinity and others)
  or a GIMP palette (`.gpl`: GIMP, Krita, Inkscape and others), each color named by its number and its name on the
  legend. A Procreate palette holds 30 colors, so a larger legend is saved as several. The panel suggests it when
  Coloring on is Screen.

## [1.0.17] - 2026-11-24

### Added

- **Color names, hex codes and RGB on the legend.** Beside each swatch, its everyday name ("dusty rose", "olive
  green"), and under it its hex code and RGB values (`#C0737A  RGB 192 115 122`), exactly the color the page is
  painted with: to find it in a painting app, or match a paint or pencil to it. The name is the nearest by CIEDE2000
  of about 800 names from the xkcd color survey (CC0), every color on a legend a different one. A new setting,
  **Legend** (under Lines and numbers): Name, hex and RGB (the default), Name, or Number only, as before. Changing it
  redraws the preview's legend at once and applies to the next export without making the page again. In the PDF the
  names and codes are text, which a reader can search and copy; 64 colors with their details still fit an A4 sheet.

### Changed

- The preview draws its legend at 300 dpi, so its small print stays sharp zoomed in.

## [1.0.16] - 2026-11-23

### Added

- **Colors as they print.** Paper and paint can't go darker than their own black, so near-blacks a screen shows
  apart look alike on paper, and a dark picture (a night sky, a painting's dark ground) used to spend many legend
  colors on them. The palette now keeps its colors apart as printed too: black point compensation to the paper's
  darkest black, a new setting, **Darkest black on paper** (L* 25 by default, 0 to 40), merges the near-blacks it
  can't tell apart, and k-means is asked again for the colors that frees, so the legend keeps its count and spends it
  on the picture's other colors. Colors mostly in the faces and the subject keep their dark shades. A picture without
  such darks gets the same palette as before.
- **Coloring on**: Paper and paint (the default) or Screen, for coloring in an app with an eyedropper: no darkest
  black, and a color margin of at most 2.5 ΔE00, so more of the picture's own shades stay on the legend.
- Benchmark metrics: the legend as printed (its smallest difference and its pairs closer than the margin, with a paper
  black of L* 25), its colors near black and near white, the error on the picture's most colorful tenth, and
  S-CIELAB, the error as the eye sees the page from 40 cm (informational). The verdict allows the trade the printed
  palette makes, a little more error in a large dark area for better colors elsewhere, within set bounds. The
  benchmark also takes a preset colored on a screen, such as `Medium-Screen`.
- A dark portrait among the benchmark images: Velázquez's *Juan de Pareja* (The Met, CC0), a dark-skinned face
  in a dark painting; it is in the gallery too.

## [1.0.15] - 2026-11-23

### Added

- **macOS and Linux apps.** Each release now has the standalone app for macOS (Apple silicon) and Linux (x86-64) as
  well as Windows: unpack it and run it, no Python needed. The macOS app isn't notarized by Apple, so it has to be
  allowed once in System Settings > Privacy & Security.
- Every build is checked before it is released: `Tessellatum --self-test DIR` makes a page of a picture it draws
  itself and exports its PDF and a PNG of each version into `DIR`.

### Changed

- A release's notes hold every version since the previous release, rather than its own alone.

## [1.0.14] - 2026-11-23

### Changed

- **Medium**, the default tone, prints the lines and the numbers inside their regions in one gray, L* 34 (they were
  38 and 54), so a number reads as clearly as the line beside it; the numbers written outside their regions, with
  their leaders and dots, stay a lighter gray of their own (L* 70), told at a glance from a number inside its region.
  Light and Dark keep 15 L* either side: 49, 49 and 85, and 19, 19 and 55. The app picks up the new grays
  for a tone it kept from an earlier run; a Custom tone keeps its own.

## [1.0.13] - 2026-11-23

### Fixed

- **A large PNG lost its lines.** A PNG is the PDF's page drawn by QtPdf, whose renderer (PDFium, also Chrome's and
  Edge's) silently stops drawing a path past about 4.2 million pixel cells, and every line on the page was one path.
  On a dense page, large enough, the lines stopped partway down with a thick dark line where they did: the lion on A2
  at 724 dpi kept its lines over the top 42% only, and on A2 even 300 dpi lost some. The PDF is now written in paths
  that stay within a quarter of that at the largest PNG: the lines in groups by where they lie, a paint's area in
  groups of its shapes, and line art's ink and the lettering in bands overlapping by half a millimeter. A PDF drawn
  whole by a PDFium viewer or printer at a high resolution prints every line too. PDFs are written a little faster.
  Where two groups meet, a few anti-aliased pixels at the ends of lines print a shade darker: on an A4 page at
  300 dpi, at most one pixel in 6,000.

## [1.0.12] - 2026-11-23

### Changed

- **Crowded numbers no longer print across lines** where they can help it. In a cluster of tiny regions, a number
  that fits neither in its region at the smallest size nor outside it on a leader used to be written where it was,
  lines through it. On a page laid out to print (every export, and the zoom), it now goes smaller inside its own
  region, down to half **Smallest number** (1 pt at the least), and only a number that fits nowhere even then is
  written across its lines. On the benchmark's print pages, numbers on lines fall from 18.7 to 6.6 a page (lion at
  Realistic: 102 to 48 on A4, 1,403 to 784 on A2); 0.4% of the numbers print under the smallest size.

## [1.0.11] - 2026-11-23

### Added

- **Resolution** in the export box: the PNG in dots per inch (150, 300 or 600, or any other) or in pixels along its
  long edge, the other shown as it is set, with the file's pixel size. 600 dpi by default. A PNG is at most 16,384 px
  along a side, the most a Procreate canvas takes; the box says when a paper caps it. The legend is drawn at the same
  resolution, and the PNG is drawn in the background.

## [1.0.10] - 2026-11-23

### Changed

- Every export is laid out once to print, at 300 dpi on its paper, however few pixels the picture has (it used to
  stop at the picture's own size), and the PDF and the PNG are both drawn from that layout: the PNG is the PDF's page
  rendered in pixels, so the two number the page the same way, each number at the same place on paper.
- A picture with fewer pixels than its page needs is scaled up first: a page is made where its brush is 4 px across,
  so a small picture, or one printed on A3 or A2, gives regions a brush fits and room for their numbers rather than a
  crowded page with its numbers on the lines. Such pictures take longer to preview.

## [1.0.9] - 2026-11-23

### Added

- **Paper**: A4, A3 or A2. A page is made for its sheet: the brush, the smallest region, the lines and the numbers are
  sizes on that sheet, so a larger one makes a finer page of the same picture, at more pixels where the picture has
  them. The PDF's sheets are that paper, and a PNG records the resolution that prints it there. A4 pages are as
  before.

## [1.0.8] - 2026-11-22

### Changed

- **Smallest number** goes down to 1 pt (was 3 pt). Under about 3 pt a number is for coloring on screen, zoomed in,
  rather than on paper.
- A PDF's numbers are placed for the PDF: as small as **Smallest number** asks, in fractions of a pixel, however few
  pixels the picture has, rather than no smaller than 10 px of the page. On a picture exported at its own size, a
  3 pt number used to print at 4-6 pt; now it prints at 3 pt, so more small regions take their number inside them
  rather than on a leader. The regions are the preview's, as before; the preview, its zoom and a PNG are unchanged.

## [1.0.7] - 2026-11-22

### Changed

- The page's ink is in three grays: the lines, the numbers inside their regions, and the numbers written outside their
  regions with the leaders pointing them in and the leaders' dots, so a number with a leader is told at a glance from
  one inside its region. Medium, the default, prints the lines as before (L* 38), the numbers inside their regions a
  little darker than before (L* 54, was 58), and the leaders and their numbers lighter (L* 70). Light and Dark move all
  three by 15 L*.
- Leaders print thinner than the lines: 0.1 mm by default, against the lines' 0.2 mm, their dots three times as wide.
  Numbers keep as clear of a leader as of a line however thin it is, so no number moves and no region changes.

### Added

- Settings **Line gray**, **Number gray** and **Leader gray** (shown as a lightness, L*), which the Tone sets all three
  of; moving one picks a Custom tone. Setting **Leader width**.

## [1.0.6] - 2026-11-22

### Added

- A region pinched so thin somewhere that it reads as two regions on paper gets its number on each side. A neck the
  lines close off, or one whose paper narrows to less than the new **Split at necks under** setting (0.35 mm by
  default), splits it; each side at least as large as the smallest region gets the number, inside it if it fits, else
  with a leader. Every region's own number stays exactly where it was, and the regions themselves don't change. A side
  with no room for a number anywhere keeps none, rather than one written over the lines.
- The benchmark reports **unnumbered sides**: sides of a region that read as separate regions and carry no number of
  their region, measured independently of the pipeline.

## [1.0.5] - 2026-11-22

### Fixed

- Two tests failed with OpenCV 5.1, which the test runs now install; the pages it makes are as good. One asked the
  boxes found round lines of lettering to cover the blank rows above the letters too, where 5.1's boxes start a
  fraction of a pixel lower: it now asks them to hold every pixel of the letters. The other, of an export rendered
  again where a number moves, relied on a number happening to move on one sample page, and none does with 5.1: it
  now moves one itself.

## [1.0.4] - 2026-10-22

### Changed

- The test suite runs on Linux and macOS as well as Windows, for every pull request and every push to `main`.

### Fixed

- A face test asked for at least five fewer regions where a face's tones are settled, a margin that only held on
  Windows; macOS (arm64) paints the lion slightly differently and settles three. It now asks for fewer.

## [1.0.3] - 2026-10-22

### Fixed

- The README banner and the social preview no longer stretch the lion sideways: the picture is cropped at the shape of
  the space it fills instead of being resized into it.

### Changed

- The README lists macOS and Linux as platforms, with how to run Tessellatum from source on them.

## [1.0.2] - 2026-10-12

### Fixed

- Two window tests no longer depend on timing: they hold the page being drawn at print size until they have checked
  it, rather than racing it. One of them failed on CI when the drawing stopped before the test looked.

## [1.0.1] - 2026-10-12

### Fixed

- Release notes keep their non-ASCII characters (such as "²" and "–"): the release workflow had them pass through a
  Windows console code page, which garbled them on the 1.0.0 release page (corrected there by hand).

## [1.0.0] - 2026-10-12

The first stable release: a desktop app that turns any picture into a printable paint-by-numbers page.

### Highlights

- **Every kind of picture.** Photographs, paintings, cartoons, comics and scans, each handled its own way: line art is
  drawn from its own ink lines and fill colors, photographs from their colors, with texture edges settled into shapes a
  brush can follow.
- **On-device perception.** Faces (YuNet, plus an LBP cascade for drawn faces), the salient subject (U²-Net) and lines of
  text (PP-OCR) are detected offline; faces and subjects get finer regions, and lettering is printed rather than
  painted.
- **Paintable by construction.** Physical rules on an A4 sheet: no part of a region narrower than the brush, no number
  under 3 pt or on a line, every boundary drawn exactly once, every two palette colors a set CIEDE2000 margin apart.
- **Five difficulty levels and 22 settings**, from Beginner (16 colors, a 1 mm brush) to Realistic (32 colors, a 0.5 mm
  brush), each setting in physical units with a tooltip.
- **Three versions of every page**: the page, the page painted in, and a tinted painting guide, in a zoomable preview
  that shows the page exactly as it prints.
- **Print output**: a 300 dpi PNG, or an A4 PDF of vector art with an embedded font, drawn from the very page the preview
  shows.
- **Fast enough to tune live**: a preview in about 1–3 s, from Numba-compiled kernels, multithreading and per-image
  caching.
- **Verified**: 1,220 automated tests and a benchmark harness that scores every version on speed and image quality.

### Distribution

- A standalone Windows build, attached to this release; no installer or Python needed.
- Continuous integration runs the test suite on every pull request.

Development before 1.0 (versions 0.1.0 to 0.1.56) is recorded in the
[pull requests](https://github.com/maximshilo/tessellatum/pulls?q=is%3Apr+is%3Amerged) and the git history.

[1.0.2]: https://github.com/maximshilo/tessellatum/releases/tag/v1.0.2
[1.0.1]: https://github.com/maximshilo/tessellatum/releases/tag/v1.0.1
[1.0.0]: https://github.com/maximshilo/tessellatum/releases/tag/v1.0.0
