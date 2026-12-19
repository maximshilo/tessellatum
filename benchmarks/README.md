# Benchmarks

Speed **and** quality benchmarks for the page-generation pipeline, so a change
can be judged on numbers: is it faster, and did the output get any worse?

What counts as a good page for each kind of image (photos, bold-line
cartoons, faces, text), and which metric checks each property against which
target, is specified in [`QUALITY_BENCHMARKS.md`](QUALITY_BENCHMARKS.md).
Where the pages stand against the baseline recorded before the quality work
began is in [`REPORT.md`](REPORT.md).

## Quick start

```
# Benchmark main and the current working tree (uncommitted changes included)
.venv\Scripts\python benchmarks\bench.py run main WORKTREE

# Compare result sets -- the first one is the reference
.venv\Scripts\python benchmarks\bench.py compare main-<commit> worktree-<commit>-dirty
```

Add `--stability` to `run` to also score how much a page changes with small changes to its picture (see
"Stability" below). Add `--holdout` to a change's last run, and only that one, to judge it on the holdout images
too (see "Holdout images" below).

Result sets land in `benchmarks/results/<label>/` (git-ignored). Labels default
to `<ref>-<commit>` or `worktree-<commit>[-dirty]`; name your own with
`TARGET=LABEL`, e.g. `run WORKTREE=try-smaller-kernel`.

## How it works

`run` benchmarks each **target** -- any git ref (extracted with `git archive`,
so your checkout is left alone) or `WORKTREE` -- over every combination of
images x presets x output sizes:

- Each case runs in a **fresh Python process** with that version's `src/` on
  the path, so versions never share imports, caches or JIT state. Import time
  and first-run overhead are recorded separately from steady-state timings.
- `--warmup` unmeasured runs (default 1), then `--repeats` measured runs
  (default 3); the median is reported. Every run gets a fresh copy of the
  image, so caching inside the pipeline can't turn repeats into cache hits.
  That includes the region stage, cached from 1.1.16 (`_page_regions`, keyed by
  the page's size, the difficulty, the handling and the paper): a timed run
  always builds its regions, and `build_regions` and the stages after it are
  still called from `pipeline`'s module, where the wrappers below find them.
  The app's own stage timings come from `generate(..., stage_callback=...)`
  (`StageEvent`), not from this harness.
- Per-stage timings come from wrapping the stage functions that
  `tessellatum.core.pipeline.generate` calls: `resize_to_long_edge`,
  `detect_ink` (from 0.1.28), `quantize`, `build_regions`, `smooth_regions` (from
  0.1.37: the vote that settles the regions' edges on every picture but line art, and
  the region stage run again on its result), `extract_regions`, `render_page`,
  `render_legend`, `detect_faces` (from 0.1.33; until 0.1.33 it ran
  only when the analysis below is collected, so no timed run reached it; from 0.1.34
  it is on the page's path for every picture but line art), `detect_subject`
  (from 0.1.39, on the page's path for every picture but line art) and `detect_text`
  (from 0.1.40; until 0.1.41 it ran only when the analysis below is collected, so no
  timed run reached it; from 0.1.41 it is on the page's path for every picture). Keep
  those names
  if you restructure the pipeline, or update `PROBED_STAGES` in `bench_case.py`.
- Quality metrics read what the page is made of from the pipeline itself.
  `generate(..., collect_analysis=True)` returns it as `GeneratedPage.analysis`
  (`PageAnalysis` in `pipeline.py`):
  - the region map, each region's color and the palette, legend colors first;
  - the drawn regions, with their outlines and label points;
  - every number, with its font size and bounding box, and for a number written
    outside its region the leader line pointing into it;
  - the ink the lines (and, from 0.1.28, the printed ink) put on the page, 0
    solid and 255 bare paper, and the ink of the leader lines, the same way;
  - every line drawn, as a polyline;
  - whether the picture is line art, and the ink lines it was drawn with;
  - the ink the page prints (from 0.1.28: line art's own ink, printed solid,
    in no region; from 0.1.30 its thin parts lie in the regions whose paint
    goes over them; from 0.1.35 also the thin dark marks printed in the faces
    found on a picture that isn't line art, which lie in the regions around
    them; from 0.1.41 also the lettering in the lines of text found that is
    darker than halfway, which lies in the regions around it, and from 0.1.47
    the pixels the letters there cover at least half of) and the gray it
    prints in;
  - the faces the pipeline finds in the picture (from 0.1.33), with each one's
    box on the page, score and detector;
  - the picture's subject, as the pipeline finds it (from 0.1.39, on a picture
    that isn't line art);
  - the lines of text the pipeline finds in the picture (from 0.1.40), each a box
    turned to its line, on the page, with the network's score;
  - where the page prints those lines' lettering, and the ink it puts down
    there, 0 solid and 255 bare paper (from 0.1.41 as it looks, from 0.1.47
    the letters alone);
  - where a region may be half the difficulty's smallest, each of its pixels
    there counting twice towards it (from 0.1.34: the faces found, on a picture
    that isn't line art; from 0.1.39 the subject too).

  The timed runs don't collect it, as in the app. One more run after them
  does, and its page must match theirs for the case to count as
  deterministic. Versions from before 0.1.10 have no analysis; the stage
  wrappers capture the region map, palette and regions for them instead.
  Versions from before 0.1.12 don't list their lines, so the harness rebuilds
  them as the outline of every drawn region, which is what those versions draw.
  `case.json` records which source was used under `scored_from` (`analysis`
  or `probe`).
- Cases exceeding `--timeout` (default 30 min) are killed and recorded as
  timeouts; speedups against them are reported as lower bounds.

Defaults: every image in `tests/sample_images/`, the five presets
Beginner/Easy/Medium/Hard/Realistic (from 0.1.52; Easy/Medium/Hard before, so a
version older than that has no Beginner or Realistic, and its Easy, Medium and
Hard are other settings than 0.1.52's), at preview size: `--long-edge preview`,
which asks each version for the page its app previews -- from 0.1.56 the page at
its working size (`pipeline.working_long_edge`: where the level's brush is 4 px
across, at least 1100 px, at most 300 dpi, and until 1.0.9 at most the picture's
own size), before that 1100 px. `--long-edge print` asks for the page its app
exports: the size it lays the page out at to print (`pipeline.export_long_edge`;
from 1.0.10 300 dpi on the paper whatever the picture's size, before that at most
the picture's own). A case's `long_edge` records the size asked of the pipeline, and
`asked_long_edge` how it was asked (`preview`, `print`, or a size). Until 0.1.55 the
default was 1100 px. `--long-edge 1100` still asks for an 1100 px page, which
from 0.1.56 is the app's preview only where the level's brush needs no more
pixels: at Max, at Beginner but on pictures longer than about 3:2 (up to
1108 px), and on pictures no larger than 1100 px. `--presets Max` adds the
setting every version is compared at; `--long-edge preview 2400` adds export
size; `--threads N` caps worker threads to test scaling; `--category face text` runs
only the images in those categories (see the image manifest below); `--paper A3` or
`A2` makes every page for that sheet and measures its millimeters and points there
(from 1.0.9; the preview size follows the sheet, `2400` stays 2400 px).
`--background Simpler` or `Simplest` makes every page with that Background choice
(from 2.0.12): the regions outside the faces and subject found at least twice or
four times the smallest. Compare such a run with an "As is" run of the same
version for what the choice does; a version without it fails each case, saying so.
`--background "Leave blank"` (from 2.0.63) paints the subject alone, its background
left as paper: the fidelity metrics then count the background as missed, and so do
`subject ΔE00`/`SSIM` and the face metrics where their outline or box takes in some
background, so its verdict against an "As is" run says little. Compare the subject
there by the columns scored on the exact masks (from 2.0.67): `subject ΔE00, exact`,
`subject SSIM, exact`, `face ΔE00 in subject` and `face SSIM in subject`; and check
`Leave blank misjudged`, each page left blank or kept as the manifest's `leave_blank`
expects (`case.json` also has `left_blank` and the notice's code, `blank_notice`).
Against another Leave blank run, every column compares as usual. It needs the subject
model (`tessellatum-cli models download`); without it each page is made as is. A git
ref's run is given the checkout's downloaded models (they're git-ignored, so its
archive has none; from 2.0.84), so both sides of a comparison make their pages with
the same model.
`--look Grays` (from 2.0.70) makes every page in that Look and scores it against the
picture in the same look: a gray page against the picture in colors would be all
error. Compare such a run with a Colors run of the same version for what the look
does to the regions, the numbers and the palette; a version without it fails each
case, saying so.
`--make "Stained glass"` (from 2.0.114; also `"Faux stained glass"` and `"Punch needle"`) makes every page with
that Make choice and scores it as any page: against the picture, and by the pieces that can't be cut (below). A glass
page holds every piece to what a glazier can cut (10 mm wide, 400 mm², no deep inside curve), so it is a coarser page
than the same difficulty's paint-by-numbers page by design: read its ΔE00 and its region count against the other
makes at the same level, not against the preset's own page, and a version without Make fails each case, saying so.

A preset named with `-PaintsN` (from 1.0.19), say `Medium-Paints24`, is that
preset with its colors chosen from N synthetic paints, as the app's Colors from:
My paints does: `bench_case.synthetic_paints(N)`, spread over the sRGB gamut by
farthest-point sampling in CIELAB over a 9-level grid, from black, the same set
every time. Versions before 1.0.19 can't make such a page: the case fails, saying so.
Its ΔE00 measures how well that set covers the picture, so compare it with the
same set's on another version, not with the preset's own palette.
From 1.0.21, `-Kit<Key>` (say `Medium-KitPrimaries`) makes it from one of the
app's sample kits (`paint_kits.KITS`: Acrylics, Primaries, Pencils, Earth,
Grays), and either suffix followed by `-Mix` (`Medium-Paints24-Mix`,
`Medium-KitEarth-Mix`) also lets the palette take colors mixed from two of the
paints, as the app's Mix colors from my paints does; `case.json` then counts the
legend's mixed colors under `mixed_colors`. Versions before 1.0.21 can't make
those pages.

`Max` is the setting the version's own `difficulty.finest_params()` gives:
from 0.1.26, 40 colors, regions of at least 30 mm² on paper, no smoothing,
the 3 mm brush and 10 ΔE00 (from 0.1.52 spelled out; before, every other
setting at its default). Until 0.1.48 that was the finest page the Custom
sliders allowed; from 0.1.49 the sliders reach further (a finer brush, closer
colors, smaller regions), from 0.1.52 the presets too, and `Max` stays where it
was, so that result sets of every version compare at it. Its pages still
change with the default style: from 0.1.52 they print 0.2 mm lines and
numbers down to 3 pt. Older versions don't have that function,
and their sliders stopped at 40 colors, 0.0002 of the image and no smoothing,
which is what they get. `case.json` records the settings a case ran with under `params`,
with the version's own field names.

Every case is drawn as the app draws a page by default: in the default
`PageStyle` (0.2 mm lines and numbers down to 3 pt from 0.1.52, 0.3 mm and 6 pt
before; D-030's grays) and with every step of the pipeline's
`Handling` on -- line art, the detail on faces and the subject, the text. From
0.1.43 the app lets the user change both; the harness measures the defaults.

## Smoke test

The **benchmark** workflow (`.github/workflows/benchmark.yml`, from 2.0.98) runs a small benchmark on Linux for every
pull request and push to `main` that touches `src/`, `benchmarks/`, the sample images or `pyproject.toml`, in a few
minutes:

- the cat's face (a photograph, with a face and a subject) and the bold-line girl (line art) at Medium, preview size,
  As is, and the cat's face again with Leave blank, one run each, untimed;
- `smoke.py check`: every quality metric with a tolerance (the report's columns with a `sigma`) within its tolerance of
  the number committed in `benchmarks/smoke.json`: three times its measured noise at the case's size, as the
  verdict's regressions are judged, a share of the number for a relative metric. Metrics that only inform are left
  out;
- `smoke.py same`: the Leave blank page made from the checkout and from the same commit as a git ref (`HEAD`, through
  `git archive`) must be the same page, byte for byte. A ref's run once lacked the git-ignored cut-out model (fixed in
  2.0.84), so its Leave blank pages left nothing blank and every comparison against it measured that.

The numbers are the Linux runner's own. Pages made on Windows or macOS differ a little from Linux's (the photograph's
by a few thousandths in ΔE00, its Leave blank page more, since ONNX Runtime's arithmetic for the cut-out isn't the
same on every processor and system; the line art not at all), enough to miss a count whose tolerance is 0. So a
change meant to alter these pages records the runner's numbers: when the check fails, the workflow uploads its pages
and the numbers it measured (`benchmark-smoke`, its `smoke.json`); look at the pages, then commit that `smoke.json`
as `benchmarks/smoke.json` in the same pull request:

```
gh run download <run id> -n benchmark-smoke -D smoke-artifact
copy smoke-artifact\smoke.json benchmarks\smoke.json
```

`smoke.py record SET ...` writes the numbers of result sets made anywhere, for a check run on the same system. It is
a smoke test, not the benchmark: two images can't show a regression the 22 would, and a change to the pipeline is
still benchmarked in full against the branch it merges into.

## Holdout images

Every change to the pipeline has been tuned on the images in `tests/sample_images/`: a threshold, a weight or a
rule is kept when their pages get better. Over many changes that can fit the pipeline to those pictures rather
than to pictures in general, and their numbers alone can't show it. `tests/sample_images/holdout/` (from 2.0.101)
holds ten more images of the same kinds that no tuning has looked at: a group portrait, a cat, a sea cliff, a
street of townhouses, a still life in low light, a painting, a cartoon, a hand-colored comic page, a lettered
poster and snowy slopes with little contrast. They have their own `manifest.json` and `subjects/` masks, annotated
as the others are, and their sources and licenses are in `tests/sample_images/SOURCES.md`.

- `run` leaves them out, and `run --holdout` adds them. Each case records its `set`, `tuned` or `holdout`, and the
  verdict judges the two sets apart: a regression shows in the set it happens in, and isn't averaged away.
- **The rule: tuning never looks at the holdout pages.** While a change is tried and tuned, benchmark without
  `--holdout`. Run it once, on the change as it will be merged, for its pull request's verdict.
- If the holdout pages get worse where the tuned ones got better, the change is likely fitted to the tuned images:
  go back to them, or say so in the pull request. Don't tune on the holdout to make it pass.
- An image never moves from the holdout to the tuned images to make a regression go away. Once the holdout has
  been looked at too often to be new, add images to it, under the same rules.

## Image manifest

`tests/sample_images/manifest.json` records what each benchmark image is and
where its important parts are, so metrics that need that (faces, text, line
art) know what to score. `run` stores each image's categories with its cases,
and the report groups cases by category.

Images that exist only in your checkout get their entries in a git-ignored
`manifest.local.json` next to `manifest.json`, with the same schema. Its
entries are added to the committed ones, and replace committed entries of the
same name. `tests/test_bench_manifest.py` fails if an image in
`tests/sample_images/` or `tests/sample_images/holdout/` (which has its own
`manifest.json`) has no entry, a size that doesn't match its file, or lacks
an annotation its categories need.

To check annotations by eye, draw them onto copies of the images (written to
`benchmarks/results/annotations/`):

```
.venv\Scripts\python benchmarks\draw_annotations.py
```

### Schema (version 1)

Coordinates are pixels of the source file. A box is `[x, y, width, height]`,
with `x, y` its top-left corner.

```json
{
  "schema": 1,
  "images": {
    "m-cartoon-bold-lines-girl.png": {
      "size": [997, 1600],
      "categories": ["cartoon", "face"],
      "faces": [
        {"kind": "cartoon", "box": [140, 270, 690, 560],
         "features": [{"part": "eye", "box": [160, 410, 250, 225]}]}
      ],
      "text": [{"box": [10, 10, 200, 40], "string": "FIRST LINE\nSECOND LINE", "rotation": 0}],
      "flat_colors": ["#ffffff", "#ffdfc9"],
      "ink_colors": ["#000000"],
      "exact_colors": true,
      "areas": [{"kind": "gradient", "box": [0, 0, 997, 200]}],
      "subjects": [{"outline": [[120, 250], [870, 250], [900, 1600], [100, 1600]]}],
      "notes": "free text"
    }
  }
}
```

Only `size` and `categories` are required. The first category is the image's
primary one: the report's per-case tables list the image under it.

| category | the image | needs |
|---|---|---|
| `photo` | is a continuous-tone photograph | – |
| `cartoon` | is line art: dark ink lines around flat fills | `flat_colors` (2 or more) and `ink_colors` |
| `flat` | is flat fills without ink lines | `flat_colors` (2 or more) |
| `face` | has faces people will look at | `faces`, each with `features` |
| `text` | has readable text | `text` |
| `gradient` | has smooth gradients, e.g. sky or calm water | `areas` of kind `gradient` |
| `texture` | has fine texture, e.g. fur, foliage or ripples | `areas` of kind `texture` |

- **`size`** must match the file, so annotations can't silently go stale when
  an image is replaced.
- **`faces`**: `kind` is `human`, `animal` or `cartoon`. Each feature's `part`
  is `eye`, `nose` or `mouth`, and its box lies inside the face box.
- **`text`**: one block per sign, title or caption, in reading order.
  - `string` is the ground truth: lines separated by `\n`, plain ASCII
    punctuation (straight quotes, `-` for dashes).
  - `box` fits the lines tightly: the text metrics split it into that many lines
    of equal height.
  - `rotation` is how far the text is turned counterclockwise from upright, in
    degrees: `0`, `90` (reads bottom to top), `180` (upside down) or `270`.
  - Only text that reads clearly at full size is annotated. Lettering that's
    cut off, hidden or strongly slanted is left out and mentioned in `notes`.
- **`flat_colors`** are the artwork's fill colors and **`ink_colors`** its line
  colors, as `#rrggbb`; a color can't be both. For scans they are cluster
  centers of the printed colors, not exact values.
- **`exact_colors`** is `true` where the flat and ink colors are the file's own
  pixel values, as in digital artwork (the two bold-line PNGs and `scene.png`:
  81–100% of their pixels are exactly one of them). Scans leave it out, which
  means `false`.
- **`leave_blank`** says what Background: Leave blank should do with the image:
  `true` where it has one clear subject to cut out (every image with an exact
  mask), `false` where it should keep the background as is (no subject stands
  out, or line art). Left out where neither is clearly right (`scene.png`).
- **`areas`** are boxes lying inside a gradient or a textured part of the
  image. Gradient slivers score the gradient areas; no metric reads the
  texture areas yet.
- **`subjects`** outline what the picture is of -- a person, an animal, a
  building -- as polygons of `[x, y]` points (at least 3, integers, on or
  inside the image's edge; a pixel's corner at whole numbers). A pixel is the
  subject's when its middle lies inside an outline by the even-odd rule, on a
  left or top edge included, as a box holds its left and top edges; the rest of
  the page is background. Only pictures with one clear subject have them: the
  Vermeer, the Velázquez, the cat, the lion (its mane too; its background is the
  ground), the palace in Palermo (to the tops of the cars parked before it), the
  Swiss castle (its buildings and the trees between them), and from 2.0.6 the
  three portraits (the 1909 lock keeper without the pole he holds), the dog, the
  roses (to the lowest bloom) and the fruit. The sunset, Times Square, the
  forest valley, the brick front and the lantern at dusk have no one subject,
  and line art's background is bare paper. The
  outlines were traced by GrabCut from a rough polygon drawn by hand at 800 px,
  simplified to within 1.5 px there, and checked by eye.

  An outline says *what* the subject is, loosely (it takes in the gap between
  an arm and a body). From 2.0.61 each outlined image also has an **exact
  subject mask**, `subjects/<image stem>.png` beside it: 8-bit gray at the
  image's size, 255 subject, 0 background, 128 **void** (not scored, as in
  PASCAL VOC: an edge no eye can place, such as dark hair on a dark ground,
  the lion's mane, the lock keeper's pole). `make_subject_masks.py` makes them:
  inside an outline, subject where either of two reference subject models
  (IS-Net general-use, BiRefNet-lite; fetched by hand, SHA-256 pinned, neither
  shipped) finds it; around it, a band 2% of the diagonal wide, only where both
  do; then the corrections of a check by eye of every mask against its picture
  (`subject_mask_corrections.json`). Scored by `bench_metrics.subject_mask_match`.

Code reads the manifest with `bench_manifest.load_directory(images_dir)` or
`bench_manifest.find_image(path)`; `ImageInfo.scaled_to((width, height))`
converts the annotations to an output size.

## Print scale

Paintability is physical: a brush needs a region a few millimeters wide, and a
number has to be legible on paper. So paintability thresholds are set in
millimeters and points, and converted to pixels for each output image by the
print-size model in `src/tessellatum/core/print_size.py`. The harness loads that
file from its own checkout (`bench_metrics.print_size`), not from the version
being measured, so every version is judged at the same scale, including
versions older than the model. It loads `src/tessellatum/core/measures.py` the
same way (`bench_metrics.measures`): the slivers, corners' tips, undersized and
unnumbered regions and the numbers' sizes are measured there, by the functions
the app's Analysis page shows, so the app and the benchmark judge a page alike.

- **Paper:** A4, 210 × 297 mm, with 10 mm margins, leaving a 190 × 277 mm
  printable area. Print resolution 300 dpi.
- **Placement:** the page prints on a sheet of its own (the legend gets
  another), scaled to fill the printable area with its aspect ratio kept, on a
  landscape sheet if the image is wider than tall. Its physical size depends
  only on its shape, so the preview and the export of an image are judged at
  the same physical size.
- **Label size** is the font size (the em) in points. A digit is about 0.73 em
  tall in the default font.

A page is held to its own settings (from 0.1.49 a version sets them): the
paintable width is its difficulty's brush, the smallest number its style's,
and the palette's margin its difficulty's; `case.json` records them in
`quality` as `brush_mm`, `label_floor_pt` and `palette_margin_de00`. A version
that sets none is held to the 3 mm brush, 6 pt and 10 ΔE00 every page had
until then (`bench_metrics.PAINTABLE_WIDTH_MM`, `LABEL_MIN_PT`,
`PALETTE_MIN_DE00`; see `bench_case.page_limits`). At Realistic and at Max:

| threshold | print size | 825 × 1100 px (3:4) | 1800 × 2400 px (3:4) | at 300 dpi |
|---|---|---|---|---|
| paintable width, Realistic | ≥ 0.5 mm | 2.2 px | 4.7 px | 5.9 px |
| paintable width, Max | ≥ 3 mm | 13 px | 28 px | 35 px |
| region number | ≥ 3 pt | 4.6 px (10 px drawn) | 10 px (9.2 px laid out for the PDF, from 1.0.8) | 12.5 px |
| outline | ≈ 0.2 mm | 0.87 px (drawn at the floor) | 1.9 px | 2.4 px |

`print_scale((width, height))` gives an output image's scale: `px_per_mm`,
`px_per_pt`, `dpi`, `printed_size_mm` and `landscape`, plus the conversions
`mm_to_px`, `pt_to_px`, `mm2_to_px`, `px_to_mm` and `px_to_pt`. Each case's
`case.json` records it under `print`.

Until 1.0.9 the pipeline never upscaled, so a small source printed at a low
resolution: `scene.png` (600 × 450 px) came out at 60 dpi, where a 0.2 mm line is
less than a pixel wide. From 1.0.10 a page is made at its working size from the
picture scaled up (bicubic) where it has fewer pixels, and laid out to print at 300
dpi on its paper; a size asked for is still the size the page comes out at.

From 0.1.43 the app exports at 300 dpi on A4: at the long edge that fills the
printable area at 300 dpi, 2244–3272 px by the image's shape
(`print_size.long_edge_at_dpi`), or at the image's own size where that is less
(`pipeline.export_long_edge`). Every benchmark image is at most 2048 px, under
its 300 dpi size, so the app exports each at its own size: the page the
harness's export cases (2400 px asked for) measure. Until 0.1.42 the app
exported at 2400 px, which for these images was the same page.

From 0.1.53 an export is its preview's page, drawn at that size
(`pipeline.draw_page`): a page asked for at more than the preview's 1100 px is
made at 1100 px and drawn at the size asked for. From 0.1.56 it is made at its
working size instead (`pipeline.working_long_edge`): where its level's brush is
4 px across on paper (the app's *pixels across the brush*), at least 1100 px and
at most the picture's own size or 300 dpi, so about 1100 px on a 3:2 picture at
Beginner and 2200 px at Realistic; and a page asked for at that size or less is
made where it is asked for. Every benchmark image is at most 2048 px, so at the
finer levels an export case is the page made at the image's own size, the
preview's. Its regions are filled inside
their outlines smoothed as the lines are, scaled; its lines are the preview's,
scaled; its printed ink is filled inside its own smoothed outline; a dot of line
goes wherever the regions and the lines still part by a pixel, so every region
stays closed; the letters in the lines of text are taken again from the picture
at that size; and the numbers are placed again there, as small as the style
lets them print. So an export has its preview's regions, colors and legend, and
the export cases measure the preview's page at print size. Until 0.1.52 an
export was made again from the picture at its own size, with regions, colors and
numbers of its own: a photograph's had a median 0.90 of its preview's regions
at the five levels (0.85 at Realistic).

From 1.0.10 every export is laid out once at 300 dpi on its paper, whatever the
picture's size (`--long-edge print`), and the PDF and the PNG are both drawn from
that layout: the PNG is the PDF's page rendered in pixels (`export.rasterize`), so
the export cases (laid out with `vector=True`) measure both. Against 1.0.9, a print
case compares the page laid out at 300 dpi with one at the picture's own size.

From 1.0.8 the export cases measure the page as its PDF lays it out
(`generate(..., vector=True)`, which the harness passes to a version that takes
it): its regions are the same, and its numbers are placed again for vectors, at
any fraction of a pixel and as small as the style asks (`labels.min_font_size`
with `exact`), with no 10 px floor. The PNG's page is laid out as before, so a
version from 1.0.8 against an older one compares the PDF's numbers with the
older export's; the preview cases are unaffected.

Two metrics read such a page differently from one made at its own size.
Jaggedness and lines per boundary (clear) look for the junctions where three
regions meet at a pixel's corner, and regions filled inside smoothed outlines
meet at fewer of those corners than a pixel map's staircase does, so near a
junction the metrics read the lines ending there as turns and as doubled
lines. The lion's export at Realistic reads 1.21 and 1.34; with its preview's
junctions scaled up (and the 2.5 px clearance scaled with them), 1.14, its
preview's own, and 1.005.

From 0.1.44 the PDF draws that page again as vector art, from what it was drawn
from (`GeneratedPage.drawing`): its lines as paths at the width asked for, never
widened to a pixel, its numbers as text in the page's own font, the ink it prints
as the outline of its pixels, and its lettering as an image at its resolution
(from 0.1.47 as the letters' outline, traced between the pixels: the PDF holds
no image).
From 0.1.45 the ink's outline is smoothed off its pixels' staircase
(`core/ink_outline.py`), each point held within half a pixel of where it was
traced, so that every pixel's middle stays on its own side of it and nothing the
page joins or keeps apart is broken or run together.
The harness measures the raster page, which is unchanged; `tests/test_export.py`
reads the PDF back and checks it against the raster page and the asked-for width,
and that at 300 dpi its ink and paper are in the pieces the page's are.

## Quality metrics

Absolute metrics, per result. Fidelity is scored on the *finished painting*
(every region filled with its legend color, and what the page prints kept as it
is: the printed ink -- line art's, from 0.1.35 the detail marks in a face, and from
0.1.41 the lettering -- in its gray, the lettering in its own tone, bare paper white)
against the source
image at output size; a page larger than its source (from 1.0.10, made of the picture scaled up)
is scored at the source's size, its painting area-averaged down to it (`painting_at`). Paintability is scored on the region map and the numbers, at print size
(see "Print scale" above). Line quality is scored on the lines drawn, the region
map and the source image, and the palette on the legend's colors. Line art, faces,
text and gradients are also scored against the image's manifest entry: on how the page keeps
the artwork's ink lines and flat colors, on how the painting matches inside the faces
and whether their features survive, on whether OCR still reads the text, and on
whether a brush can paint the bands a gradient breaks into:

| metric | meaning | better |
|---|---|---|
| ΔE00 mean / p95 | CIEDE2000 color error between painting and source | lower |
| SSIM | structural similarity of luma between painting and source | higher |
| vivid ΔE00 | ΔE00 mean over the source's most colorful tenth of pixels: the 10% with the highest CIELAB chroma among those at least L* 15, whose chroma isn't mostly noise (from 1.0.16) | lower |
| S-CIELAB ΔE00 | ΔE00 mean between painting and source as the eye sees them from 40 cm (`bench_metrics.SCIELAB_VIEWING_MM`), at the page's print scale: S-CIELAB (Zhang & Wandell) blurs both in an opponent space, lightness by a sum of three Gaussians and the red-green and blue-yellow channels by two each, much wider, then takes CIEDE2000. The matrix and the filters are the original MATLAB code's (`cmatrix.m`, `separableFilters.m`); the Gaussians are the continuous ones at the page's own pixels, reaching about a degree, with reflected borders, where the original upsamples to 224 samples per degree. Scored on the page at its own size, as the subject is. `case.json` also has it inside the subject's outline, as `subject_scielab_de00_mean` (from 1.0.16) | informational |
| labeled area | share of the area to paint (the regions: the page less what it prints, but for the thin ink paint goes over from 0.1.30) inside regions that carry a number | higher |
| unlabeled | regions without a number | lower (0) |
| slivers | share of the page a round brush as wide as the page's own (3 mm until 0.1.48) can't paint without crossing into another region, but for the points of corners down to 20° (from 0.1.50); `case.json` also records the share of the page in those points, as `corner_tip_fraction` | lower |
| gradient slivers | the same share of the image's gradient areas, where a gradient breaking into thin bands would show; `case.json` also records the largest share inside one area, as `gradient_sliver_fraction_max` | lower |
| uncuttable | share of the page's regions a glazier couldn't cut from a sheet, by the default cutting rules (a deep inside curve, deeper than half its opening, or a hole with another piece in it); `case.json` also records their count, as `uncuttable_pieces` (from 2.0.114, on every page, so a paint-by-numbers page is judged against the pages made as glass) | lower (0 on a page made as Stained glass) |
| bands | regions no brush twice the page's own wide fits in, and at least 4 times as long as they are wide: the shape of the bands a gradient breaks into; `case.json` also records their share of the page, as `band_area_fraction` | informational |
| labels too small | share of numbers printing smaller than the page's smallest number (6 pt until 0.1.48; "labels < 6 pt" until 0.1.51); `case.json` also records the smallest, as `min_label_pt` | lower (0) |
| labels on lines | numbers with any ink of a line in their box: of the page's lines, or of the leader lines that point a number into its region | lower (0) |
| overlapping labels | numbers whose box overlaps another number's | lower (0) |
| leaders | numbers written outside their region, with a leader pointing in | informational |
| difficulty | how hard the page is to paint, 1 to 10, as the app's page facts score it (`core/page_facts.py`: colors, the median region on paper, the share of numbers on leaders; from 2.0.39); `case.json` also has the value it is rounded from, `difficulty_value` | informational |
| compactness p10 / median | 4πA/P² over the regions: 1 for a disk, lower for stretched or ragged ones | higher |
| lines per boundary | lines drawn along each boundary between two regions; `case.json` also records the shares with two or more (`doubled_boundary_fraction`) and with none (`undrawn_boundary_fraction`) | 1 |
| lines per boundary (clear) | the same, over the boundary clear of junctions, where the count means what it says; `case.json` also records how much of the boundary that is, as `clear_boundary_fraction` | 1 |
| unenclosed | share of the page in a white area covering more than one region: where two regions' paint would run together; `case.json` also records how many such areas there are (`unenclosed_areas`), and how many regions the lines pinch into more than one white piece (`split_regions`) | lower (0) |
| same-color boundary | share of the boundary length that lies between two regions of the same color | lower (0) |
| jaggedness | length of the drawn lines over their length with wiggles under 0.5 mm smoothed away | lower (1) |
| edge F1 | how well region boundaries and the source's edges line up, within 0.5 mm; `case.json` also records `edge_precision` and `edge_recall` | higher |
| color margin | the page's color margin, which the palette min is held to (10 ΔE00 where a version sets none) | informational |
| palette min ΔE00 | smallest CIEDE2000 color difference between two colors on the legend | higher (≥ the color margin) |
| close color pairs | pairs of legend colors that differ by less than the page's color margin ("color pairs < 10 ΔE00" until 0.1.51) | lower (0) |
| printed min ΔE00 | smallest difference between two legend colors as printed: CIEDE2000 after black point compensation to a paper black of L* 25 (`bench_metrics.PAPER_BLACK_LSTAR`, the same for every version and setting), divided by the share two grays at L* 50 and 54 keep, and never more than the CIEDE2000 on screen (from 1.0.16; its target moved to the held pairs in 2.0.10) | higher |
| printed min ΔE00, held pairs | the printed min over the pairs the pipeline holds to the printed margin (from 2.0.10): none on line art, which keeps the artist's colors, and no pair with a legend color more than half of whose pixels lie in the faces and the subject found (`bench_metrics.kept_for_detail`, read from the regions' colors), which keeps the screen's margin (palette-focus D-004) | higher (≥ the color margin, on pages made for paper: not `-Screen` presets or Max) |
| printed close pairs | pairs of legend colors closer than the page's color margin as printed (from 1.0.16) | lower (0) |
| pairs kept for faces and subject | legend pairs with a color kept for the faces and the subject (`kept_pairs`; from 2.0.10), which the held target leaves out | informational |
| colors < L* 25, colors > L* 90 | legend colors near black and near white (`dark_legend_colors`, `light_legend_colors`; from 1.0.16) | informational |
| ink line F1 | how well drawn lines, and the centerlines of the ink the page prints, run down the middle of the artwork's ink lines, within 0.5 mm; `case.json` also records `ink_line_precision` and `ink_line_recall` | higher |
| ink printed recall / precision | on line art, how much of the artwork's ink lines the page prints, and how much of what it prints is the artwork's ink, each pixel within 0.5 mm (from 0.1.28); `case.json` also records `ink_print_f1` | higher |
| tubes | regions at least half made of the artwork's ink lines | lower (0) |
| ink in shapes < 5 mm | share of the ink lines lying in parts of regions narrower than 5 mm: ink to paint instead of print | lower (0) |
| flat colors ΔE00 | mean CIEDE2000 from each of the artwork's flat colors to the nearest legend color; `case.json` also records the largest, as `flat_color_de00_max`, the lowest a legend of the difficulty's color count could reach, as `flat_color_de00_best`, and whether the manifest's colors are exact, as `flat_color_reference_exact` | lower |
| ink found | share of the page the pipeline takes for the artwork's ink lines (from 0.1.27; printed from 0.1.28) | informational |
| ink found recall / precision | on line art, how much of the artwork's ink lines the pipeline found, and how much of what it found is on them, each within 0.5 mm; `case.json` also records `ink_found_f1`, and whether the manifest's colors are exact as `ink_reference_exact` | higher |
| stray ink | the share of the page found to be ink lines on a picture that isn't line art | lower (0) |
| faces found | how many faces the pipeline finds in the picture (from 0.1.33); `case.json` lists them under `found_faces` | informational |
| face found recall | share of the image's annotated faces the pipeline finds; `case.json` gives each one's best match under `face_matches` | higher (1) |
| stray faces | faces found that are on none of the image's annotated faces | lower (0) |
| face ΔE00, face SSIM | ΔE00 mean and SSIM inside the image's face boxes | lower, higher |
| features lost | annotated eyes, noses and mouths the page no longer shows, as lines along their edges or as a region of their own; `case.json` also records the mean share of their edges drawn, as `feature_edge_recall`, and each feature's scores under `face_features` | lower (0) |
| labels on features | numbers overlapping a feature box | lower (0) |
| face regions | regions lying mostly inside the image's face boxes: what a face is painted in; `case.json` also records that count per 100 cm² of face on paper, as `face_regions_per_dm2` | informational |
| text lines found | how many lines of text the pipeline finds in the picture (from 0.1.40); `case.json` lists them under `found_text` | informational |
| text found recall | share of the pixels in the image's text boxes that lie in the text found; `case.json` gives each block's own share under `text_matches` | higher |
| stray text lines | lines of text found on an image without annotated text | lower (0) |
| subject ΔE00, subject SSIM | ΔE00 mean and SSIM on the image's subject, inside its outlines (from the manifest's `subjects`) | lower, higher |
| subject found IoU, subject cut off | the subject the pipeline found (`PageAnalysis.subject`), against the image's exact mask, void left out: overlap over union, and the share of the subject it misses; `case.json` also has the background it takes in as a share of the subject (`subject_found_islands`) and the F-measure of the two edges within 1% of the page's diagonal (`subject_found_edge_f`). From 2.0.61; it only informs until a version is held to it | informational |
| subject cut-out IoU | the subject cut out for Background: Leave blank (`pipeline.detect_cutout`, BiRefNet-lite), against the same mask at the page's size; `case.json` also has its cut off, islands and edge F (`subject_cutout_*`). None where its model isn't downloaded (`tessellatum-cli models download`). From 2.0.62 | informational |
| subject ΔE00, exact; subject SSIM, exact | as subject ΔE00 and SSIM, on the exact mask's sure pixels (255) rather than the outline, which takes in some background. From 2.0.67 | lower, higher |
| face ΔE00 in subject, face SSIM in subject | as face ΔE00 and SSIM, on the face boxes' pixels inside the exact mask: what a page leaving its background blank paints of the face. From 2.0.67 | lower, higher |
| Leave blank misjudged | on a page asked to leave its background blank, 1 where it did and the manifest's `leave_blank` says it shouldn't, or the other way round. From 2.0.67 | lower (0) |
| subject detail | how many times denser the subject's regions are than the background's, per area on paper, each region counted by its share of each; `case.json` also records both, as `subject_density` and `background_density` (regions per 100 cm²), and the ratio as `subject_density_ratio`. A subject in front of a plain wall is many times denser on any page, so it only informs | informational |
| text CER source / page / painting | character error rate of OCR inside the image's text boxes, against their annotated text: on the source (how much OCR reads there at all), the page and the painting; `case.json` records the OCR engine under `ocr`, and what it read in each block under `text_blocks` | lower (0) |
| labels on text | numbers overlapping a text box | lower (0) |
| undersized | regions still below the difficulty's minimum size that another region touches, so that they had a neighbor to merge into; a pixel in the faces and subject found counts toward it as many times as the version's pipeline counts it (from 0.1.34, twice until it was a setting, Face and subject detail, 4 in every preset since), and one outside them a half or a quarter with a simpler Background (from 2.0.12) | lower (0) |
| colors, regions, ink | how many colors the legend lists, which is fewer than the difficulty asked for wherever colors had to be merged to keep the palette apart; the region count; and how much of the page the lines and numbers cover in ink (a pixel counts by how far it is from bare paper) | informational |
| background regions | regions with no pixel inside a face box, the image's annotated faces' or the faces the pipeline found: where the page's detail for its faces should add nothing; every region on an image without faces | informational |

How the paintability metrics are defined:

- **Slivers.** The brush is the disk of pixels within half the paintable width
  of a pixel center. A pixel is paintable if the brush fits entirely inside the
  pixel's region somewhere that covers it: the region's morphological opening
  by that disk. The page edge counts as a boundary.
  - Thin parts of regions are slivers. Until 0.1.50 so were the corners a
    round brush can't reach -- a square region lost a few pixels at each
    corner -- but a painter fills a corner's point with the brush's tip, and
    from 0.1.50 the pipeline can keep the points of corners (its sharpest
    corner setting, off by default; see `regions.CornerRule`). So slivers
    leave out the points of corners down to 20° wherever a page has them
    (`bench_metrics.corner_tips`), by the pipeline's rule for which pieces of
    a region beyond its brush are corners. Such a piece meets what its brush
    reaches along one stretch at least half the brush long (not none, nor two
    as a neck or a channel does), and is no deeper -- its area over that
    stretch -- and no longer -- its farthest pixel from it -- than the point
    of a 20° corner, give or take 20% for the pixel grid; and no other such
    piece's middle lies within a brush's width of its own, where a ragged
    edge's spikes crowd. A strip, a needle or a neck is no corner. The points
    are measured on the page as drawn, whatever the pipeline kept, so they
    count for a version before 0.1.50 too, and for a page drawn with its
    corners rounded: a rounded corner has no point left to leave out. The
    harness measures a piece's length in a straight line and in a box round
    it, the pipeline along a path through it: on the lion, the Swiss castle
    and the cartoon girl at Hard, preview and export, the two leave out the
    same share of the page to within 0.01 points.
  - The brush is an odd number of pixels across (13 px for a 13.2 px width,
    15 px for 14 px), so a bar is judged to within a pixel of the width.
  - On line art the brush goes wherever the region map puts the region. Until
    0.1.29 printed ink was in no region, a wall like any other boundary, so the
    gaps between hatching strokes were slivers. From 0.1.30 the paint goes over
    ink thinner than 1.5 mm (D-038): a stroke inside one region is part of it,
    and a thin line between two is shared down its middle with a seam a pixel
    wide in no region, as a page's own lines are on any other picture. Bold ink
    is still in no region.
  - **Gradient slivers** read the image's manifest `areas` of kind `gradient`,
    scaled to the page: the share of the pixels inside them that are slivers, a
    pixel counting once however many areas hold it, and inside where its middle
    is, as for the faces' boxes. Images without gradient areas get no value.
    T1.8's baseline, whose gradients broke into thin concentric bands, scores up
    to 26% in one of the sunset's areas (its sky at Max) and 22% in another (its
    lit water); the pages of 0.1.37 at most 0.47% in any area, and 0.30% over a
    page's areas together.
- **Bands** are regions shaped like the bands a gradient breaks into. A
  region's width is the widest brush that fits in it, as a brush fits for
  slivers: twice the largest distance from one of its pixels' middles to the
  middle of a pixel outside it (another region's, one in no region, or one just
  off the page). A band is a region no wider than twice the page's brush (6 mm
  at the 3 mm brush) -- no brush that wide fits -- whose area is at least 4 times its width squared, as a
  strip at least 4 times as long as it is wide. They only inform, since a thin
  streak of cloud is rightly a band too: over the 56 pages of the six
  photographs and the Vermeer, T1.8's baseline has 1,904 and the pages of 0.1.37
  have 28. A gradient broken into bands lays them side by side; of those 28,
  only three pairs touch, and they are things the picture shows: a castle's
  ledge and the pole on it, and at two presets a billboard's lit edge and the
  phone pictured beside it.
- **Unlabeled** regions are counted from the region map, so a region too small
  to get an outline counts too. Until 0.1.50 the pipeline numbered no region
  whose outline encloses no area -- a pixel, or a stroke a pixel wide, which
  only a brush under two pixels wide leaves (0.5 mm on a preview: Realistic's
  brush from 0.1.52); from 0.1.51 it numbers every region.
- **Label size** is each number's em size in points. Versions before 0.1.10
  don't report their numbers, so the harness rebuilds the sizes from the
  renderer's formula, which all of those versions share.
- **Labels on lines** reads the line layer (`PageAnalysis.outlines`) and, from
  0.1.25, the leaders' layer (`PageAnalysis.leaders`), as `unenclosed` reads
  them: any ink at all is a line, since the pale edge of an anti-aliased line
  is the line. A box covers every pixel it reaches into, so a number centred
  on a half pixel, as before 0.1.25, is judged by all the pixels its ink can
  touch. A number's own leader counts too: it should end short of the number.
  Versions before 0.1.10 report no line layer, and get no value.
- **Overlapping labels** compares the numbers' boxes pairwise; boxes that only
  touch don't overlap.
- **Compactness.** A is the region's pixel count. P, the boundary length
  including holes and the page edge, is estimated with the Cauchy–Crofton
  formula: from how often rows, columns and both diagonals of pixel centers
  cross the boundary.
  - Counting pixel edges instead would make diagonal boundaries √2 times too
    long.
  - A digital disk scores 0.94 at a radius of 10 px and 0.98 at 30 px. A
    square scores about 0.88 (exactly π/4 ≈ 0.79 in the continuous plane),
    whether upright or turned 45°.
  - Values are capped at 1, which the estimate exceeds for regions of a few
    pixels.

How the line metrics are defined:

- **Lines per boundary** reads the lines the renderer reports drawing
  (`PageAnalysis.strokes`), not the printed pixels. Two outlines drawn side by
  side merge into one thick band, which the pixels can't tell apart from a
  single thick line.
  - Boundaries are measured per pixel edge between two regions; the page edge
    doesn't count. A line runs along a pixel edge if its rasterized centerline
    passes through or next to (8-neighborhood) either of the edge's two pixels.
    It counts once however often it passes.
  - A renderer that outlines every region on its own scores 2 on a boundary
    between two regions. Around a region lying inside another it scores 1,
    because outlines don't trace holes.
  - Where a region is only 1–2 px wide, the lines on its two sides are within
    reach of each other, so even one line per boundary scores 2 or more there.
  - Line art's printed ink counts as in no region, as for tubes and ink in
    shapes: the page prints it rather than drawing it, and draws no line along
    it. From 0.1.31 two regions can meet under a stroke, where a hatched patch
    changes color, and a boundary crossing a stroke is drawn as two lines
    ending at it: read so, the ink ends the boundary there, as a junction does.
    On v0.1.30's line art, where no two regions ever met at printed ink, every
    count comes out the same either way; only `clear_boundary_fraction` falls,
    by 0.0001–0.03.
- **Lines per boundary (clear)** is the same count over the boundary more than
  2.5 px from a junction. Within that reach the count cannot tell one
  boundary's line from the lines of the boundaries that end at the junction, so
  it counts all of them however few a page draws.
  - The clearance is in pixels, not on paper, because it corrects for how a line
    is rounded onto the pixel grid: half a pixel from a crack to the center of
    the pixel beside it, one pixel (√2 at the corners) for the neighborhood the
    count reaches into, and half a pixel of rounding.
  - It is not a way round the doubling the metric is there to catch. Over the
    96 baseline cases, a renderer that outlines every region scores 1.183–2.000
    on it against 1.187–2.099 plain: the cut moves it by 0.029 on average and
    0.114 at worst, because doubling is everywhere on such a page and not only
    near junctions. On pages drawn one line per boundary the same cut is worth
    0.080 on average and 0.323 at worst. What it removes is the part no renderer
    can do anything about.
    (Those pages score below 2 for a separate reason the plain count shares:
    outlines don't trace holes, so a region lying inside another gets one line,
    which is why the line art at Easy scores 1.18–1.43 either way.)
  - `clear_boundary_fraction`, how much of the boundary is clear, falls as a
    page gets more regions: 95.5% on `scene.png` at Hard (7 regions), 75.1% on
    the lion at Max (778). That is why the plain count rises with region count
    however the page is drawn.
- **Unenclosed** area reads the page's line layer (`PageAnalysis.outlines`), not
  the lines' geometry: what is filled is pixels. Its white is split into
  4-connected areas, and an area covering more than one region is one the paint
  can run out of — a gap in the lines. Pixels in no region count as one more
  region, so a region is not allowed to leak into them either.
  - It is the flood-fill test in plain terms: fill the white from any point and
    you should never reach out of the region that point is in.
  - White is bare paper: any ink at all is a line, however faint. What the
    metric looks for is a gap where no line was drawn, and the pale edge of an
    anti-aliased line is the line, not a gap. On a page of solid black lines
    both readings give the same answer, so this is how every result set from
    0.1.10 on is scored.
  - `split_regions` counts the opposite fault, a region whose white the lines
    pinch into more than one piece where it is narrow. A line takes ink from
    each side of its crack, so a region much narrower than the line closes up.
    Those places are slivers already, so this only informs.
  - Versions before 0.1.10 report no line layer, and get no value.
- **Same-color boundary** estimates lengths as compactness does. Merging a small
  region into a neighbor can leave two regions of one color touching.
- **Jaggedness** smooths each drawn line along its length by a Gaussian of
  0.5 mm (2.0–2.4 px at preview size).
  - Lines are cut 0.5 mm short of junctions, where three regions meet or two
    regions meet the page edge, and where they run along the page edge. So the
    corners where lines meet don't count.
  - Each piece keeps its ends fixed. A closed line that meets no junction is
    smoothed all the way round.
  - The score is the pieces' total length over their total smoothed length, so
    longer lines weigh more.
  - At 2 px of smoothing, a straight line scores 1 and a staircase of 1 px steps
    √2 (1.414). A staircase of 20 px steps scores 1.063, a lone right angle with
    legs of about 30 and 40 px 1.018, and a circle of radius 50 px 1.0008.
- **Edge F1** compares the region boundaries, as `boundary_map` marks them, with
  the source's edges. On line art it compares the lines the page shows: the
  edges of the printed ink, and the region boundaries not under it. From 0.1.30
  a region's paint goes over thin ink, so a boundary can run down the middle of
  a line, or not run along a stroke at all; before, the two readings differ
  only by the ink's edge against bare paper, which the page shows as a line.
  - The edges come from Canny on the source at output size, in CIE Lab, after a
    Gaussian blur of 0.5 mm. Its thresholds are clean color steps of 5 and 10
    Lab units (L runs 0–100) in whichever channel changes most: a lightness step
    of 11 is an edge, and one of 9 isn't.
  - Precision is the share of boundary pixels within 0.5 mm of an edge: lines on
    real edges. Recall is the share of edge pixels within 0.5 mm of a boundary:
    real edges that got a line.
  - Softly shaded images have few edges, so the boundaries between the bands of
    a gradient count as off-edge.

How the palette metrics are defined:

- **Palette min ΔE00** and **color pairs** compare every two colors on the
  legend: the colors of the drawn regions, which the painter mixes. A color
  k-means found that no drawn region has isn't on the legend and doesn't count.
  Versions before 0.1.10 don't report their legend, so the harness rebuilds it
  from the drawn regions' colors.
- Colors are compared with CIEDE2000, after converting sRGB to CIE Lab (D65)
  exactly as the standards define it. Fidelity uses OpenCV's conversion, whose
  lookup tables put a color up to about 0.5 ΔE00 from its exact value; that
  averages out over an image, but not over a few colors near a threshold. The
  margin `QUALITY_BENCHMARKS.md` asks for is the page's own: 4 ΔE00 at every
  level from 0.1.52, 10 at Max and before.
- Every pair counts: five near-identical browns make 10 close pairs.
- Since 0.1.24 the pipeline keeps that margin itself, with its own copy of this
  math (`tessellatum.core.color`): the harness has to score versions that
  predate it, so the two cannot be one file. `tests/test_color.py` pins them to
  the same values, because a page is judged on the margin measured here.
- **Colors** is the legend's length, as the pipeline reports it
  (`GeneratedPage.num_colors_used`). It can be well below the difficulty's color
  count on an image whose colors crowd together; see D-031 in the plan.
- Whether the colors can be printed isn't checked. They are 8-bit sRGB, so they
  always display; which of them paper and ink can reproduce depends on the
  printer, and checking that needs its color profile.

How the line-art metrics are defined:

- They read the image's manifest entry: the ink metrics need its `ink_colors` and
  `flat_colors` (cartoons), flat colors ΔE00 its `flat_colors` (cartoons and flat
  art). Other images get no value.
- **Ink lines.** Every pixel of the source at output size takes the nearest of
  the manifest's flat and ink colors (CIEDE2000, exact Lab).
  - Anti-aliasing between two ink colors is ink too: mixes of every two ink
    colors, in sRGB steps of 1/8, count as ink colors, even where a flat color
    lies nearer.
  - Ink lines are the ink narrower than 5 mm. Parts of it a 5 mm disk fits into
    are fills drawn in an ink color.
  - The bold-line cartoons' outlines are 2–4 mm wide at print size, and their
    finer lines under 1 mm. On the two scans the manifest's colors are cluster
    centers of printed colors, so print texture and hatching turn into specks
    and short strokes of ink.
- **Ink line F1** compares the ink lines' centerlines (Zhang–Suen thinning) with
  the centers of the lines drawn, and with the centerlines of the ink the page
  prints (from 0.1.28), which is a line of its own.
  - Recall is the share of centerline pixels within 0.5 mm of a drawn line.
  - Precision is the share of drawn-line pixels on or within 0.5 mm of the ink
    lines that lie within 0.5 mm of a centerline. Lines away from the ink, such
    as those between two fills, don't count: a good page draws those too, and
    edge F1 judges them.
  - A page that draws its ink lines where they are scores 1. Before 0.1.28 the
    renderer made a bold ink line a region of its own, a tube, and outlined it
    along both edges, which lie more than 0.5 mm from its middle once it is wider
    than about 1 mm.
  - It no longer carries the plan's target (D-036). Once a page prints the ink
    itself, it compares two skeletons of wide shapes, which branch differently for
    masks that agree pixel for pixel, and the reference's own specks, pinholes
    and pleats put branches and loops into its skeleton: a page printing the ink
    it finds, 97% of the artwork's by pixel, scores 0.58–0.84 on the bold-line
    girl. The printed-ink metrics below carry the target instead.
- **Tubes** are regions at least half of whose pixels lie on ink lines.
- **Ink in shapes** also counts ink lines that became thin parts of bigger
  regions, as when they merge with a fill of the same color: the share of
  ink-line pixels in parts of regions a 5 mm disk doesn't fit into (the opening
  used for slivers). Ink lines along the edge of a wide region, or left out of
  every region, count for neither.
- Both read the ink the page prints as in no region: it is printed, not
  painted, even where a region's paint goes over it (from 0.1.30, thin ink).
  Before, printed ink was in no region anyway.
- **Flat colors ΔE00** takes each manifest flat color's CIEDE2000 difference to
  the nearest legend color (exact Lab), and averages them. At Easy the legend
  can have fewer colors than the artwork, so some flat colors have no close
  match.
  - The number on its own is not comparable between presets, or between two
    artworks of different richness, which is why the target is set from the
    floor beside it. **Flat colors ΔE00 best** is the lowest mean a legend of
    the difficulty's color count could reach on that artwork: the best set of
    the artwork's *own* flat colors, at most that many of them and no two
    closer than the margin the palette keeps (10 ΔE00 until 0.1.51; the page's
    own from 0.1.52). A page cannot do better without
    offering colors the artwork does not have, and no page can reach 0 where
    the artwork's own colors crowd closer than the margin (of the benchmark
    set: 13 of the bold-line girl's 15, 10 of the reaper's 14, 10 of the
    postcard's 12, 11 of the comics' 13, all 7 of `scene.png`'s).
  - It depends only on the image and the difficulty, never on the page, so it
    is the same number for every result set and the distance to it is
    comparable. Every set of up to that many colors is tried, not only the
    largest that keeps the margin: where the colors crowd, one color from the
    middle of a crowd can serve it better than two from its edges. Past 300,000
    sets of one size the search at that size is a greedy one improved by swaps,
    which no benchmark image comes near.

How the printed-ink metrics are defined:

- From 0.1.28 a line-art page prints its ink (`PageAnalysis.printed_ink`, in the
  gray `.ink_gray`): the ink lines it finds, and patches in the ink's own color
  it takes to be the ink running wider. None of it is in a region. Older
  versions get no value.
- **Ink printed recall** is the share of the artwork's ink-line pixels
  (`source_ink`) within 0.5 mm of a pixel printed: are its lines printed?
- **Ink printed precision** is the share of the pixels printed within 0.5 mm of
  the artwork's ink, in its ink colors however wide (`source_ink_colored`): is
  what the page prints the artwork's ink? A black blob where a bold outline runs
  wider than 5 mm is ink, not a line, and printing it is right.
- As for found ink, precision is only a target where the manifest's colors are
  exact; on the scans the manifest's colors miss much of the line work.

How the found-ink metrics are defined:

- From 0.1.27 the pipeline decides whether a picture is line art and, if it is,
  finds its ink lines without the manifest (`src/tessellatum/core/ink.py`), and
  reports both in its analysis payload (`PageAnalysis.line_art`, `.ink_lines`).
  `case.json` records the decision and the two measures behind it under
  `line_art`. Older versions get no value.
- **Ink found recall** and **precision** compare the pipeline's mask with the
  line-art metrics' own ink lines (`source_ink`), pixel by pixel: recall is the
  share of the artwork's ink-line pixels within 0.5 mm of a pixel found,
  precision the share of the pixels found within 0.5 mm of the artwork's. The
  tolerance forgives a line found a pixel wider or narrower, where an
  anti-aliased edge could go either way.
- Precision is only a target where the manifest's colors are exact
  (`exact_colors`). On a scan they are cluster centers of printed colors, and
  `source_ink` misses much of the line work: on the postcard at preview size it
  finds 4.3% of the page to be ink lines, the pipeline 18%, and the difference
  is wing ribs, hands and outlines drawn in ink the manifest's colors don't
  reach.
- **Stray ink** is ink found on an image whose manifest has no ink colors,
  where every pixel found is a mistake.

How the found-faces metrics are defined:

- From 0.1.33 the pipeline looks for faces (`src/tessellatum/core/faces.py`), once per
  picture, on it at preview size, and reports them in its analysis payload
  (`PageAnalysis.faces`) as boxes on the page. From 0.1.34 a picture that isn't line art
  lets a region inside them be half the difficulty's smallest (`PageAnalysis.detail`),
  from 0.1.35 prints the thin dark marks there (`PageAnalysis.printed_ink`), and from
  0.1.36 paints the regions lying mostly there in the palette colors nearest them,
  joining those a faint step in tone from a neighbor to it (`tones.py`).
  Older versions get no value.
- **Face found recall** reads the image's manifest `faces`, scaled to the page. An
  annotated face is found if at least 90% of its box lies inside one face found, and it
  is at least a third of that face's box. A detector may frame more than the face -- the
  cascade for drawn faces frames the whole head, hair and all, at about twice the face's
  area -- but not half the picture. Images without faces get no value.
- **Stray faces** counts the faces found that are on no annotated face: none of which is
  a third of their box. On an image without faces, every face found is stray.
- Faces narrower than 15 mm on paper are never reported, so the small faces of a crowd or
  a comic strip, which the manifest leaves unannotated, don't count as stray.
- `face_matches` in `case.json` gives each annotated face's kind and its best match: one
  it counts as found by, if any, else the one overlapping it most, with the share of the
  face it covers (`cover`), the share of its box that is the face (`share`), and their
  IoU.
- **Background regions** count the regions with no pixel inside a face box, annotated or
  found: a pixel is inside where its middle is, so a box found at another size covers the
  pixels it mostly covers. The faces found count too, because the page spends its detail
  on those, and a detector's box can reach past the annotated face (YuNet's on the lion
  does). A region straddling a box's edge is not background.

How the face metrics are defined:

- They read the image's manifest entry: its `faces`, each with a box and the boxes
  of its `features`, scaled to output size. Images without faces get no value.
- **Face ΔE00** and **face SSIM** average fidelity's ΔE00 and SSIM over the pixels
  inside any face box. A pixel's SSIM comes from the window centered on it, which
  reaches 5 px past the box.
- **Features lost.** A feature survives if the page still shows it, as lines or as a
  shape:
  - lines: at least 30% of the source's edges inside its box (found as for edge F1)
    lie within 0.5 mm of a drawn line or of the ink the page prints (line art's
    from 0.1.28, the detail marks in a face from 0.1.35). This share is the
    feature's edge recall;
  - a shape: a drawn region lying at least half inside the box covers at least a
    quarter of it. Edges in a textured box include the texture's: an eye outlined
    as a region of its own can still leave most of the fur's edges around it
    undrawn.
  - On the pages of the face images at 0.1.15, where the thresholds were set, the
    features that are gone score an edge recall of at most 0.182, with no region of
    their own; those still there score at least 0.411, or have a region covering at
    least 27.7% of their box.
- **Face regions** counts the regions with more than half their pixels inside the
  image's annotated face boxes (a pixel is inside where its middle is): the face's own
  regions, without the large ones around it that only reach into its box. A face should
  be a few large tones rather than blotches, so fewer is better as long as the face's
  fidelity and features hold, which is why it only informs. `face_regions_per_dm2`
  divides the count by the boxes' area on paper, in units of 100 cm², so that faces of
  different sizes compare: over the benchmark's three photographed and painted faces
  at 0.1.35, 6 to 51 per 100 cm².
- **Labels on features** counts the numbers whose text box overlaps a feature box. A
  number across two features counts once. Versions before 0.1.10 don't report where
  their numbers are, so the harness rebuilds each box as the renderer placed it: the
  number's text box in the default font, centered on the region's label point and
  kept on the page.

How the text metrics are defined:

- They read the image's manifest entry: its `text` blocks, scaled to output size.
  Images without text get no value.
- **OCR** is RapidOCR on ONNX Runtime, with the PP-OCRv6 recognition model its
  wheel ships (Apache-2.0). RapidOCR installs with the `dev` extra and ONNX Runtime
  with the app itself (from 0.1.40, which finds text with it), and nothing is
  downloaded at run time. `rapidocr` is pinned, because its models are the
  yardstick. Without them, the character error rates are blank and labels on text
  are still counted.
- **Reading a block.** OCR reads a block line by line, as many lines as its
  annotated text has, and recognizes each line without looking for text first:
  - the box is turned upright by its `rotation`, and scaled so that each line is
    48 px tall, whatever the output size;
  - it gets a margin half a line wide, in the median color of its border;
  - it is cut into bands of equal height, one per line, each reaching 0.15 of a
    line into its neighbors;
  - what OCR reads on the lines is joined with spaces.

  So a text box must fit its lines tightly. RapidOCR's own text detection missed
  text in boxes this tight, and most lines 7 px tall.
- **Character error rate** is the edit distance from what OCR read to the annotated
  text (the fewest insertions, deletions and substitutions), summed over the blocks
  and divided by the annotated text's length. 0 means every block reads exactly, 1
  that nothing does; reading extra characters can take it past 1.
  - Before comparing, both texts get Unicode's compatibility forms (NFKC: a
    full-width comma becomes a comma), ASCII quotes and dashes for typographic
    ones, and one space for every run of whitespace, line breaks included.
  - Case and punctuation count.
- **On the source**, OCR doesn't read everything either. At preview size it scores
  0.26 on Times Square, whose smallest signs have lines 7–8 px tall, 0.04 on the
  postcard, and 0.11 on the comics page, whose smallest captions have lines 7 px
  tall. A page can't be expected to read better.
- **Labels on text** counts the numbers whose text box overlaps a text box, as
  labels on features does.

How the found-text metrics are defined:

- From 0.1.40 the pipeline finds the lines of text in a picture
  (`src/tessellatum/core/text.py`): PP-OCRv6-small looks at it at preview size (from
  0.1.41 at half its preview size), and where that finds text, again at twice its
  preview size from the source's own pixels; a line is kept if its box is at most 15
  mm tall on paper and at least 1.5 times as long as tall. They are found once per
  picture, scaled to the page, and reported in its analysis payload
  (`PageAnalysis.text`), each as the four corners of its box. Older versions get no
  value.
- From 0.1.41 the page prints the lettering in them as it looks
  (`PageAnalysis.lettering`, `.lettering_area`): each line's own lightness stretched
  from its box's 98th percentile (bare paper) to its 2nd (solid ink), in the ink's
  gray, under the lines, in place of the printed ink lying in a region there (printed
  ink in no region, which keeps two regions apart, still prints solid). Its part darker
  than halfway is printed ink, in the regions around it. The painting keeps the printed
  lettering in its own tone, as the page prints it; the text CER metrics read it.
- From 0.1.47 the page prints the letters alone, their ground bare paper, light
  letters as ink as dark ones are: each pixel's ink is how far it lies from its ground,
  found round it with anything as thin as a stroke taken out, towards the letters'
  tone (`text.lettering`). The fields and what the painting and the metrics read are
  as before.
- From 0.1.42 no number goes in the box of a line found, nor within 0.5 mm of it
  (`labels.TEXT_GAP_MM`), measured between the middles of the page's pixels, so the
  bare paper left between them can be up to about a pixel and a half less (0.14 mm
  at the least on the benchmark's previews); a leader may cross one, to reach a
  region lying in it.
  Labels on text still counts the numbers on the manifest's text boxes, not on the
  lines found.
- **Text found recall** reads the image's manifest `text` blocks, scaled to the page:
  the share of the pixels inside any block's box that lie inside the box of a line
  found, each pixel by where its middle is (a line's box as an outline, see
  `subjects`). A pixel inside two blocks counts once. `text_matches` in `case.json`
  gives each block's own share, as `cover`. Images without text get no value.
- It reads boxes, not letters: a block's box takes in the space between its words and
  lines, and a line found a margin round its letters, so a block need not score 1 to
  be found whole, and one found in part scores less.
- **Stray text lines** counts the lines found on an image without annotated text,
  where every one is a mistake. On an image with text it gets no value: its lettering
  is annotated only where it reads clearly at full size, so a line found away from
  the blocks may well be text -- Times Square has dozens of signs the manifest leaves
  out. Two images without text do have small lettering, noted in the manifest: the
  license plate on Palermo's car, the reaper's signature. A line found on either
  counts as stray all the same.

How the report judges these metrics, with their targets and tolerances, is under
"Scorecard and verdict" below.

Agreement metrics, candidate vs. reference (computed by `compare` from the
saved `page.png`, `painted.png` and `regions.npz` of each case):

| metric | meaning |
|---|---|
| page px differing | share of page pixels that differ; 0 means a bit-identical page |
| same partition | whether both produced exactly the same regions |
| boundary F1 | how well region outlines line up, within 2 px (1 = same) |
| painting ΔE00 | mean color difference between the two finished paintings |

### Stability

`run --stability` (from 2.0.97) asks how much a page depends on the exact pixels of its picture. Besides the case's
page, it makes a page from each of seven small changes to the picture (`bench_metrics.PERTURBATIONS`), the kind a
camera, an editor or saving it again makes, with the case's settings, untimed, and sets each against the case's page:

| change | how |
|---|---|
| L* +2, −2, +5, −5 | every pixel's CIELAB lightness moved by that much, clipped to 0-100 |
| JPEG 85 | saved as a JPEG of quality 85 and read back |
| shift 1 px | the top row and the left column cut off: the picture moved up and left by a pixel |
| scale 0.97 | resized to 97% (area averaging) |

| metric (`case.json`) | meaning |
|---|---|
| stability F1 (`stability_boundary_f1`) | mean boundary F1 over the changes: the changed page's region map set on the case page's pixels (through the crop and the scale, so a moved picture lines up), both cut 3 px in from the edges (`STABILITY_MARGIN_PX`), and their boundaries matched within 2 px, as the agreement metric above. 1 = every line where it was |
| stability F1 least (`stability_boundary_f1_min`) | the lowest of those |
| stability Δ regions (`stability_regions_change`) | mean share by which the number of regions moved, either way |
| stability colors kept (`stability_colors_kept`) | mean share of the legend's colors the changed page's legend has a color within 2 ΔE00 of (`STABILITY_KEPT_DE00`), each paired once, closest pairs first; for a change of lightness, the legend's colors are expected that much lighter or darker |

`case.json` also has each change's own values, under `stability`. The metrics only inform: no tolerance or target
judges them until a decision to make pages steadier gives them one. A case takes two to three times as long. A
version without the analysis payload (before 0.1.10) can't be scored for it.

The baseline (2.0.96's pages, unchanged since; the 22 images at Medium, preview size, `c2-stability-baseline`), by
the images' primary category, median and range over the images:

| images | stability F1 | stability F1 least, lowest | Δ regions | colors kept |
|---|---|---|---|---|
| 15 photographs | 0.64 (0.47-0.79) | 0.33 | 8.5% | 50% (32-66%) |
| 2 paintings (faces) | 0.65 (0.61-0.69) | 0.45 | 8.6% | 55% (54-55%) |
| 4 cartoons and comics | 0.90 (0.77-0.98) | 0.60 | 4.5% | 80% (68-95%) |
| the flat scene | 0.99 | 0.92 | 34% (of 8 regions) | 98% |

Each of the seven changes moves a page about as much as any other (median F1 0.64-0.68 for every one), a change of
2 in lightness as much as one of 5: a photograph's page tips over at the smallest change rather than following it.

## Scorecard and verdict

`compare` judges quality in two separate ways:

- **targets:** what every page should reach, whatever the reference scores;
- **regressions:** where the candidate got worse than the reference by more than
  a metric's tolerance.

### Scorecard

A page does four jobs (`QUALITY_BENCHMARKS.md`): it resembles the image, is
paintable, reads as a clean drawing, and has a palette that works. For each
result set, the scorecard averages each job's metrics over each image category
(an image counts in every category it has) and over all cases. It also counts
the cases meeting all of the job's targets that apply to them. Against a
reference, it averages both sets over the cases both completed, and marks the
means that regressed in bold.

A metric has two tolerances, one for each size it is measured at: **preview**, a
page smaller than the image (1100 px; from 0.1.56 a level's working size, 1100 px
or more), and **export**, a page at the image's own size (see "Regressions"
below). The preview tolerances were measured on 1100 px pages.

| metric | job | σ preview | σ export | target |
|---|---|---|---|---|
| ΔE00 mean | resembles | 6.9% of the value | 7.3% of the value | – |
| ΔE00 p95 | resembles | 7.3% of the value | 12% of the value | – |
| SSIM | resembles | 0.0066 | 0.0070 | – |
| vivid ΔE00 | resembles | 5.2% of the value | (5.2% of the value) | – |
| face ΔE00 | resembles | 7.8% of the value | 8.2% of the value | – |
| face SSIM | resembles | 0.016 | 0.038 | – |
| features lost | resembles | 0.35 | 0.29 | 0 |
| subject ΔE00 | resembles | 5.4% of the value | 4.1% of the value | – |
| subject SSIM | resembles | 0.0047 | 0.010 | – |
| text CER painting | resembles | 0.0096 | 0.017 | – |
| labeled area | paintable | 2.4 points | 0.64 points | – |
| unlabeled | paintable | 69 | 18 | 0 |
| slivers | paintable | 1.5 points | 1.4 points | ≤ 1% |
| gradient slivers | paintable | 0.017 points | 0.014 points | ≤ 1% |
| labels too small | paintable | 2.1 points | 2.2 points | 0 |
| labels on lines | paintable | 0 | 0 | 0 |
| overlapping labels | paintable | 0 | 0 | 0 |
| compactness p10 | paintable | 0.023 | 0.020 | – |
| compactness median | paintable | 0.036 | 0.029 | – |
| undersized | paintable | 0 | 0 | – |
| lines per boundary | clean drawing | 0.10 | 0.048 | – |
| lines per boundary (clear) | clean drawing | 0.10 | 0.048 | 1 ± 0.05 |
| unenclosed | clean drawing | 0 | 0 | 0 |
| same-color boundary | clean drawing | 2.8 points | 1.4 points | 0 |
| jaggedness | clean drawing | 0.0085 | 0.011 | ≤ 1.02 |
| edge F1 | clean drawing | 0.023 | 0.020 | – |
| ink line F1 | clean drawing | 0.021 | 0.023 | – |
| ink printed recall | clean drawing | 0.0015 | 0.0034 | ≥ 0.95 |
| ink printed precision | clean drawing | 0.0021 | 0.0038 | ≥ 0.95 on exact colors |
| tubes | clean drawing | 2.6 | 1.9 | 0 |
| ink in shapes < 5 mm | clean drawing | 3.1 points | 2.8 points | – |
| labels on features | clean drawing | 1.6 | 3.6 | – |
| text CER page | clean drawing | 0.017 | 0.018 | ≤ text CER source + 0.1 |
| labels on text | clean drawing | 1.3 | 2.7 | 0 |
| palette min ΔE00 | palette | 1.3 | 0.93 | ≥ color margin |
| close color pairs | palette | 3.2 | 3.1 | – |
| printed min ΔE00 | palette | 0.87 | (0.87) | – |
| printed min ΔE00, held pairs | palette | 0.87 | (0.87) | ≥ color margin, on pages made for paper |
| printed close pairs | palette | 1 | (1) | – |
| flat colors ΔE00 | palette | 1.2 | 0.81 | ≤ flat colors ΔE00 best + 2.5 on exact colors |

Colors, color margin, regions, bands, background regions, face regions, subject detail, ink, text CER source, flat
colors ΔE00 best, S-CIELAB ΔE00, subject S-CIELAB ΔE00 and the legend's colors under L* 25 and over L* 90 only inform.
The tolerances of vivid ΔE00 and the printed metrics (from 1.0.16) were measured on 1.0.16 at 1099-1101 px only
(`T1-sizes`, 132 pairs); an export is judged with them too, shown in parentheses. The per-case tables add the
number of targets each case misses.

The printed-ink metrics' tolerances come from 48 pairs at each size, the four line-art
images at every preset, measured on 0.1.28. On the same pages ink line F1 moved by 0.0051
and 0.019, under the 0.021 and 0.023 it was given on stroke pages, which it keeps.

Gradient slivers' tolerances come from 24 pairs at each size, the two images with gradient
areas at every preset, measured on 0.1.38. They are far tighter than the page's slivers',
which were measured on T1.8's pages, 12.9% slivers on average and up to 53% (0.27% and
0.8% at 0.1.37): on the same pairs at 0.1.38 the page's slivers move by 0.053 and 0.048 points.

The subject's tolerances come from 60 pairs at each size, the five images with outlined
subjects at every preset, measured on 0.1.39 (`T5.3-sizes`, `T5.3-export-sizes`). They are
tighter than the face's because 0.1.39's pages move less between two sizes than T1.8's, on
which the face's were measured: on the same pairs the face's ΔE00 moves by 4.6% and 4.8%
(tolerance 7.8% and 8.2%), and the page's by 4.6% and 3.2% (6.9% and 7.3%).

Three more metrics score the ink lines the pipeline finds (from 0.1.27; ink found itself
only informs). They score the finding itself rather than a job of the page -- the page's
printed ink has its own two metrics in the clean drawing job -- so they sit outside the
scorecard, and their targets count in the verdict's target misses:

| metric | σ preview | σ export | target |
|---|---|---|---|
| ink found recall | 0.00042 | 0.0046 | ≥ 0.95 |
| ink found precision | 0.0023 | 0.0047 | ≥ 0.95 on exact colors |
| stray ink | 0 | 0 | 0 |

Finding them doesn't depend on the difficulty, so their tolerances come from 12 pairs at
each size, the four line-art images at Easy. Stray ink measured 0 over 21 and 24 pairs: a
picture that isn't line art is decided once, so it has none at any size.

Two more score the faces the pipeline finds (from 0.1.33), outside the scorecard for the
same reason (faces found only informs):

| metric | σ preview | σ export | target |
|---|---|---|---|
| face found recall | 0 | 0 | 1 |
| stray faces | 0 | 0 | 0 |

Faces are found once per picture, on it at preview size, and scaled to the page, so they
are the same at every size and preset, and any change is a regression.

Five more score the subject on its exact mask and Leave blank's judgment (from 2.0.67),
also outside the scorecard, which the outline's subject and the face boxes already speak
for. The fidelity ones take the outline's and the face boxes' tolerances, not measured
anew; Leave blank's judgment is made once a picture, so any change is a regression:

| metric | σ preview | σ export | target |
|---|---|---|---|
| subject ΔE00, exact | 5.4% of the value | 4.1% of the value | – |
| subject SSIM, exact | 0.0047 | 0.010 | – |
| face ΔE00 in subject | 7.8% of the value | 8.2% of the value | – |
| face SSIM in subject | 0.016 | 0.038 | – |
| Leave blank misjudged | 0 | 0 | 0 |

Two more score the lines of text the pipeline finds (from 0.1.40), outside the scorecard
for the same reason (text lines found only informs):

| metric | σ preview | σ export | target |
|---|---|---|---|
| text found recall | 0.0023 | 0.00073 | ≥ 0.9 |
| stray text lines | 0 | 0 | 0 |

Text is found once per picture and scaled to the page too, so text found recall moves
with the page's size only as the annotated boxes round to its pixels: its tolerances come
from 9 pairs at each size, the three text images at Easy (`T6.1-sizes`,
`T6.1-export-sizes`), since finding text doesn't depend on the difficulty. On an image
without text, no line is found at any size or preset.

### Targets

A target applies to a case where its metric has a value: the printed ink and tubes on
line art, features lost and face found recall on faces, the text targets and text found
recall on images with text, stray text lines on images without, and gradient slivers on
images with gradient areas. They
spell out the four jobs:
- **paintable:** no slivers, on the page and in its gradients alike, a number on every
  region, and every number legible at print size, with no line and no other number
  drawn through it;
- **clean drawing:**
  - one smooth line per boundary, and no line between neighbors of the same color;
  - every region enclosed, so no two regions' paint can run together;
  - line art's ink lines printed as the page's lines, with no tubes: at least 95% of
    them printed, and at least 95% of what is printed the artwork's ink where the
    manifest's colors are exact;
  - text still readable, with no numbers on it;
- **resembles:** faces keep their eyes, noses and mouths;
- **palette:** every two colors at least the page's color margin apart, and the artwork's own
  flat colors offered as closely as a legend of that many colors can, where the
  manifest's colors are exact.

Four of the targets need explaining:

- **Lines per boundary** carries the target on the count clear of junctions, and
  may be 1 ± 0.05 there, not exactly 1. Near a point where three regions meet, a
  line lies within reach of its neighbors' boundaries too, and no renderer can
  change that: the plain count reaches 1.31 on a page of 778 regions drawn
  strictly once each, against 1.04 on a page of 7 (D-028). The clear count reads
  1.000–1.001 on the same pages, and still reads 2 for a renderer that outlines
  every region, so the doubling it is there to catch is still caught. The plain
  count stays in the report, and both are judged for regressions. Too few lines
  miss the target as much as too many.
- **Jaggedness ≤ 1.02** was met, when it was set, only by the bold-line cartoons
  (1.007–1.016) and `scene.png` (1.002–1.008), whose lines follow smooth shapes;
  photos scored 1.05–1.25. Since lines are smoothed along their length (0.1.22)
  every page meets it: 1.001–1.012 at 0.1.45.
- **Text CER page** counts from the source's, because OCR doesn't read all of the
  source either (0.04–0.26 at preview size, see the text metrics).
- **Flat colors ΔE00** counts from the floor its own difficulty and artwork set,
  because that floor alone runs from 0 to 7.64 over the benchmark set before a
  page is drawn at all, and holds only where the manifest's colors are exact,
  as the ink precision targets do. The 2.5 is the margin every page whose
  palette can be the artwork's colors kept when it was set: the two digital
  drawings and `scene.png` sit 0.34–2.42 above their floor at v0.1.29 (at most
  2.42 at 0.1.45 too). The two scans sit 3.13–10.12 above theirs, and are
  reported rather than targeted: they miss on
  their whole palette too (2.73–6.62 above), not only on their legend, because
  some colors their manifest lists are hardly in the fills at all -- at Hard, no
  pixel of the comics' fills is within 5 ΔE00 of its two blues or its red, and
  a quarter of the postcard's is within 5 of no listed color. Their legends
  also lose colors in the gaps between hatching strokes (T3.4 in the plan),
  which the report still shows, and the regression check still judges.

The baseline confirmed all three (T1.8): line art scores 1.007–1.017 on jaggedness
at both sizes, a renderer drawing each boundary once scores 1.017–1.047 on the
pages without slivers, and OCR reads the sources at 0.04–0.26 at preview size and
0.05–0.11 at export size.

### Regressions

A metric's tolerance σ is how much one case's value typically changes between
pages that should be equally good. It is the root mean square change between two
sizes of the same image and preset, over the 12 benchmark images at Easy, Medium,
Hard and Max. For ΔE00 mean, ΔE00 p95 and face ΔE00, which range widely across
images, σ is a share of the value.

Each case is judged at its own size, because a page at an image's own size keeps
the source's detail and moves more between renders than a preview does: face SSIM
by 0.038 rather than 0.016, labels on features by 3.6 rather than 1.6.

- **σ preview** comes from 1099, 1100 and 1101 px: 132 pairs, and 36–48 for the
  metrics that need annotations.
- **σ export** comes from 1, 2 and 3 px below each image's own long edge: 144
  pairs, and 48–60. A case counts as an export where its page is within 1% of its
  image's own long edge (`source_size` in `case.json`), or, for result sets from
  before that was recorded, where the size asked for is at least 1375 px.
- Both were measured at the presets before 0.1.52 (Easy, Medium, Hard and Max,
  every one at the 3 mm brush), and **σ export** on pages made at the image's own
  size: from 0.1.53 an export is its preview's page drawn larger, whose pages move
  between two sizes as previews do. The five levels of 0.1.52 have many more,
  smaller regions, so their own noise is likely different; until it is measured
  at them, a regression at a level reads against tolerances from coarser pages.

- **A regression** is a category, or all cases together, whose mean change
  against the reference is worse than 3 standard errors of the mean:
  3 √(Σσ²)/n over the n cases with a value in both sets, which is 3 σ/√n where
  they are all of one size.
  - Chance changes of single cases cancel out in a mean, so a mean over more cases
    may move less: ΔE00 mean may rise 2.9% over 48 cases, 7.0% over 8 and 19.8%
    for one.
  - On the pages rendered 1 px apart, no mean of any metric crossed that line.
- **Cases to look at:** single cases worse by more than 3 σ. They aren't
  regressions: 7 of the 48 cases rendered 1 px apart had one.
- **The palette's trade** (from 1.0.16; `bench_report.traded`): moving colors out of a large dark area, whose
  near-blacks paper prints alike, raises that area's error, so ΔE00 mean, ΔE00 p95 and SSIM may get worse on a case
  whose printed close pairs fell, as long as its ΔE00 mean rose by at most 1.0 and 10%, its ΔE00 p95 by at most 10%
  and its SSIM fell by at most 0.02, its vivid ΔE00 or subject ΔE00 improved by more than its tolerance, no face metric is worse alone by more than 3 σ and no face feature is lost. Such a case is left out of
  those three metrics' regressions, and the verdict lists it.
- **Direction:** lines per boundary are judged by their distance from 1.
  Undersized regions have σ = 0, so their mean may not rise at all.

The verdict lists regressions, then target misses: each target's miss count on the
reference and the candidate, and the cases that met a target on the reference and
miss it now. Region-count changes over 15% are noted in the per-case tables, but
aren't failures: region count is a difficulty trait, not a quality score.

Lines per boundary (clear) has not been through `noise` yet: it takes the plain
count's tolerances until the next run measures its own (D-028). Unenclosed area
takes 0, as undersized regions do — a page whose lines close has none of it, so
any at all is a regression — and so do labels on lines and overlapping labels,
for the same reason: a page that keeps its numbers clear has none.

`compare --tol METRIC=SIGMA` replaces a metric's tolerance at both sizes, by its
`case.json` key (repeatable), e.g. for a change that trades one metric for another
on purpose. The verdict names the tolerances replaced.

To measure the tolerances again, e.g. after adding or changing a metric, render
the images at three sizes and update `sigma` in `bench_report.METRICS`. `noise`
pairs only sizes up to 1% apart, so result sets that also hold other sizes, such
as exports, can be passed to it as well:

```
.venv\Scripts\python benchmarks\bench.py run WORKTREE=sizes --presets Easy Medium Hard Max --long-edge 1099 1100 1101 --repeats 1 --warmup 0
.venv\Scripts\python benchmarks\bench.py noise sizes
```

`noise` pairs the pages' own sizes, not the sizes asked for, and counts a size
once however many result sets hold it. Pages at an image's own size are left out:
until 1.0.9 the pipeline never upscaled, so every size asked for at or above that
rendered the one page, and resizing changes a page by more than chance does. Between an image's
own size and 1 px less, SSIM moves by 0.05 and ΔE00 mean by 17%; between two sizes
below it, by 0.008 and 4.9%.

Every benchmark image is at most 2048 px, so an "export" at 2400 px is the image
at its own size, and `scene.png` (600 px) renders the same page at every size from
600 px up. To measure σ at export size, render each image 1, 2 and 3 px below its
own long edge — one `run --images ... --append` per size, since each image has its
own — and pass that result set alone:

```
.venv\Scripts\python benchmarks\bench.py run WORKTREE=export-sizes --images tests\sample_images\l-photo-lion.jpg --presets Easy Medium Hard Max --long-edge 2044 2045 2046 --repeats 1 --warmup 0 --append
.venv\Scripts\python benchmarks\bench.py noise export-sizes
```

Timings are wall-clock: close heavy apps while benchmarking, and only compare
result sets recorded on the same machine (the report warns when they're not).

## The app's responsiveness (`ui_bench.py`)

`bench.py` measures the pipeline. `ui_bench.py` measures the app around it, through the real window, drawn with the
platform's fonts but kept off screen, and with no settings kept (the user's are never read or changed):

```
.venv\Scripts\python benchmarks\ui_bench.py OUT_DIR [--reps 5] [--cycles 50]
```

It writes `OUT_DIR/ui.json`, every sample with its median, 95th percentile and maximum:

| measure | what is timed |
|---|---|
| `generation` | Generate Preview at Medium on the lion, the pearl portrait and the line-art pig, until the page is shown and until the window is idle: *cold* with both caches empty, *warm* with the stage cache full |
| `redraw_edit` | a line width changed, until its page is shown: in all, and after the redraw delay (Preferences) |
| `legend_detail_change` | the legend's detail, drawn at once |
| `cached_undo_redo` | undo and redo between two kept pages: until shown, the restore itself, and until idle; `uncached_undo` is one whose page was let go |
| `switching` | each activity, each view of the page, and focus mode, with a repaint |
| `pan_zoom` | one zoom or pan step and its repaint, on the preview's pixels and past them (the page as it prints) |
| `cancel` | Stop while the lion's Realistic page is made: until the window says so, and until it is idle |
| `memory` | resident memory over 50 generations with other settings each, then 50 undo/redo steps |

Run it alone, like `bench.py`: the numbers are wall-clock.
