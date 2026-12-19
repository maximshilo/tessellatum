# Quality and performance

## What a good page is

A page does four jobs, each measured by the benchmark harness (`benchmarks/QUALITY_BENCHMARKS.md` has the full spec):

1. **Resembles** the picture, above all where people look: faces, the subject, text. Measured by CIEDE2000 color error,
   SSIM, whether annotated eyes, noses and mouths survive, and OCR's character error rate on the page.
2. **Paintable:** a brush can paint every region and every region has a legible number. Measured by the share of the
   page in slivers a brush can't paint (target at most 1%), unnumbered regions (0), numbers below the minimum size (0)
   and numbers touching a line (0).
3. **Clean drawing:** one smooth line per boundary, on the picture's real edges. Measured by lines per boundary
   (1 ± 0.05), unenclosed area (0), jaggedness (at most 1.02) and edge F1 against the source's edges.
4. **Palette:** every two colors at least the page's color margin apart; on line art, the artwork's own flat colors.

Thresholds are physical: millimetres and points on the page's sheet (A4 by default, or another paper), converted to each
page's pixels. The benchmark runs on A4; `--paper A3` or `A2` makes and measures every page for that sheet instead.

### Make: Stained glass and Punch needle

Make is a different kind of page, so the benchmark (`bench.py run --make`) scores it against the same pictures and by what
the page is for: pieces a glazier can cut. Set `gl-main` against `gl-paint`, `gl-glass`, `gl-faux` and `gl-punch`, version
2.0.119, the 22 benchmark images at Beginner, Medium and Realistic as previews on A4, 66 cases each (the machine was busy,
so no speed is claimed). A page made as Paint by numbers is the page it was: all 66 came out pixel for pixel the same, and
Faux stained glass has a paint page's regions and fidelity.

| Over the 18 images that aren't bold-line cartoons (54 cases) | Beginner | Medium | Realistic |
|---|---|---|---|
| Pieces of glass, median (range) | 21 (8-27) | 20 (8-36) | 19 (4-30) |
| Regions of the paint page | 354 | 597 | 1296 |
| ΔE00 mean, glass / paint | 8.6 / 5.1 | 8.6 / 4.7 | 9.0 / 4.5 |
| SSIM, glass / paint | 0.63 / 0.71 | 0.65 / 0.72 | 0.65 / 0.73 |

Of the 1,025 pieces, 1 can't be cut from a sheet (a deep inside curve), against 3,025 of 47,713 on the paint pages of the same
cases. No region is smaller than the page's smallest, and slivers fall from 0.63% of the page to 0.01%. The price is the
resemblance (a 20-piece page can't follow a picture as a 600-region page does) and small faces: 16 face features are
missing on three pages (a dark painting that is four pieces, the labrador, the lock keeper), against none on paint, since
no piece is smaller than 400 mm² and a small face keeps its face marks only. The Difficulty hardly moves a glass page on A4,
because the limits dominate; a bigger sheet gives more pieces. The four bold-line cartoons keep their own lines (they are
made to paint by numbers, with a notice). On the 10 holdout images (30 cases, judged once on the
final code) the same holds: 24 cases are made as glass (the poster's lettering and the comics page keep their own lines),
1 piece of 511 can't be cut against 1,461 of 30,398 on paint, the pieces are 18 to 21 at the median, ΔE00 is 9.7 to 10.4 against
4.4 to 5.2 on paint, and paint pages are again unchanged (30 of 30). Face features are lost in 9 of the 24 cases (48 in all),
most on a group portrait (31) and a cat asleep (11), and the cartoon beaver, which isn't taken for line art, loses its
outlines to the cutting limits: keep Paint by numbers, or a larger sheet, where a small face matters.

## The benchmark harness

`benchmarks/bench.py` runs any git ref, or the working tree, over the 22 benchmark images (fifteen photographs,
among them three portraits, a dog, a flower, a landscape, a building front, a still life and a phone photo at dusk; two
paintings, two digital cartoons, two scanned drawings and a synthetic scene) at every difficulty and at two sizes:

- each case runs in a fresh Python process with that version's code, so versions never share imports, caches or
  compiled kernels; timings are the median of three runs after a warm-up;
- about 80 quality metrics are computed from what the page is made of (its regions, lines, numbers and printed ink),
  against annotations in `tests/sample_images/manifest.json` (faces and their features, text, flat colors, gradients,
  the subject);
- **ten holdout images** (a group portrait, a cat asleep, a sea cliff, townhouses, a still life in low light, a Van Gogh,
  snowy slopes, a 1938 lettered poster, a cartoon and a hand-colored comics page) join with `--holdout`, on a change's
  last run only. No tuning looks at their pages, and the verdict judges them apart from the 22, so a gain that shows
  only on the 22 reads as fitted to them;
- `--stability` also makes each page from seven small changes to its picture (a little lighter or darker, a JPEG
  re-encode, a one-pixel shift, a 3% smaller scale) and scores how much the page changes;
- `compare` reports targets missed and **regressions**: a category's mean that got worse by more than three standard
  errors of the case-to-case noise;
- the app's own difficulty score (see [Page facts](How-It-Works#page-facts)) is reported for every case, to inform:
  how hard the page is to paint, from 1 to 10.

## Results

Against the version before any quality work (0.1.17), in one session on 2026-12-14 (result sets `c5-baseline` and
`c5-now`, version 2.0.101): each image at Easy, Medium, Hard and Max, as a preview (1,100 px) and as an export
(2,400 px). The 22 benchmark images are the ones the work was tuned on; the 10 holdout images came after it, and
nothing was tuned on them.

| Measure | 22 benchmark images (176 cases) | 10 holdout images (80 cases) |
|---|---|---|
| Target misses at Max, (case, target) pairs | 395 → 20 | 188 → 39 |
| Target misses at all four levels | 1,446 → 303 | 688 → 228 |
| Slivers, share of the page | 13.6% → 0.35% | 16.5% → 0.44% |
| Unnumbered regions per page | 128 → 0 | 127 → 0 |
| Lines per boundary | 1.83 → 1.00 | 1.83 → 1.00 |
| Area where white areas leak together | 55% → 0% | 53% → 0% |
| Cases with two legend colors closer than the level allows | 152 → 0 | 71 → 4 |
| "Tubes" (ink drawn as regions) per line-art page | 7.9 → 2.0 | 7.9 → 6.9 |
| OCR character error rate on pages with text | 0.99 → 0.37 | 0.92 → 0.15 |
| ΔE00 mean / SSIM | 6.95 → 5.21 / 0.678 → 0.719 | 7.32 → 5.76 / 0.643 → 0.692 |
| Preview time, median | 0.30 → 1.25 s | 0.31 → 1.43 s |

Max is the one setting every version shares, so its misses compare like with like. The levels ask for more detail
than the targets allow (finer brushes, closer colors), and most of their misses are that: jaggedness on detailed
photographs, and small numbers or numbers on lines on the densest pages.

What carries over to pictures nothing was tuned on is what the rules guarantee: every region numbered, no leaks, one
line per boundary, slivers under half a percent. What carries over less is what the detection models find. At Max,
the 20 misses on the benchmark images are the name tags on two astronaut portraits, a Labrador's face, one feature of
a cat's face and a line of a comic. The 39 on the holdout images are a sleeping cat's face; one of four small faces
in the group portrait, with a second found but 2% short of the cover a match needs; a face seen in the rocks of the
snowy slope; the cartoon beaver, not taken for line art, so its outlines become regions; and lettering the text
detector partly misses on the poster and the comics page (the poster's black is drawn as ink, where its annotation
counts it as one of its flat colors).

### Edges: Straight

Straight edges are a style, so the benchmark scores them against the same pictures as the smooth page and the
difference is a cost to weigh, not a verdict (set `se-main` against `se-straight2`, version 2.0.112, the 22 benchmark
images at Beginner, Medium and Realistic as previews, 66 cases; and `ho-main` against `ho-straight` on the 10 holdout
images, 30 cases). A page with Edges: Smooth is the page it was: every one of the 66 cases came out pixel for pixel
the same.

| Measure, Smooth → Straight (default 3 mm) | 22 benchmark images | 10 holdout images |
|---|---|---|
| ΔE00 mean | 4.81 → 5.35 | 5.14 → 6.04 |
| SSIM | 0.735 → 0.700 | 0.715 → 0.658 |
| Edge F1 (boundaries on the picture's edges) | 0.68 → 0.57 | 0.74 → 0.59 |
| Slivers, share of the page | 0.6% → 0.3% | 0.7% → 0.4% |
| Cases missing the jaggedness target | 57 → 32 of 66 | 27 → 17 of 30 |
| Compactness of the median region | 0.53 → 0.63 | 0.55 → 0.63 |
| Regions below the smallest allowed | 0 → 0 | 0 → 0 |
| Cases with a face feature lost | 0 → 4 of 27 | 0 → 1 of 9 |

Straight pages follow the picture less closely, which is what the style is (about 10% more color error and a tenth
less structural similarity), and in return their lines are straight, their regions more compact and fewer numbers sit
on lines. The place it costs most is a face at Beginner, where a facet is larger than an eye: a cat (at Beginner and
Medium), a portrait photograph and a painting each lose a feature there, and so does a group portrait of the holdout
set. Hold Edges: Straight to pages with fewer, larger regions (Beginner and Easy), and
keep Smooth where the faces matter. A line-art picture keeps its own lines and is not straightened. The cartoon beaver
of the holdout set, which is not taken for line art, is straightened and shows the largest change, from a near
perfect page (ΔE00 0.74) to 3.66 at Beginner: a cartoon's thin outlines are regions, and a facet's side cuts through
them.

## Platforms and scaling

`docs/check_layout.py` draws the window on each sidebar page, with a region picked (a fix and the list of region
edits shown, and the region tools on over the canvas), the export dialog and the Preferences' pages:
- on a screen of 1280×720, 1920×1080, 2560×1440 or 3840×2160;
- at an interface scale of 100%, 125%, 150% or 200% (what Preferences > Interface scale and the system's display
  scaling set), so a 1920×1080 screen at 200% is a 960×540 window;
- in the light and the dark theme.

It reports any text cut, by its own width or by the panel around it. The **layout** workflow runs it on Windows,
macOS (Cocoa) and Linux (X11 under Xvfb) for every pull request that touches the interface, and keeps the
screenshots.

In English, nothing is cut at any screen and scale checked (to 3840×2160 on Windows, to 2560×1440 on macOS and
Linux), in either theme. On a narrow window the inspector folds away and the canvas bar moves what doesn't fit into its
menu; where even the view buttons don't fit (a 1280×720 screen at 200%, a 640×360 window), a list to pick the view
from takes their place. The canvas's 100% stays a pixel of the page to a pixel of the screen at any interface scale
(tested at 100% and 150%).

In the pseudo-locale, nothing is cut either: on Windows at 100-200% to 2560×1440, and on macOS and Linux at 100-200% on
screens of 1280×720 and 1920×1080 (the layout workflow). Where a row of choices and buttons doesn't fit the sidebar's
width, it stacks instead: the button under the choices, then the choices one under another, each whole. The sidebar
starts as wide as its rows need side by side, so English at 100% looks as it did.

**The same page on every platform is not a goal.** On one platform, with the same version of the app and its
libraries, a picture and its settings make the same page every time, bit for bit (a test computes it three times
afresh). On another platform it can differ: the lion at Medium has 1,457 regions on Windows, 1,589 on Linux and 1,569
on macOS. Where the difference starts hasn't been traced; the numeric libraries (OpenCV, NumPy, ONNX Runtime) are
built differently for each platform. A page is judged by what it is (every region numbered, no number on ink, regions
large enough to paint), and those guarantees are tested on all three platforms; the quality benchmark runs on Windows.
A project keeps the picture and the settings, not the page, so a project opened on another platform makes a page
that can differ from the one seen where it was saved; the exported PNG or PDF is the page itself.

## Speed

Median preview time and region count over the 32 benchmark images (the 22 and the 10 holdout), at each level's
working size:

| Level | Median preview | Slowest | Median regions | Most regions |
|---|---|---|---|---|
| Beginner | 0.9 s | 3.0 s | 368 | 877 |
| Easy | 1.3 s | 4.6 s | 473 | 1,338 |
| Medium | 1.9 s | 6.3 s | 632 | 1,887 |
| Hard | 2.7 s | 11.2 s | 938 | 2,857 |
| Realistic | 4.8 s | 19.3 s | 1,406 | 5,065 |

Measured on a 16-thread desktop with nothing else running (December 2026, version 2.0.101, result set `c5-speed`), on
A4; memory peaked at 1.2 GB. The slowest is the complex cartoon, small and scaled up 2-3 times to its working size;
the most regions are on the sea cliff. On 1.0.10 the slowest page took 16.4 s at Realistic, so previews take about a
fifth longer than then; what added the time hasn't been traced. The export figures that follow are from 1.0.10: an
export lays the preview's page out at 300 dpi on its paper, about 2 s more at
Beginner and Medium and 4 to 7 s at Realistic, and draws a PNG from that layout in 1 to 2 s at 150 to 600 dpi on A4
(the lion at Realistic: 6 s to lay out, 1.6 s to draw at 600 dpi, 1.1 GB at most; on A2, 37 s, 7.6 s and 3.3 GB).

**On A1** (2.0.2, the same desktop, each page made afresh in its own process):

| | Medium preview | Realistic preview | Realistic peak memory | Realistic print layout | PNG at 16,384 px | PDF |
|---|---|---|---|---|---|---|
| Lion, A2 | 11 s | 35 s | 3.4 GB | 60 s | 15 s | 4 s |
| Lion, A1 | 29 s | 110 s | 8.7 GB | 154 s | 23 s | 9 s |
| Complex cartoon, A2 | 17 s | 58 s | 3.3 GB | 78 s | 24 s | 15 s |
| Complex cartoon, A1 | 38 s | 108 s | 6.5 GB | 151 s | 51 s | 41 s |

A1 has twice A2's area and its page about twice the pixels (at Medium, the lion peaks at 5.8 GB, making it ready to
print); Realistic takes about three times as long and two to three
times the memory. Its PNG is held to 16,384 px along a side, 507 dpi on A1 (725 on A2). Rendered whole at that size,
the A1 page matches it rendered in tiles, so every path stays within PDFium's limit (see `export.PATH_CELL_BUDGET`).

What makes it fast:

- **Compiled kernels.** Every pixel loop NumPy can't vectorize (union-find labeling, the region merge, the boundary walk,
  geodesic distances, the edge vote, the face cascade, the leader search, the polygon fill) is a Numba kernel, cached
  on disk after the first launch.
- **Equivalence-preserving optimization.** Each optimized stage replaced a straightforward implementation, kept in the
  tests, and must produce pixel-identical output.
- **Algorithmic shortcuts.** One distance transform per class of non-adjacent regions instead of per region; a sparse
  lattice for large bilateral filters; the edge vote only near edges and run by run; contours in each region's own box.
- **Parallelism** across row stripes and regions, on threads that release the GIL.
- **Caching** of resizes, detections, palettes and regions per image, so changing one setting re-runs only what
  depends on it: a change to the lines or numbers draws the page again from its regions (the lion at Medium, 0.9 s
  rather than 1.6 s; line art merges regions for room for the numbers, so it gains less: 3.1 to 2.0 s on the comic).
- **Pages kept** for undo, redo and a setting put back: shown at once rather than made again. On the lion at Medium,
  38 of 38 undos and redos over 20 cycles found their page, in 97 ms at the median and 116 ms at most (a page takes
  2.1 to 2.3 s). The process's memory stayed flat over 50 more cycles (1,219 to 1,226 MB). Under a 200 MB budget, with
  new pages made, it levelled off at about 1,306 MB.
- **Projects stored, not compressed again.** The picture goes into the project as its own bytes, unchanged, so saving
  is a write and a check: 65 ms for the lion (1.4 MB) and 0.48 s for a 24-megapixel JPEG (20 MB), including reading it
  back. Opening takes 29 ms and 0.3 s. From launch, an example's first page is ready in about 5 s: the window in 1.6 s,
  then 3.1 s for a first page with the models loading.
- **Analysis in the background.** The Analysis page measures the lion at Realistic in 2.7 s, off the GUI thread,
  and then shows it in 2 ms; its overlays draw in 6 to 46 ms. It is measured only while the page is open.
- **Inspecting without waiting.** On the lion at Realistic (2,216 × 1,478, 3,758 regions), the coverage and every
  region's area and box are measured in the background in 13 and 127 ms once a page is shown. Picking a region
  measures its widest brush in 0.07 ms at the median (0.9 ms for the largest) and outlines it over its box alone; a
  color's highlight over the whole page is built in 9 ms. The canvas pans in 2 ms a frame at the median at any zoom.
- **Gated inference.** The text detector's fine look runs only where a cheap first look finds text.
- **The large model only where it is used.** Background: Leave blank's subject cut-out, a network several times the
  others' size, runs only for that choice, once a picture: every later change of detail, colors or paper reuses its
  cut, and its memory is let go when another Background is chosen. As is, Simpler and Simplest never load it.

## Responsiveness

`benchmarks/ui_bench.py` times the app through its real window (see `benchmarks/README.md`). Before is version 1.0.21,
measured before the workspace was rebuilt; after is 2.0's development build 1.1.34. Both on the same 16-thread Windows 11 desktop
(Python 3.12, Qt 6.11.2), a 1920×1080 window at 100%, the lion at Medium (1,583 × 1,056, 1,457 regions) unless said;
median, with the 95th percentile, of 5 to 30 repetitions.

| | Before | After |
|---|---|---|
| Generate Preview, caches empty: lion / pearl / line-art pig | 2.6 s (lion) | 2.58 / 1.94 / 4.58 s |
| Generate Preview again, the stage cache full | 1.91 s | 1.21 / 0.55 / 2.34 s |
| A line width changed, until its page is shown (after the 0.4 s redraw delay) | a full remake, 1.6-2.0 s | 1.21 s (p95 1.24) |
| Undo or redo to a page kept | — (no undo) | 142 ms (p95 146) |
| Undo to a page no longer kept | — | answered in 70 ms; made again in 1.3 s |
| Legend's detail changed | 26 ms | 23 ms |
| Switching a settings page or the analysis | — | 10 ms (p95 12) |
| Switching the view (Page, Completed, Tinted) | 6.2 ms | 8.4 ms (p95 8.9) |
| Zoom frame / pan frame | 1.7 / 1.1 ms (p95 2.3 / 1.6) | 1.0 / 0.5 ms (p95 2.4 / 0.8) |
| The page as it prints, for a zoom past the preview's pixels | 3.30 s | 2.59 s |
| Stop pressed, until the window says it is stopping | — | 2 ms (p95 3) |
| Stop pressed, until the window is idle (lion at Realistic) | 0.65-1.73 s | 1.11 s (p95 1.77) |
| Startup, until the window is shown | 1.11 s | 1.64 s |
| Memory over 50 pages with other settings, then 50 undo/redo steps | — | levels off at 1.14 GB after 16 pages; flat over the undo/redo steps |

The pipeline itself, timed alone the same day on 1.0.21 and 2.0's development build 1.1.34: the same regions on every page; a page made from
scratch takes as long (lion at Medium, 2.31 and 2.28 s); a page made again with the stage cache full is 35 to 50%
faster, since the regions are kept (0.94 s rather than 1.64 s for the lion at Medium, 1.97 s rather than 3.19 s for
the pig); exports and stopping take as long as before.

Where it misses the aims it was built to: a page stops at the end of the step it is in, up to 1.8 s on the lion at
Realistic, as the region step doesn't check for a stop inside it (the window says so at once and stays usable). A page
drawn again after a line width takes about a second, as the numbers are placed again on the new lines. Startup is half
a second longer, for the font, the icons and the panels the window builds. What memory grows by is the pages kept
for undo, bounded by the results cache's budget (Preferences > Performance: a quarter of the RAM, at most 2 GB, by
default).
