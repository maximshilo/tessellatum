# What a good paint-by-numbers page does, and how it is measured

A good page does four jobs:

1. **Resembles:** the finished painting looks like the image, above all where people look: faces, the subject, text.
2. **Paintable:** a brush can paint every region, and every region carries a number you can read.
3. **Clean drawing:** the unpainted page reads as a drawing, with one smooth line per boundary, placed on the
   image's real edges, so the subject is recognizable before any paint goes on.
4. **Palette:** the colors are clearly distinguishable from each other.

This is the spec. For each job, and for each kind of image, it says what a good page does and which benchmark
metric checks it, with the metric's target. The harness that computes the metrics is described in
[`README.md`](README.md), with every definition in full and every tolerance. How far today's pages are from the
first measured baseline is in [`REPORT.md`](REPORT.md).

## How a page is judged

- **On paper.** Paintability is physical, so thresholds are set in millimeters and points, not in pixels or as a
  fraction of the image. The print model (`src/tessellatum/core/print_size.py`) converts them to each page's pixels.
  The page fills an A4 sheet inside 10 mm margins, turned to landscape when the image is wider than tall.

  Each page is held to its own settings: the brush and the colors' margin its difficulty asks for, the smallest
  number its style allows.

  | threshold | on paper, at the app's levels (Beginner to Realistic) | at Max |
  |---|---|---|
  | paintable width (the brush) | 1 mm to 0.5 mm | 3 mm |
  | colors' margin | 4 ΔE00 | 10 ΔE00 |
  | smallest number | 3 pt (the setting goes down to 1 pt) | 3 pt |
  | line | 0.2 mm | 0.2 mm |

  Until 0.1.51 every preset had the 3 mm brush and 10 ΔE00, and the default style 6 pt numbers and 0.3 mm lines.

- **The painting** is the page with every region filled in its legend color. What the page prints (ink, detail
  marks, lettering) is kept as printed. Fidelity compares it with the image at the page's size.
- **Targets** are what a page should reach, at both sizes. A metric without a target is still judged against a
  reference result set. The targets hold at Max, the setting every version is compared at. The app's five levels
  (from 0.1.52, chosen by the user from their own pages) ask for more detail than they allow -- a brush of 1 mm down to
  0.5 mm, colors 4 ΔE00 apart, numbers down to 3 pt -- and miss some by design (see "At the levels" below); so may any
  setting the user moves past them. A category's mean (or the mean over all cases) that gets worse by more than
  3 standard errors of the case-to-case noise is a **regression**. A few metrics only inform.
- **The benchmark set** is 22 images: fifteen photographs, two paintings (one a dark portrait, from 1.0.16), two digital
  bold-line cartoons, two scanned drawings and a flat drawing. From 2.0.6 the photographs include three portraits (two
  studio portraits of astronauts and a color photograph from 1909), a dog, a flower, a landscape with no one subject, a
  building front of straight lines, a still life and a phone photo at dusk. Each is scored at the app's five levels, Beginner, Easy, Medium, Hard and Realistic,
  and at Max (40 colors, 30 mm² regions, no smoothing, the 3 mm brush and 10 ΔE00: the setting every version is
  compared at, whatever its levels), at preview size (the app's: from 0.1.56 the level's working size, where its
  brush is 4 px across, 1100 px or more; 1100 px before) and at export size (the image's own size). Each image's
  manifest entry marks what the metrics need: its faces and their features, its text, its flat and ink colors, its
  gradients and its subject (`tests/sample_images/manifest.json`).
- **The holdout set** (from 2.0.101) is ten more images of the same kinds, in `tests/sample_images/holdout/`, that
  no tuning looks at: a change is judged on them once, as it will be merged, and the verdict reports them apart
  (`bench.py run --holdout`; see "Holdout images" in `README.md`).

## 1. Resembles

A good page keeps the image's colors and structure. Where it has to simplify, it simplifies the background rather
than the faces or the subject, and it never loses an eye, a nose or a mouth.

| metric | what it measures | target |
|---|---|---|
| ΔE00 mean, ΔE00 p95 | CIEDE2000 color error between the painting and the image | regression, but see "The palette's trade" below |
| SSIM | structural similarity of their lightness | regression, likewise |
| vivid ΔE00 | the same error on the image's most colorful tenth of pixels (by CIELAB chroma, among those at least L* 15) | regression |
| S-CIELAB ΔE00, subject S-CIELAB ΔE00 | the error as the eye sees the page from 40 cm: both blurred as the eye blurs them first, color far more than lightness (Zhang & Wandell's S-CIELAB), then CIEDE2000; over the page and inside the subject | inform |
| face ΔE00, face SSIM | the same, inside the annotated faces | regression |
| subject ΔE00, subject SSIM | the same, inside the annotated subject's outline | regression |
| features lost | annotated eyes, noses and mouths the page no longer shows. A feature survives if at least 30% of its edges lie within 0.5 mm of a line or of printed ink, or if a region of its own covers a quarter of its box | 0 |
| text CER painting | OCR's character error rate on the painting's text | regression |

Fidelity has no absolute target. A paintable page has to give up detail narrower than the brush, so how closely it
can resemble the image depends on the image. Fidelity is judged against a reference instead. Fidelity spent to make
the page paintable is recorded as an intended trade-off.

Per-pixel ΔE00 counts texture no page can paint (fur, grass) as much as the shapes a painter sees. S-CIELAB looks at
the page as a viewer does, so it should separate pages that differ in what can be seen. It informs, until it has been
shown to follow what people see better than ΔE00 mean.

**The palette's trade.** A large dark area, a night sky or a painting's dark ground, used to take many legend colors
that paper prints alike (see Palette). Giving those colors to the picture's colorful parts and its subject raises the
dark area's error, so ΔE00 mean, ΔE00 p95 and SSIM get worse on exactly the pictures the change is for. On a case where
`printed close pairs` fell, they may get worse when all of these hold, and the case isn't counted in their regressions:
- ΔE00 mean rose by at most 1.0 and at most 10% of its value, ΔE00 p95 by at most 10% of its own, and SSIM fell by at
  most 0.02;
- `vivid ΔE00` or `subject ΔE00` improved by more than its tolerance;
- no face metric is worse by more than 3 of its tolerances, and no face feature is lost.

The verdict lists those cases.

## 2. Paintable

- Every region is wide enough for a brush at print size. Width matters, not just area: a 2-pixel sliver can still
  pass an area threshold. A corner's point is the exception: a round brush stops short of it, but a painter fills it
  with the brush's tip, so a page may keep a triangle's corners (an opt-in setting) rather than round them to the
  brush.
- Every region carries a legible number, never on a line or on another number. A region too small to hold its number
  gets it just outside, with a leader line, rather than going without one. A region pinched so thin that it reads as
  two regions on paper -- its lines close it off somewhere, or its paper narrows to less than 0.35 mm -- carries its
  number on each side.
- There are few slivers anywhere, and none where a gradient would break into thin bands.

| metric | what it measures | target |
|---|---|---|
| slivers | share of the page a round brush as wide as the page's own can't paint without crossing into another region (the regions' morphological opening by it), but for the points of corners down to 20° that stand apart, which it paints with its tip | ≤ 1% |
| gradient slivers | the same, inside the annotated gradients (sky, calm water) | ≤ 1% |
| unlabeled | regions without a number | 0 |
| unnumbered sides | sides of a region that read as separate regions (its paper parted by its lines, or opened by a disk 0.35 mm across) at least as large as the smallest region, with no number of their region on them | inform (a side with no room for a number keeps none) |
| labels too small | share of numbers printing smaller than the page's smallest number | 0 |
| labels on lines | numbers with any ink of a line, or of a leader, in their box | 0 |
| overlapping labels | numbers whose boxes overlap | 0 |
| labeled area | share of the area to paint that lies in numbered regions | regression |
| compactness p10, median | 4πA/P² over the regions: 1 for a disk, lower for ragged or stretched ones | regression |
| undersized | regions still smaller than the difficulty allows that have a neighbor to merge into | regression, with no tolerance |
| leaders | numbers written outside their region | inform |
| difficulty | how hard the page is to paint, 1 to 10 (the app's page facts) | inform |
| bands | regions shaped like the bands a gradient breaks into: no brush twice the page's own fits, and at least 4 times as long as wide | inform |

## 3. Clean drawing

- One line per boundary between two regions: never two side by side, and never none.
- No line between neighbors of the same color.
- Every region enclosed, with no gap where two regions' paint can run together.
- Smooth lines, not the pixel grid's staircase.
- Lines on the image's real edges.
- Thin lines, gray rather than black, so they disappear under the paint: 0.2 mm by default. Numbers are small and
  gray, in the lines' gray by default (L* 34; a step lighter until 1.0.13), so they read as part of the page and not as
  writing in the image. A number written outside its region, its leader and the leader's dot are a gray of their own,
  lighter by default (L* 70), and the leader thinner than the lines (0.1 mm), so the two kinds of number are told apart
  and a leader doesn't read as a boundary.

| metric | what it measures | target |
|---|---|---|
| lines per boundary (clear) | lines drawn along each boundary between two regions, more than 2.5 px from where three meet | 1 ± 0.05 |
| lines per boundary | the same, junctions included | regression |
| unenclosed | share of the page in a white area that covers more than one region | 0 |
| same-color boundary | share of the boundary length that lies between two regions of the same color | 0 |
| jaggedness | length of the drawn lines over their length with wiggles under 0.5 mm smoothed away | ≤ 1.02 |
| edge F1 | how well the region boundaries and the image's edges line up, within 0.5 mm | regression |

Near a junction, a line lies within reach of the other boundaries that meet there, so no renderer could count 1
there. The target is therefore set clear of junctions.

## 4. Palette

The painter can tell every two colors apart, with the margin the difficulty asks for: 4 ΔE00 at every level (about
1 is the smallest difference an eye sees side by side), 10 at Max. On line art, the colors are the artwork's own flat
colors.

They must be told apart on paper, too. Paper and paint have a darkest black: plain paper prints no darker than about
L* 25-30 (black density 1.2-1.4), and pencils and mixed paints don't go much darker on it. Near-blacks a screen shows
apart print as one. Print workflows model that with black point compensation, which moves every color toward the
paper's black in XYZ: it squeezes the darks together and toward neutral, and leaves the mid-tones and white alone. The
printed metrics judge the legend that way, with a black of L* 25, every version and setting alike, and on the
mid-tones' scale (divided by the share of their difference two grays at L* 50 and 54 keep). A pair is never farther
apart printed than on screen. A near-white needs no such test: legends print on white paper, where differences near
the paper's lightness look larger.

Two kinds of pair keep the screen's margin by design, and the target leaves them out:
- **A color mostly in the faces or the subject** (more than half its pixels). A dark subject's shading is what the
  page is looked at for: dark skin, a black animal's coat, a dark suit. Merging its near-blacks as printed flattens
  it.
- **Line art's own colors.** The page offers the colors the artist chose, such as a black fill beside a dark gray one.

Both are still counted in printed min ΔE00 and printed close pairs, so a change to them shows up as a regression.

| metric | what it measures | target |
|---|---|---|
| palette min ΔE00 | smallest CIEDE2000 difference between two legend colors | ≥ the page's color margin |
| close color pairs | pairs of legend colors closer than the page's color margin | regression |
| printed min ΔE00 | the same as printed, with black point compensation to a paper black of L* 25 | regression |
| printed min ΔE00, held pairs | the same over the pairs the page holds to the printed margin: not line art's own colors, nor a pair with a color kept for the faces and the subject | ≥ the page's color margin, on pages made for paper (not Screen or Max) |
| printed close pairs | pairs of legend colors closer than the page's color margin, as printed | regression |
| pairs kept for faces and subject | pairs with a legend color mostly in the faces and the subject found, which keep the screen's margin | inform |
| colors < L* 25, colors > L* 90 | legend colors near black and near white | inform |
| flat colors ΔE00 | on line art, mean distance from each of the artwork's flat colors to the nearest legend color | at most 2.5 above the best a legend of that many colors could reach, where the manifest's colors are the file's exact values |

## By kind of image

### Photos and paintings

What went wrong before this work, on the photo of the lion at Hard (then 20 colors and 40 mm² regions):
- Fur and grass became hundreds of jagged, spiky regions with staircase outlines.
- The face couldn't be recognized in the outlines.
- The 20 palette colors were mostly near-identical browns.

What good looks like:
- Texture is simplified into a handful of patches that follow the form, with smooth boundaries.
- Shapes can keep their corners: with the sharpest corner setting on, a roof, a spire or a triangle keeps its point.
- Gradients (sky, shading) become a few broad bands, not thin concentric slivers.
- More detail goes to the subject, less to the background.
- Palette colors are at least the color margin apart.

Measured by slivers, jaggedness, compactness and palette min ΔE00, as for every image. On top of those:

| metric | what it measures | target |
|---|---|---|
| gradient slivers, bands | see Paintable | ≤ 1%; inform |
| subject ΔE00, subject SSIM | see Resembles | regression |
| subject detail | how many times denser the subject's regions are than the background's, per area on paper | inform: a subject in front of a plain wall is denser on any page |

### Cartoons and comics (bold lines)

What went wrong before this work, on a cartoon lion:
- The black ink lines became their own color to paint, drawn as hollow double-outlined "tubes" with tiny "1" labels.
- The mane's shading strokes became unlabeled slivers.

What good looks like:
- The artwork's ink lines are found and printed as the page's lines: solid, pre-inked, not something to paint.
- Each flat fill becomes one region, and shading strokes or hatching don't break it into slivers.
- The palette is the artwork's actual flat colors, with no extra colors from anti-aliased edge pixels.
- Small gaps in the lines get closed.

| metric | what it measures | target |
|---|---|---|
| ink found recall, precision | the ink lines the pipeline finds, against the artwork's (from the manifest's ink colors), within 0.5 mm | ≥ 0.95; precision where the manifest's colors are exact |
| stray ink | ink lines found on an image that isn't line art | 0 |
| ink printed recall | share of the artwork's ink lines the page prints, within 0.5 mm | ≥ 0.95 |
| ink printed precision | share of what the page prints that is the artwork's ink, within 0.5 mm | ≥ 0.95 where the manifest's colors are exact |
| tubes | regions at least half made of the artwork's ink lines | 0 |
| ink in shapes < 5 mm | share of the ink lines lying in parts of regions narrower than 5 mm: ink to paint instead of print | regression |
| ink line F1 | how well the drawn lines and the printed ink's centerlines follow the ink lines' centerlines | regression |
| flat colors ΔE00 | see Palette | see Palette |

The boundary match score this spec first asked for (target 0.9) became the two printed-ink metrics. Once a page
prints the artwork's ink itself, its lines are that ink. Ink line F1 compares the skeletons of two wide shapes, and
those branch differently even for shapes that agree pixel for pixel. So the target moved to how much of the ink the
page prints, and how much of what it prints is ink. Gaps in the lines are judged by unenclosed area, as on every
page. On the two scans the manifest's colors are cluster centers of the printed colors rather than exact values, so
precision and flat colors are reported there, not targeted.

### Faces and other high-detail areas

What went wrong before this work: one global minimum region size either merged the eyes, nose and mouth away (the
photo lion's face was gone) or left them as tiny unlabeled bits. People notice a wrong face far more than a wrong
patch of grass.

What good looks like:
- Adaptive detail: a smaller region limit inside faces and the subject, coarser detail in the background.
- Printed detail lines: features too small to paint (pupils, eyelid lines, whisker dots) are printed on the page
  rather than made into regions.
- Skin and fur: a few large, smooth tones rather than blotches.

| metric | what it measures | target |
|---|---|---|
| face found recall | share of the annotated faces the pipeline finds | 1 |
| stray faces | faces found on no annotated face | 0 |
| features lost | see Resembles | 0 |
| face ΔE00, face SSIM | see Resembles | regression |
| labels on features | numbers overlapping a feature's box | regression |
| face regions | regions lying mostly inside the face boxes | inform: fewer is better while fidelity and features hold |
| background regions | regions touching no face box, where a face's extra detail should add nothing | inform |

### Text

What went wrong before this work: the "Some Generic Text" watermark became one blank box labeled "2", so the text
vanished. More generally:
- letters break into unpaintable fragments;
- the holes in letters like "o" and "e" get merged away;
- digits in the image get confused with region numbers.

What good looks like:
- Signs, titles and captions are found and their letters printed, solid, without the box's ground: a light sign's
  letters print as ink as a dark caption's do. Lettering taller than 15 mm on paper is big enough to paint as
  shapes.
- No region number goes on text or next to it.
- Region numbers are styled so they can't be mistaken for the image's text: small and gray.

| metric | what it measures | target |
|---|---|---|
| text found recall | share of the annotated text that lies inside the lines of text found | ≥ 0.9 |
| stray text lines | lines of text found on an image without annotated text | 0 |
| text CER page | OCR's character error rate on the unpainted page, against the annotated text | at most 0.1 above the CER on the source |
| text CER painting | the same, on the painting | regression |
| labels on text | numbers overlapping a text box | 0 |

OCR doesn't read every source perfectly either (CER 0.04 to 0.26 at preview size), so the page's target counts from
the source's.

### Pages in a look

A look (Grays, One paint, Sepia, Duotone; looks plan, 2.0.70-2.0.73) makes the page in the steps of lightness of one
ramp. The picture is mapped onto the ramp after detection, so the page is judged against the picture as mapped
(`bench.py run --look`): ΔE00, SSIM and the face, subject and text metrics read the mapped picture. What good looks
like:

- Every legend color is on the look's ramp, two colors at least the **look's color margin** apart (6 ΔE00 at
  Beginner to 4 at Realistic: a look's colors differ in lightness only, so they are spaced wider than a color page's).
- Faces, the subject, text and ink are found as on the color page: detection reads the original.
- About as many regions as the color page at the same level. Colors of equal lightness become one, so an edge
  between them goes (the feature research measured 14% of a photo's edges); a picture whose detail is texture in
  lightness splits into more.
- With **Subject in color**, the subject keeps its colors and the background is on the ramp, without a band of thin
  regions along the subject's edge.
- **Colors** is the page before looks, pixel for pixel.

| metric | what it measures | target |
|---|---|---|
| on the ramp | share of the painted page whose color is one of the look's ramp | 100%; the background's with Subject in color ≥ 99% (`tests/test_looks.py`) |
| palette min ΔE00 | see Palette | ≥ the look's color margin |
| regions against the color page | median change per level over the 17 photos and paintings | within ±20%; pictures past +20% named in the PR |
| faces found, text lines found, line art | detection on the look's page against the color page's | unchanged |
| subject ΔE00 against the color page, with Subject in color | median CIEDE2000 inside the subject cut out (eroded 4 px), by picture | median over the pictures < 4 (a picture's above 4 is named: the subject shares the legend with the look's steps) |
| regions against the color page, with Subject in color | regions by picture | none above +10%: no band of thin regions along the subject's edge |

Measured over the 17 photos and paintings at preview, regions against the color page (median by level; the
pictures past +20%):

| look | Beginner | Medium | Realistic | past +20% |
|---|---|---|---|---|
| Grays | −24% | −25% | −16% | the still life (+33% to +57%); Girl with a Pearl Earring at Realistic (+22%) |
| One paint (ultramarine) | −13% | −8% | +3% | the still life (+28% to +89%), Juan de Pareja (+35% to +94%); at Realistic Times Square +66%, Girl with a Pearl Earring +53%, and four more at +25% to +30% |
| Sepia | −19% | −15% | −12% | the still life (+26% to +62%); Times Square at Realistic (+31%) |
| Duotone (default) | −6% | −1% | +6% | the still life (+54% to +121%), Girl with a Pearl Earring (+26% to +55%); the sunset at Medium (+42%); four more at Realistic (+23% to +37%) |

Grays misses the band at Beginner and Medium on the low side: fewer regions, an easier page. Subject in color, in
Grays at Medium on the 13 pictures with a subject to cut out: the background 99.8-100% on the ramp; the subject a
median 3.0 ΔE00 from the color page's, above 4 on five (the brick facade 5.7, the still life 4.8, the cats 4.5, the
Swiss castle 4.4, the lock keeper 4.2); regions −37% to +4%.

### Stained glass and punch needle

**Make** (stained-glass plan, 2.0.114-2.0.119) makes the page as something other than paint by numbers, and the page is
judged by what that thing needs, not by how finely it resembles the picture (`bench.py run --make`):

- **Stained glass**: every piece can be cut from a sheet of glass. No piece is narrower than the narrowest piece
  (10 mm) or smaller than the smallest (400 mm²), and none has an inside curve deeper than half its opening or
  another piece inside it (a glazier's wheel can't follow one): the page cuts such a piece in two, a line across
  the curve. The limits are stated approximations (no one publishes minimums) and settings.
- **Faux stained glass**: the page as the Difficulty makes it, drawn as a pattern (lead-width lines, unbroken). Its
  regions and fidelity are a paint page's, pixel for pixel.
- **Punch needle**: the page at the size of a loop (10 mm brush, regions two loops by two), printed mirrored.

What good looks like for glass, in addition to the properties of every page (a glass page is judged on slivers,
undersized regions, labels and the palette as any):

- **Cuttable**: no piece a glazier couldn't cut (a deep inside curve, a hole with another piece in it).
- **Few small pieces**: no piece under the smallest piece or the narrowest; the page's slivers (against its own brush,
  the narrowest piece) near 0.
- **Resemblance as far as the limits allow**: a page of 10 to 40 pieces can't match a picture as a page of 600
  regions does, so its ΔE00 and SSIM are read against the other makes at the same size and not against a paint
  page's; faces and the subject keep their face marks (ink), not their regions.
- **Line art is kept as it is** (a bold-line cartoon keeps its own lines): the page is made to paint by numbers and
  says so; it is not judged as glass.
- **The same paint page** when Make is Paint by numbers or Faux stained glass: pixel for pixel the page before
  Make (`tests/test_glass.py`, and the benchmark's page hashes).

| metric | what it measures | target |
|---|---|---|
| uncuttable | share of the page's regions a glazier couldn't cut, by the default cutting rules (`uncuttable_fraction`; `uncuttable_pieces` counts them) | 0 on a page made as Stained glass, but for the cases that are line art (made to paint) |
| undersized | regions smaller than the page's smallest region | 0 |
| slivers | see Paintable | ≤ 1% |
| ΔE00, SSIM | see Resembles | informational against the paint page |
| page = paint page | pages made as Paint by numbers or Faux, against the version before | identical (0 pixels differ) |

Measured at preview on the 22 benchmark images at Beginner, Medium and Realistic on A4 (66 cases per make; the machine was
busy, so no timing is claimed). Four are bold-line cartoons and comics, which keep their own lines and are made to paint
by numbers as the page says, so the stained glass figures below are over the other 18 images (54 cases):

| | Beginner | Medium | Realistic |
|---|---|---|---|
| pieces, median (range) | 21 (8-27) | 20 (8-36) | 19 (4-30) |
| paint-by-numbers regions, median | 354 | 597 | 1296 |
| ΔE00 mean, glass / paint | 8.6 / 5.1 | 8.6 / 4.7 | 9.0 / 4.5 |
| SSIM mean, glass / paint | 0.63 / 0.71 | 0.65 / 0.72 | 0.65 / 0.73 |

- **Cuttable:** 1 piece of 1,025 can't be cut (the lion at Realistic), against 3,025 of 47,713 (6.3%) on the paint pages
  of the same cases. Before the cut step, 13.1% of a glass page's pieces failed (measured at A3 when it was built).
- **Undersized regions:** 0 on glass and punch needle. **Slivers:** 0.01% of the page, against 0.63% on paint.
- **Paint by numbers and Faux stained glass:** all 66 pages of Paint by numbers are pixel for pixel the page before Make
  (the benchmark's page hashes); Faux has the same regions and the same fidelity.
- **The Difficulty hardly moves a glass page on A4**: the limits (10 mm, 400 mm²) dominate, so Beginner, Medium and
  Realistic give 19 to 21 pieces. The sheet's size is what gives more pieces (the limits are physical), as does a
  smaller Smallest piece.
- **Face features:** 16 of the faces' features (eyes, noses, mouths) are not on 3 of the pages (Juan de Pareja, a dark
  painting that is 4 pieces at Realistic; the labrador; the lock keeper), against 0 on paint: a piece can't be
  smaller than 400 mm², so a small face is its face marks (ink) alone. It is the price of the limits, named here and
  not tuned away.
- **Punch needle** (10 mm loop): the same limits, so the same pages (median 19 pieces) without the cutting.

On the 10 holdout images (30 cases, `gh-main`, `gh-paint`, `gh-glass`, `gh-punch`, judged once on the final code), 24 cases
are made as glass (the poster's lettering and the comics page keep their own lines, as line art does; the cartoon beaver
is made as glass, since it isn't taken for line art): 1 piece of 511 can't be cut, against 1,461 of 30,398 on the paint pages
of the same cases; the pieces are 18 to 21 at the median (9 to 36), ΔE00 9.7 to 10.4 against 4.4 to 5.2 on paint, slivers 0.01%
against 0.76%, and no region is undersized. Paint pages are again pixel for pixel the page before Make (30 of 30). The face
features lost are 48 in 9 of the 24 cases, the most on the group portrait (31) and the cat asleep (11); the cartoon beaver loses
6, its thin outlines having become regions a piece has to cover.

Known limits: the resemblance (ΔE00 about 4 more than paint) and the face features are what a cuttable page gives up;
a bigger sheet or a smaller Smallest piece gives them back, as far as the glass allows.

## At the levels

The five levels (0.1.52) give pages many times as many regions as the presets before them (median preview at 1100 px:
308 at Beginner, 614 at Medium and 1,413 at Realistic, against 21, 36 and 73 at the old Easy, Medium and Hard), painted
much closer to the picture (median ΔE00 5.4 at Beginner to 4.1 at Realistic, against 7.3 to 8.9). From 0.1.56 a
level's page is made at its working size, where its brush is 4 px across: the photographs and the painting get 3-11%
fewer regions at the same level (median by level; over the 12 images 290 at Beginner, 552 at Medium and 1,384 at
Realistic), and the two scanned drawings, made at their own size from Easy on, up to 1.9 times as many (the complex
cartoon at Easy, 866 to 1,625). Lines per boundary (clear) is met on every page (worst 1.04; at 1100 px five
photographs' pages at Realistic missed it, up to 1.34). They miss these targets, measured over the 12 images at
preview and export size (`T8-candidate`: previews at each level's working size; exports at the image's own size, the
preview's page drawn at print size, or the preview itself where it is made at that size already; median / worst page):

| target | where it is missed |
|---|---|
| jaggedness ≤ 1.02 | the nine photographs, paintings and detailed drawings at every level: 1.036 / 1.047 at Beginner to 1.069 / 1.133 at Realistic, previews and exports alike. An edge hold of 10 ΔE00 rather than 1, which settles the edges more, lowers it a little (the lion at Medium, at 1100 px, 1.083 to 1.053); the rest is the fineness, outlines bending at less than the 0.5 mm the metric smooths. Exports drawn from 1100 px pages read up to 1.21 (the lion at Realistic), the metric finding fewer junctions on a map of smoothed regions |
| labels on lines 0 | numbers that find no room off the lines: on previews, which draw no number under 10 px, on six to nine of those images at each level (2 / 95 at Beginner, 145 / 2,155 at Realistic, the Palermo castle; at 1100 px 677 / 6,564); on exports, the complex cartoon and the comic at every level (up to 1,063 numbers, the complex cartoon from Hard), the Palermo castle from Easy, the lion and the cats from Medium, the sunset, the Swiss castle and Times Square at Hard (Times Square at Easy too, one number), and all nine at Realistic (145 / 2,155). Since 1.0.12 such a number on the print layout first goes smaller inside its region, down to half the smallest size: on the print pages, numbers on lines fell from 18.7 to 6.6 a page, and the 0.4% of numbers printed under the smallest size miss **labels too small** instead |
| overlapping labels 0 | the same numbers, on previews and exports alike: the complex cartoon from Medium (5 to 77), the Palermo castle from Hard (43; 1,041 at Realistic), the lion and the sunset at Realistic (17, 6). Previews at 1100 px had up to 5,060 at Realistic |
| slivers ≤ 1% | the lion's preview at every level, by its own brush (1.1-1.6%), and the Palermo castle's at Beginner (1.01%); of the exports only the lion's at Realistic, its preview (1.1%). Exports drawn from 1100 px pages missed it at Realistic, whose 0.5 mm brush is 2 px wide there, too few to tell a region thinner than it: four photographs and the complex cartoon, up to 5.2% (the lion) |
| tubes 0 | the three cartoons and the comic: up to 8 regions on a page below Realistic, 9 at Realistic (the reaper); the complex cartoon's at Realistic 5, against 37 on its 1100 px preview and 60 on the export drawn from it |
| same-color boundary 0 | the complex cartoon and the comic from Medium, at most 0.13% of the boundary; an export has it where its preview does |
| labels on text 0 | the comic at every level (5 to 57 numbers), Times Square at Easy (1) and Realistic (3) |
| text CER page | Times Square's preview at Max (made at 1100 px, as before) and its preview and export at Medium; the comic's from Easy on (at 1100 px from Medium on, its export from Hard) |

## Stability

A page should depend on the picture, not on its exact pixels: the same picture saved again as a JPEG, a shade lighter
or darker, moved by a pixel or a little smaller should give nearly the same page, its lines where they were and its
legend's colors the same. Otherwise the page a painter gets is partly chance, and a setting moved a notch can change
more than the setting.

`bench.py run --stability` (from 2.0.97) measures it on seven such changes: lightness L* ±2 and ±5, a JPEG re-encode at
quality 85, a 1 px shift and a 0.97 scale. For each, the changed picture's page is set against the page, through the
shift and the scale: **stability F1**, how many of the region boundaries are where they were (within 2 px), as the
mean over the changes and the least; **Δ regions**, the share by which the number of regions moved; and **colors
kept**, the share of the legend's colors the changed page has within 2 ΔE00 of (lightness added). See the benchmark
[`README.md`](README.md#stability).

No target yet: the metric was added to know where the pages stand (foundations C2), and whether to make them steadier
is a decision of its own.

Where they stand (2.0.96's pages at Medium, preview size): steady on bold lines and flat color, not on photographs
and paintings. A bold-line cartoon keeps 97-98% of its boundaries and 92-95% of its legend's colors; a photograph's
page, at the median, 64% of its boundaries and half its colors, the same whichever of the seven changes is made, a
change of 2 in lightness as much as one of 5.

## Not measured

- **Printable colors.** The palette is 8-bit sRGB, so it always displays. Which of its colors paper and ink can
  reproduce depends on the printer, and checking that needs the printer's color profile. Only the darkest black is
  modeled (see Palette), from published densities, not a measured printer.
- **Line width, the grays and the numbers' style.** The page draws them as set (0.2 mm lines, 0.1 mm leaders, three
  grays by default), and no metric reads them; the tests check each kind of ink prints in its own gray.
- **The PDF.** The harness scores the raster page. The tests check the vector PDF against it
  (`tests/test_export.py`).
- **Each flat fill as one region**, directly. Tubes, slivers and flat colors catch the ways it fails.
- **Texture areas** are marked in the manifest, but no metric reads them. Texture is judged on the whole page by
  slivers, jaggedness and compactness.
