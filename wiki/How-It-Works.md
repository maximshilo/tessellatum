# How it works

Every page goes through the same pipeline (`src/tessellatum/core/pipeline.py`). It first decides whether the picture is
line art: if it is, the page is drawn from the artwork's own ink and fills. On a photograph or a painting, it looks for
faces and the picture's subject, which get smaller regions. On every picture it looks for lines of text, whose letters
are printed and kept free of numbers.

Every size on paper below is on the sheet the page is made for, A4 by default, or A3, A2, A1, Letter, Legal, Tabloid, a canvas or a custom size: a larger sheet prints the
picture larger, so the same millimetres cover less of the picture, and the page is made at more pixels (never more than
the picture's own). What is found in the picture -- line art, faces, the subject, text -- is found the same way
whatever the sheet.

```mermaid
flowchart TD
    P([Picture]) --> S[Working size: the brush 4 px wide]
    S --> A{Line art?}
    A -- "photograph / painting" --> Q["Bilateral filter → k-means in CIELAB → CIEDE2000 merge"]
    A -- "cartoon / comic" --> L["Ink lines printed → the artist's flat colors"]
    S --> D["Faces (YuNet, LBP cascade) · subject (U²-Net) · text (PP-OCR)"]
    Q --> R["Regions: components → small-region merge → brush rule"]
    D --> R
    R --> V["Edge settling vote → face tones → facial marks"]
    L --> LR["Regions the ink encloses: hatching, enclosed shapes, pockets"]
    V --> X["Contours and label points"]
    LR --> X
    D --> T["Lettering traced and printed"]
    T --> X
    X --> B["One line per boundary, smoothed off the pixel grid"]
    B --> N["Numbers: ≥ 3 pt, never on a line; leaders for small regions"]
    N --> O(["Preview · PNG 300 dpi · vector PDF"])
```

## The steps

0. **Frame.** The picture is first framed as the painter asked (Edit > Frame Picture): mirrored, turned by quarter
   turns, straightened and cropped, in that order. Mirroring, turns and crops move pixels exactly; straightening
   resamples with a Lanczos filter and cuts the result to the largest rectangle of the picture's own shape inside it,
   so no corner is blank. A photo's EXIF orientation tag sets the turn and mirror it opens with. The picture as read is
   kept, and the framing is a setting: the result cache tells framings apart by it, not by hashing framed pixels. The
   detail strokes and region edits are kept on the picture, and carried into the framed picture's frame for the steps
   below; an edit with a point outside the frame isn't made.

   **The look.** Once the faces, the subject, the text and line art's ink are found on the picture as it is, the
   picture is mapped into the page's look (*Look*): in Grays, each pixel the gray of its luminance, which has its
   CIE L*. In One paint, onto a ramp of the paint's mixes: black into the paint, then white, each mixed by the
   Kubelka-Munk model the recipes use, in 400 steps a side, kept where each is lighter than the last. The picture's
   L*, 0 to 100, is spread over the ramp's, the black's to the white's, and each pixel takes the ramp's color nearest
   its lightness. Sepia and Duotone are ramps made in CIELAB between their colors (Sepia's four browns; Duotone's two
   picked colors, past them a near-black of the first at L* 8 and a near-white of the second at L* 97), a step every
   quarter unit, and mapped the same way. The colors, regions and edits below are made of the mapped picture; what
   was found stays as found. The colors chosen are then put exactly on the look (k-means' 8-bit Lab leaves a gray a level of color) and kept the
   Look's color margin apart (6 ΔE00 at Beginner down to 4 at Realistic, in place of the color margin), merging any
   two the snap brought closer. Steps of lightness alone split a texture in lightness into more regions than colors
   do: on the 17 photos and paintings at 4 ΔE00, One paint's median Beginner page had 18% more regions than its color
   page; at 6, 13% fewer.

   With *Subject in color*, the subject cut out as Leave blank cuts it (BiRefNet-lite, moved by the Keep and Blank
   strokes) keeps its pixels as they are, blended into the mapped background by a Gaussian feather of 0.5 mm. After
   quantization, a color with pixels on both sides of the cut-out is split in two, the background's half put on the
   look and the subject's kept; a subject's color closer than the margin to one on the look merges into the look's.
   With My paints, the subject's colors are chosen from the paints (and their mixes), and the background's are those
   the picture as mapped gets without them, so a gray ground keeps its steps rather than the few grays nearest the
   paints; the colors each side doesn't use are dropped, and the mixed colors listed last.
   The subject shares the legend with the look's steps, so it keeps fewer colors than on a color page. In Grays at
   Medium, on the 13 of the 17 photos and paintings with a subject to cut out, the background's paint was 99.8-100%
   on the ramp, the subject a median 3.0 ΔE00 from the color page's (0.6 to 5.7 by picture), and the regions −37% to
   +4% against the color page. Without the cut-out (here the forest, the dusk lantern, the sunset and Times Square)
   the page is in the look throughout, with a notice.

1. **Quantize.** The image is smoothed with an edge-preserving bilateral filter and reduced to a small palette of flat
   colors by k-means clustering in CIELAB. Colors a painter could not tell apart or mix, closer than the color margin
   (4 ΔE00 at every level), are then merged into the color their pixels average to, so a photograph of fur or stone
   comes back with a handful of clearly different browns instead of twenty near-identical ones. That is why the legend
   can be shorter than the difficulty asked for.

   K-means spends its colors where the pixels are, so a small face would get none of its own and be painted in the
   colors around it. The faces found count as at least one color's average share of the picture (1 / colors) while
   the colors are found: a small face's pixels are repeated until they weigh that much, and a larger face is left
   as it is.

   Colors must also stay apart on paper. Paper and paint have a darkest black (about L* 25), so the merge goes on with
   the colors as printed: black point compensation squeezes the darks toward the paper's black and toward neutral, and
   leaves mid-tones and white alone. A dark picture's ground, a night sky or a painting's dark background, otherwise
   takes many near-blacks that print as one. Colors mostly in the faces and the subject keep the screen's margin, and
   the slots the merge frees are asked of k-means again, up to twice, so the legend keeps its count and spends it on
   the picture's other colors. A picture without such darks gets the same palette as before; coloring on a screen
   turns this off.

   With colors the painter **always uses**, k-means holds them fixed. OpenCV's k-means moves every center, so this is
   Lloyd's algorithm over an even sample of the picture: the free centers seeded as k-means++ seeds them, counting
   the fixed ones among the centers already chosen, then each pixel to its nearest center and each free center to the
   mean of its pixels until they settle. The merge merges a color near a fixed one into it, which stays where it is,
   and never merges two fixed ones; as paper shows the colors, a pair with a fixed color keeps the screen's margin, as
   the faces' colors do, or a fixed near-black would take every dark blue of the picture. The fixed colors come out
   exactly as given, not as Lab's 8 bits bring them back.

   With **Colors from: My paints**, the palette is chosen from the painter's own paints instead of found by k-means:
   which of them paint the picture best is a facility-location problem (the set whose nearest paint is closest to
   every pixel, by CIEDE2000, the faces' and the subject's counting twice), solved greedily, within 1 − 1/e of the
   best, and improved by swapping a paint taken for one left over while that helps. It works on the picture's colors
   counted into bins rather than its pixels, so it takes a fraction of a second. The same margins hold: a paint is
   never taken within the color margin of one already taken, on screen or as printed.

   With **Mix colors from my paints** as well, the palette may also take colors mixed from two of the paints, in
   1 + 1, 2 + 1 or 3 + 1 parts (their colors predicted as below). The paints come first, chosen exactly as without
   mixing; then, while Colors leaves room, the mix that brings the picture nearest is added, but only if it earns its
   place: the pixels it would take over (those nearer it than every color taken) come at least **3 ΔE00** nearer on
   average, above the ~2.3 at which a difference starts to be seen, and they are at least **1%** of the picture, the
   faces' and the subject's counting twice. A mix added later can take pixels from an earlier one, so each is checked
   again against all the others and dropped (and its room offered again) if it no longer meets the rule. A mix is
   never within the color margin of any paint, chosen or not (the paint does it without mixing), nor of any color
   taken. How many mixes a page gets follows from the picture and the paints: on the 13 benchmark pictures of 1.0.21 at Medium,
   the five primaries get 5.7 mixes on average and bring the page from 14.3 to 8.5 ΔE00 from the picture, a
   24-pencil box 4.0 (8.7 to 6.3), 48 paints spread over the gamut 2.2, and six grays almost none, as mixing two grays
   rarely brings anything clearly closer. Against taking every mix that helps at all, the rule keeps 85-97% of the
   gain with about half the mixes. Only the bins a mix could be nearer than the paints are measured against it
   (CIEDE2000 is never less than a third of the Lab distance), which keeps the step to a few tenths of a second.

   The legend can also say how to mix each color from the painter's paints. Mixing paint is subtractive, so averaging
   RGB is wrong (blue and yellow would make gray). Each paint's color is turned into a reflectance curve, 38 samples
   from 380 to 750 nm, as a weighted sum of seven primary curves (spectral.js's variant of Scott Burns' method, which
   gives back exactly the same color); the paints are mixed by Kubelka-Munk theory, averaging their absorption over
   scattering (K/S) with each share weighted by its luminance; and the mix's curve is seen as sRGB under D65 again.
   Every pair of paints in every ratio of whole parts up to 10 is mixed once, triples among each color's most
   promising paints, and the nearest mix by CIEDE2000 is the recipe. A recipe is an estimate: it is mixed from the
   paints' screen colors, not from measured pigments, and real tubes vary by brand and batch.
2. **Regionize.** Same-color pixels are grouped into connected regions; regions smaller than the difficulty's
   threshold merge into the neighbor they share the most boundary with, and neighbors left sharing a color by that
   merge become one region, so the page never draws a line between two areas the painter fills alike. A region's
   size is weighed pixel by pixel: a pixel in a face or the subject counts several times (*Face and subject detail*),
   so regions there may be smaller, and the weights are kept in quarters of a count, in whole numbers, so a part of
   the page can also count less than once and its regions must be larger.
3. **Widen (the brush rule).** Anything a brush cannot paint is given away. Every part of a region narrower than the
   brush (1 mm at Beginner to 0.5 mm at Realistic, on paper) goes to the region whose paint reaches it first, and a
   region thinner than that everywhere disappears into its neighbors, so the page asks for no stroke too fine to make.
   With the *sharpest corner* setting below 180°, a corner down to that angle keeps its point where the picture shows
   it plainly, and a triangle stays a triangle; the spikes of fur and foliage, which crowd within a brush's width of
   each other, are rounded off all the same.
4. **Settle.** Where a photograph is textured its colors alternate faster than a brush is wide, and the edges between
   regions come out ragged. So every pixel near an edge votes: it takes the color that holds the most of the page
   around it, weighted over about a brush's reach, with each color counting less the further it is from the pixel's own
   color in the picture. Where the picture has an edge of its own the pixels on each side suit their own color far
   better, and the edge stays on it; in fur, where they suit both alike, the edge runs smooth. The regions are then
   rebuilt by steps 2 and 3, so everything they promise still holds.
   With **Edges: Straight** the page's regions are then made into facets (a stage of its own, after the regions are
   made and before the painter's edits): the crack graph is walked into one path per boundary between two junctions,
   and each path is simplified on its own by Douglas-Peucker to the fewest straight sides that stay within
   **Straightness** of it, its junctions held, so the two regions either side of a boundary go on sharing one line and
   the page stays closed. A closed boundary with no junction (an island) is simplified to its own size, so a small
   region is a small polygon, not a sliver. The regions are filled again inside their straight outlines, by the
   even-odd rule on the pixels' middles (the fill a page drawn larger uses); a pixel no outline covers, or whose
   region would touch one it never touched, keeps its region, and a boundary beside pixels in no region (line art's
   ink, a blank background) is left as traced. The brush rule of step 3 then holds again, so no part of a facet is
   narrower than the brush. Line art keeps its own lines. With Smooth the stage doesn't run, and the page is as it was.
   With **Make: Stained glass** the pieces are held to what a glazier can cut. The brush is at least the **Narrowest
   piece** and the smallest region at least the **Smallest piece** (a coarser Difficulty keeps its own), and no region is
   smaller in a face or the subject. Then a stage of its own, after the regions are made, cuts every piece that glass
   can't be cut to: the convex hull of a piece's outline gives its inside curves (convexity defects), and one deeper
   than **Deepest inside curve** of its opening, or a ring round another piece, is cut in two by a straight line (two,
   for a ring) from the deepest point of the curve, or from the hole, to the nearest point of the outline that keeps
   both parts at least the smallest piece, trying others where the first would leave a part too small. The line is
   one more boundary between two regions of one color, so the page draws it as it draws every boundary. Line art keeps
   its own lines and is made to paint by numbers. With Paint by numbers, and with Faux stained glass, the stage doesn't
   run, and the page is as it was.
5. **Draw.** The boundaries between regions are traced from the region map along the cracks between pixels, and each is
   drawn once, as a single line its two regions share, so no boundary is doubled or left out. Each line is smoothed
   along its length to take the pixel staircase off it, but never by more than a pixel, so the page stays closed.
6. **Ink.** Lines go down as a round pen 0.2 mm across (by default), a size on paper, on a grid four times finer than the
   page and averaged back down, which anti-aliases them and lets them be thinner than a pixel. Lines and numbers print
   gray rather than black, so they vanish under the paint meant to cover them, in two grays: the lines and the numbers
   inside their regions in one (L* 34 by default), and the numbers written outside with their leaders in a lighter one
   (L* 70), so the two kinds of number are told apart at a glance. Leaders are half as wide as the lines by default.
7. **Number.** Every region gets its number, never smaller than 3 pt on paper by default (1 pt at the least), and never
   where any of a line's ink falls. The preview draws none under 10 px either, in whole pixels; the page laid out to
   print, which every export and the zoom are drawn from, places its numbers again for vectors, at any fraction of a
   pixel, as small as the setting asks, its text boxes measured on the font's outline rather than on Pillow's rasterized box, and only
   its numbers change: its regions are the preview's. It goes at the region's most interior point if it fits there; otherwise wherever in the region it
   keeps farthest from the lines, made smaller if it has to be. A region too small even for that has its number written
   just outside it, with a leader line running to a dot inside it; and one left no room even for that, in a cluster
   of tiny regions, goes smaller inside its region, down to half the smallest size, before it is written across its
   lines. No number goes within about 0.5 mm of a line of text.
   A region pinched so thin that it reads as two regions -- its lines close it off somewhere, or its paper narrows to
   less than 0.35 mm between them -- gets its number on each side as well: the sides are found by eroding its paper
   with a disk that wide and growing each part left back over it, each pixel joining the part it reaches first along a
   path through the paper, never across a line. Those numbers are placed after every region's own, in the room left,
   so no region's own number moves.
8. **Print size.** A page is made once, at its working size, where its brush is 4 px across: about 1,100 px along a 3:2
   picture's long edge at Beginner up to 2,200 at Realistic on A4, from the picture scaled up (bicubic) where it has
   fewer pixels, since a brush only a pixel or two across can't tell a region from a sliver. It is laid out to print
   once, at 300 dpi on its paper, from its own geometry: each region filled inside its smoothed outline, the lines
   scaled, the printed ink inside its own smoothed outline, the letters taken again from the picture at that size, and
   the numbers placed there in fractions of a pixel. Every export is drawn from that layout: the PDF as vector art, a
   PNG as the PDF's page rendered in pixels (by QtPdf). So an export always has its preview's regions, colors and
   legend, and the PDF and the PNG number the page the same way. The PDF is written in paths PDFium (the renderer in
   QtPdf, Chrome and Edge) draws whole: it stops a path past about 4.2 million coverage cells, the pixels its outline
   crosses, which the lines of a dense A2 page reach at 300 dpi. So the lines go in a few groups, by where they lie down
   the page, a paint's area in groups of its shapes, each with the holes in it, and line art's ink, one shape with
   thousands of holes, in bands that overlap by half a millimeter: each path kept to a quarter of the limit at the
   largest PNG.

## Line art

A cartoon or comic is flat fills with dark ink lines between them, and those lines are printed, not painted. The
pipeline tells such a picture from a photograph and finds its ink without being told its colors: a line is dark against
what lies beside it (a morphological closing estimates the paper around every pixel) and at most 5 mm wide on paper,
and a picture is line art when its fills are flat and deep lines cover enough of it. A deep line counts only in a
connected stroke at least 20 mm long: a drawing's outlines are, while the shade between a forest's needles or a garden's
leaves at dusk is dark against light in specks, and would otherwise make a photograph with large, flat shadows pass for
line art. Its page is then drawn from its ink:

- the ink is printed solid, in the artwork's own tone, and it is the line wherever it runs: no line is drawn beside it
  and no number goes on it;
- the colors are the fills' own, picked from a color histogram, never within the margin of a color already taken, so
  the legend offers the colors the artist chose rather than k-means averages;
- the regions are the areas the ink encloses. Hatching encloses nothing: the paint goes over ink thinner than 1.5 mm,
  so a hatched patch is one region in its own color, while bolder ink, an outline or a black shape, is never painted;
- a shape the ink encloses on its own, a finger or a button, keeps its number whatever the smallest region, as long as
  a brush fits in it; pockets a brush cannot reach against bold ink are left as bare paper.

## Faces and the subject

People notice a wrong face far more than a wrong patch of grass. Two small detectors ship with the app and run
offline: **YuNet**, a network for photographed and painted faces (trained on people, it finds a cat's or a lion's face
too), and **lbpcascade_animeface**, a cascade for drawn faces. A face narrower than 15 mm on paper is left out: its eyes
would be narrower than a brush.

On a photograph or painting, a region inside a face may be a quarter of the difficulty's smallest area, so eyes, a nose
or a mouth keep regions of their own. Thin dark marks that no brush could paint, such as pupils, the lines of eyelids
and lips, or the dots whiskers grow from, are printed instead, solid, as line art's ink is. A face's skin or fur is
settled into a few large tones: each region there takes the palette color nearest its own pixels, and joins a neighbor
wherever that changes its color by less than 1 ΔE00.

A page should also spend its detail on what the picture is of rather than the wall, sky or grass behind it. A third
network, **U²-Net-p**, looks at the whole picture and says where its salient object is; regions inside that subject may
be a quarter of the smallest area too. A picture with no one thing to look at, such as a crowded street, has little or
no subject. The *Background* choice works the other way round: everywhere but the faces and subject, a pixel can
count a half or a quarter toward its region's area, so the regions there must be twice or four times the smallest.
*Leave blank* goes further and paints the subject alone. U²-Net-p's subject is a rough region, right for weighting
detail but not for a cut: it misses half a lion against grass. So a larger network, **BiRefNet-lite** (bilateral
reference for dichotomous segmentation, run at 768 × 768 by ONNX Runtime), cuts the subject out to the pixel, once per
picture. The colors are chosen from the subject's pixels alone. The regions are built with each palette color doubled,
one copy inside the cut and one outside, so no region can span it and the brush rule holds on both sides; the
regions outside become paper, and their boundaries are drawn as a light sketch, under the page's lines and with no
numbers. With no subject, one filling the frame, line art, or no model, the page is made as is and says why.
The painter can also say it by hand with the *detail brush*. A stroke moves two levels, each by its own strength (0
to 3 steps). The *detail*: each pixel's weight starts where the app put it, and each step doubles it ("more") or
halves it ("simpler"), clamped at every stroke to 16 times and an eighth of a count. The *smoothing*: how far the vote
that settles the edges (below) reaches there, a quarter less for each step of "more" (none after four), and for each
step of "simpler" half again as far, held twice as loosely to the picture's own edges (twice the reach and a quarter
of the hold after two); a longer reach alone hardly moves an edge the hold keeps on the picture's. The eraser puts
back the app's own on both, and the brush rule holds at every level. Smoother edges merge some small regions too: a
stroke of smoothing alone keeps the count on foliage and lowers it on fur. Strokes are kept as shares of the picture's width and
height, with the brush a share of its long edge, and drawn to a mask at the page's size, so a preview and an export
read the same parts of the picture.

## Edits by hand

Once a page's regions are made, the painter's own edits are made on them, in the order they were made. A *recolor*
paints a region in another color: the palette's nearest, if one is within the color margin of it, or else a color of
its own, added to the legend (with *Mix colors from my paints*, the mix of the paints nearest it, with its recipe). A
*merge* joins a region to one it touches, in that one's color. Either way, the region then joins every region of its
new color it touches, as the regions' own step does, so no line divides one color; and two areas parted by line art's
printed ink stay two, as no merge crosses it. Neither makes a region thinner, so the brush rule holds, and the numbers
are then placed as on any page: those of the regions edited move, and the few beside them whose room the edit changed,
nearly all on leader lines (about 1 in 100 of the others on the benchmark pictures, all near the edit).

A *split* cuts a region along a line drawn across it: the line runs from pixel to pixel side by side, never only
corner to corner, so it parts what it crosses, and its own pixels go to the parts either side. If it crosses several
regions, the one most of it lies in is cut. Each part takes the palette color nearest its own pixels in the picture,
so a region that took in two things is told apart, and then joins the regions of its color it touches, but never the
other part. The brush rule holds here too: a split that would leave a part smaller than the page's smallest region,
or one a brush kept inside it can't reach half of, isn't made.

An edit names its regions by points in the picture, as shares of its width and height, never by the regions' numbers,
which change whenever the page is made again. So a page made again with other settings, or at print size, finds the
regions that are there now and makes the edits on them; an edit whose point now falls on a printed line, or whose two
regions no longer touch, isn't made, and the app says why. Only the steps after the regions are done again for an
edit: the regions themselves are kept.

## Text

Signs, titles and captions should still read on the page. A fourth network, **PP-OCRv6-small**'s text detector, run by
ONNX Runtime, finds the lines of text: first at half the preview's size, which finds lettering about 4 mm tall or more,
and where that finds any, again at twice that size from the source's own pixels, which finds small print down to about
1.7 mm. A picture without text pays only for the small first look.

The page prints the letters in each line found and nothing else in its box: the letters solid in the ink's tone, their
ground bare paper, whether they are darker than their ground or lighter. Which side of a line is its letters is told by
three cues, two of which must agree. The ground is found around every pixel with a morphological closing (or opening,
for light letters), so a gradient, a band or a glow behind the letters prints nothing; the letters' outline is traced
on a grid four times finer than the page, so the PDF prints it as smooth vector art.

## Page facts

Once a page is made, it is measured once more, off the interface's thread, for what a painter asks first
(`core/page_facts.py`): how hard it is, how long it takes, and how much paint. Nothing here changes the page.

- **Difficulty**, 1 to 10. Kit makers grade by colors (about 24 for beginners, 36 intermediate, 48 and more advanced)
  and by how small the areas to paint are. The score has three parts, each from 0 to 1 between two anchors: the
  colors (8 to 48), the median region on paper (100 mm² to 2 mm², on a log scale, so each halving counts alike) and
  the share of regions numbered on a leader line (10% to 70%). They are weighed 0.30, 0.45 and 0.25, and the sum is
  spread over 1 to 10; the two parts adding most are named. The region count is left out, as it grows with the sheet.
  On the benchmark's 22 pictures on A4 the presets' medians are 4, 4.5, 5, 6 and 7, and each picture's score rises
  from Beginner to Realistic but for the synthetic scene, whose page is the same at every level.
- **Painting time**, measured on the page as it is on its sheet, so a larger sheet, with larger regions and longer
  outlines, takes longer. A quick painter takes 5 seconds a region (finding its number, loading the brush: an
  assumption), paints along its outline at 11 cm a minute and fills its area in at 11 cm² a minute, coat by coat; a
  slow one twice as long. The outlines are every region's, so a line between two regions is painted along twice; they
  are counted along the region map's pixel sides, times π/4, the mean ratio of a curve's length to its staircase's.
  The two paces are fitted, by least squares on the log of the hours, to what kit makers state: 500 to 800 numbered
  sections 15 to 25 hours and 1,200 to 1,800 sections 30 to 50 hours on a 40 × 50 cm kit
  ([Paint Kit Studio](https://paintkitstudio.com/collections/paint-by-numbers), their outlines from the shape of the
  benchmark's regions), and 2 to 6 hours for a small kit about 20 × 25 cm
  ([Painting by Numbers Shop](https://paintingbynumbersshop.com/blogs/blog/how-long-does-paint-by-numbers-take),
  [Davincified](https://www.davincified.com/blogs/paint-by-numbers/how-long-does-paint-by-numbers-take-beginners-guide);
  the benchmark's 22 pictures at Beginner on that sheet standing for it). The claims disagree with each other by about
  a third either way, which no choice of paces removes; they are sellers', not timings. As a check, the benchmark's
  median page at Medium on a 30 × 40 cm canvas comes to 11 to 22 hours, where makers state 10 to 20.
  Coloring on a screen with a brush, not a fill tool, a quick painter takes 12 seconds a region: picking its color,
  zooming to it, tracing and filling it with a stylus, with no paint to load or brush to rinse. Nothing is published
  to fit it to, so it is an assumption. The sheet tells only through how many regions the page has, as the painter
  zooms in to work.
- **Paint**: a color's area on paper, in 2 coats, at 100 cm² a milliliter (Liquitex states about 400 square feet a
  gallon for its soft body acrylic, 98 cm²/ml; Golden 250 to 400), with 20% to spare (the usual advice is 10-20%); a
  color mixed from the painter's paints is split among them by its recipe's parts. No kit maker publishes its pots'
  size to check against.

Each of those numbers is a setting (Document > Advanced > Page facts), and the facts follow it at once. With **Page
facts on the legend**, an export works them out for the page it writes, at print size, and its legend prints them:
a paragraph wrapped to the legend's width, and each color's milliliters on its name's line, the name wrapped short of
them so that no cell grows.

For the methods behind each step, see [Techniques](Techniques); for the code, [Architecture](Architecture).
