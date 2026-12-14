# Design decisions

Why Tessellatum works the way it does, and the ideas it tried and left out, each with the evidence behind it. Most
of what was left out was built far enough to measure first.

## How a page is made

**Models find, rules build.** Neural networks find what matters in a picture: faces, the subject, lettering. The
page itself (its colors, regions, lines and numbers) is built by classical algorithms with stated rules. So the same
picture and settings always make the same page, each setting means one measurable thing, and a face the model misses
makes a plainer page rather than a broken one.

**Rules are physical.** A page is painted on paper, so its limits are set in millimeters and points at print size
(the narrowest shape a brush can fill, the smallest number you can read), not in pixels or shares of the picture.
The same picture printed larger gets more detail, because more of it is paintable.

**Everything runs on your computer.** The models ship with the app, or download once, and no picture leaves the
machine.

**Measured before it's merged.** Every change to the pipeline is benchmarked against the version before it: about 80
metrics on 22 pictures, at five levels and two sizes. A group of pictures that gets worse by more than three standard
errors of the noise is a regression. Where pages are meant to stay the same, the regions and drawing are checked
pixel for pixel against a reference implementation.

**Edits are kept as places, not as regions.** A merge, split or recolor is stored as points on the picture. When the
page is made again (new settings, a new crop), the regions change and get new numbers, but a point still names the
same place, so the edit follows it.

## Tried and left out

**Cleaning up halo strips automatically.** A soft edge can leave a thin strip of in-between color. A rule found them
on a synthetic test, but on 17 real photos and paintings only about a quarter of what it flagged were halos; the rest
were real shading, folds and fur. Left out: the region editor's merge fixes the odd strip by hand.

**Detailed face parts from a face-mesh model.** MediaPipe's face mesh finds eyes, brows and lips, and its license and
conversion were fine. But on the benchmark's faces it changed nothing measurable, put 5 to 7 more numbers on features
per face, and today's pages already lose no feature. Left out, with the recipe kept for a feature that needs face
parts.

**Paint kits named after real paint brands.** No maker checked publishes its color data under terms that allow reuse.
Left out; the generic kits carry Colour Index pigment codes instead, so a painter can match them to any brand.

**Less detail where two subject finders disagree.** Giving extra detail only where a quick subject finder and the
precise cut-out agreed cut the regions and the numbers on lines a lot. But looking at the pages showed why: the quick
finder misses parts of real subjects (a lion, a castle's lower floors), so the detail came out of the subject itself.
Left out, and since then a smaller count doesn't count as a gain until the pages have been looked at.

**Image effects before the page is made.** Sharpening, grain, blur, vignette, glow, halftone and the rest were each
measured on 14 pictures. Fine effects mostly don't survive the brush (30% or less reaches the page), sharpening adds
8% to 69% more regions and turns photos into line art, and the broad effects survive but change a page no more than
an invisible change in brightness does. Left out, except the color splash (the subject in its own colors, the background
in a look such as grays), which became the Subject in color option.

**Boosting color to make pages less dull.** Pages are 4% to 8% duller than their pictures, but mostly because a
region averages the hues inside it. Restoring the color made the painting further from the picture. Left out.

**Lifting dark shadows so near-blacks print apart.** A lift big enough to help moved the whole page far from the
picture. Left out; the app advises instead.

**Grid crafts and color separations as output modes.** Cross-stitch, beads, diamond painting, pixel art and layered
vinyl were prototyped on the same pictures against the plain method existing tools use, at the same number of pieces.
The plain method matched the pictures as well or better. Left out; stained glass, mosaic and a straight-edged style,
where Tessellatum's rules did better, are the modes being built.
