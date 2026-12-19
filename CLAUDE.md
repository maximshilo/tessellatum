# Working in this repo

## Start here

Before changing the generation pipeline, or planning work on it, get
familiar with how its output is judged:

- `benchmarks/QUALITY_BENCHMARKS.md`: what a good paint-by-numbers page is
  for each kind of image (photos, bold-line cartoons, faces, text) and how
  each property is measured.
- `benchmarks/README.md`: the speed + quality benchmark harness and its
  pass/fail verdict.

Longer-running work is planned and tracked in `plans/`. It is git-ignored,
so it only exists in a local checkout. If it exists, read `plans/README.md`
first and follow it: work from the active plan, and update task status and
the progress log before you finish.

## Public repo — no sensitive info

This repo is public. Never commit secrets/API keys/tokens, real personal
data, or local machine details (absolute filesystem paths, usernames,
internal hostnames, etc.). Sample/test assets must be synthetic or
otherwise safe to publish, not pulled from anything private. Photos can
carry metadata (EXIF/XMP: GPS position, author, camera serial numbers):
strip it before committing an image. `tests/sample_images/` may also hold
local-only images that must not be committed; only commit images whose
license has been confirmed, and list each one's source and license in
`tests/sample_images/SOURCES.md` (it also has the rules for adding images). If you
generate scratch/debug files while working, keep them out of the repo
(the scratchpad directory, not a tracked path) rather than relying on
.gitignore to catch it after the fact.

## Branching & versioning

- Never commit directly to `main`.
- **A plan gets its own branch.** Each plan in `plans/` is a milestone, so
  it reaches `main` whole, once, after the user has tried it:
  1. When a plan starts, branch the plan branch off `main`, named after the
     plan (e.g. `brush-levels`), and push it.
  2. Each task gets a feature branch off the plan branch
     (`feature/<name>`) and a PR whose base is the plan branch
     (`gh pr create --base <plan>`). Merge it into the plan branch yourself
     once CI is green; the user doesn't review these.
  3. If `main` moves while the plan runs, merge `main` into the plan branch
     (in a PR like any other change) before the final review.
  4. When every task is done, tell the user and give them the plan
     branch's last commit to review and try by hand. Fix what they find on
     further feature branches into the plan branch.
  5. Only once they approve it, open one PR from the plan branch into
     `main` and merge it on green CI.
- Work outside any plan (a one-off fix or change) branches off `main` and
  its PR targets `main`, as before.
- Bump the patch version for every feature/fix, kept in sync in both:
  - `pyproject.toml` (`[project] version`)
  - `src/tessellatum/__init__.py` (`__version__`)
  Use a minor/major bump instead only when the change clearly warrants it.
  Every feature PR bumps it, also into a plan branch, so a plan's tasks are
  consecutive versions.
- Push the branch and open a PR with `gh pr create` rather than merging
  locally; never push to `main` or a plan branch directly.
- Add the version's entry to `CHANGELOG.md` in the same PR.
- Benchmark a pipeline change against its PR's base: the plan branch for a
  task in a plan, `main` otherwise.
- CI runs on PRs into any branch. macOS runners (tests, layout) are sometimes not acquired
  ("not acquired by Runner"): that is GitHub's capacity, not a failure of
  the change; re-run the failed jobs every 30 minutes rather than merging
  past them.
- Releasing is a separate step, done when the user asks to ship: after the
  PR into `main` is merged, tag the merge commit `vX.Y.Z` (matching the version) and
  push the tag. `.github/workflows/release.yml` then builds the app for
  Windows and Linux, self-tests each build, and publishes them as one
  GitHub release whose notes are every `CHANGELOG.md` section since the
  previous release. Once it is published, build the macOS app apart (its
  runners went unacquired too often to hold the release up):
  `gh workflow run release-macos.yml -f tag=vX.Y.Z` builds and checks it,
  attaches it to the release and rewrites the notes' macOS line. If its
  runner isn't acquired, re-run it every 30 minutes as for CI.

## Public presentation: README, wiki, gallery

The GitHub page showcases the project, so it has to stay true as the code
changes. Update it in the same PR as the change it describes:

- `README.md` is the landing page: brief, leading with the machine-learning
  and image-analysis techniques and tools the project uses; no
  implementation detail (that goes in the wiki). Keep its numbers (tests,
  settings, preview times) and its technique list current.
- The wiki's source is `wiki/` in this repo. `.github/workflows/wiki.yml`
  publishes it to the GitHub wiki on every push to `main` that touches it
  (a plan's wiki edits go live when the plan is merged into `main`),
  overwriting edits made in GitHub's editor, so edit `wiki/` only. A change
  to behavior, settings, techniques, architecture or the workflow updates
  the matching page (`User-Guide`, `How-It-Works`, `Techniques`,
  `Architecture`, `Quality-and-Performance`, `Development`).
- `docs/make_assets.py` regenerates the gallery, the README banner and the
  social preview from the sample images with the current pipeline;
  `docs/make_screenshot.py` the app screenshot. Rerun them when pages change
  visibly, and before a release. The social preview is uploaded by hand
  (Settings > Social preview): tell the user when it changed.
- The repository's About (description, topics) and badges should match what
  the project is; mention it to the user when a change makes them stale.

## Fitting a feature into the app

A feature isn't done when it works; it's done when a painter finds it where
they'd look. Hand tests keep catching features reachable only through a menu,
so for any change to the UI:

- **Spec before code.** Name the neighboring features, the surface it lives
  on, and the painter's journey with its click count. Fill in how it behaves
  in every state it meets (edits, looks, blank backgrounds, export), and
  agree the wording.
- **A menu is never a feature's only home.** It can mirror the feature, but
  the real entry is where the painter's attention already is (the sidebar,
  the canvas, the toolbar).
- **Show a thin working slice early**, before the plan is nearly done, not a
  finished UI at the end.
- **Run the journey yourself in the real window** before calling a task done,
  and say what you saw. Passing tests aren't the check.
- If `plans/UX-INTEGRATION.md` exists, it has the full checklist.

## Running

```
py -3 -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
.venv\Scripts\python -m tessellatum.main
```

## Tests

```
.venv\Scripts\python -m pytest tests/
```

## Benchmarks

Benchmark any change to the generation pipeline (`src/tessellatum/core/`)
for speed *and* output quality against `main` before opening the PR (in a
plan, against the plan branch: put its name in place of `main` below):

```
.venv\Scripts\python benchmarks\bench.py run main WORKTREE
.venv\Scripts\python benchmarks\bench.py compare main-<commit> worktree-<commit>-dirty
```

Add `--holdout` to the last run before the PR, and never while tuning: the
holdout images are judged once, on the change as it will be merged.
See `benchmarks/README.md` for what is measured and how the quality verdict
works, and `benchmarks/QUALITY_BENCHMARKS.md` for the quality goals the
metrics serve. The region and rendering stages are checked for pixel-identical
output against the original implementation kept in `tests/reference_impl.py`
(`tests/test_regions_equivalence.py`); if a change is meant to alter their
output, update the reference deliberately and say so in the PR.

## Building a standalone app

See `packaging/build_windows.ps1` / `build_linux.sh` / `build_macos.sh`.
The real output is `dist/Tessellatum/` — PyInstaller's `build/` folder is
just scratch space, never the thing to run.
