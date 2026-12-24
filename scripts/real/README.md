# Real-capture pipeline

These scripts take a real machine from a phone video to guidance steps shown in the app. The flow changed after the first run (2026-12-14): the first run is kept as a record at the end of this file, under "The first run (2026-12-14), as it was run".

Why it changed, and what each change was for, is in [docs/real-capture-improvements.md](../../docs/real-capture-improvements.md). Its section "Status on 2026-12-22" says what has been checked, and on what data.

Run everything from the repository root.

## The environments

Two Python environments are used.

| Environment | What runs in it | Where it is described |
|---|---|---|
| `.venv` (the project's own) | everything except the steps below: prep, lift, merge-parts, the click page, the first-pass labeller (`propose_spots.py`), annotation, `extend_task.py`, export, evaluation, the server, `transfer_demo.py`, `build_plan.py` | `pyproject.toml` |
| a GPU environment | decoding the videos and rebuilding a work folder (`rebuild_work.py`), training the splats (`train_splat.py`), `python -m cwar capture` | one of the two files below |

There are two files for the GPU environment. Use the one that fits the GPU.

| File | Made on | Contents |
|---|---|---|
| `requirements-gpu.txt` | the first run, RTX 4060 Laptop | Python 3.10, torch 2.4.1+cu124, the prebuilt gsplat 1.5.3 wheel for that torch; a uv venv in `..\.venv-gpu` |
| `environment-gpu.yml` | 2026-12-19, RTX 5060 Laptop (driver 591.91) | conda-forge: Python 3.12, pytorch 2.13.0 (CUDA 13.0 build), gsplat 1.5.3, opencv-python-headless 5.1.0.95, pycolmap 4.2.1 |

Why the first cannot be used on an RTX 50-series GPU. As far as we know, PyTorch supports those cards (compute capability 12.0) only from 2.7 with CUDA 12.8 builds. gsplat publishes prebuilt Windows wheels only for torch 2.4 with CUDA 12.4 (looked up on 2026-12-19). Its PyPI package compiles CUDA code on first use, which needs a compiler and the CUDA toolkit. That torch 2.4.1+cu124 cannot drive an RTX 5060 was not tested: it was never installed on that laptop.

`environment-gpu.yml` restates the two micromamba commands that made the environment on 2026-12-19, with the versions they resolved to and the smoke test's output. Creating an environment from the yml file itself (`micromamba create -f`) has not been run. The environment has no pytest and nothing of the project installed: the scripts put `python/` on `sys.path` themselves.

In the commands below, `$GPY` is the GPU environment's Python and `$PY` the project's (Git Bash):

```bash
GPY="C:/Users/<you>/.cw-mamba/micromamba.exe run -r C:/Users/<you>/.cw-mamba -p C:/Users/<you>/.cw-mamba/envs/gpu python -X utf8"
PY=".venv/Scripts/python -X utf8"
export CWAR_MODELS_DIR=models     # SAM and DINOv2 weights; this is also the default (<repo>/models)
```

The capture reviewer found that `python -m cwar capture` in the GPU environment works only when run from `python/`. From the repository root it fails with "No module named cwar".

## Rebuilding a capture's work folder on another machine

`captures/<clip>/work/` (frames, COLMAP model) is git-ignored. Making it again with `python -m cwar capture` runs COLMAP, which took 3 h 50 min for one clip. `rebuild_work.py` writes it from the raw video and three files that are committed with every capture.

```bash
$GPY -I scripts/real/rebuild_work.py IMG_0030 "<folder with the videos>/IMG_0030.MOV"
```

Use `-I` when the video comes from a download: Python then loads no code from the current folder or the script's folder.

What it needs: the raw video (its byte count must equal the one in `report.json`), and `captures/<clip>/report.json`, `cameras.json` and `points3D.ply`. It needs OpenCV and pycolmap, not a GPU. Decoding a two-minute 4K clip takes about 8 minutes when nothing else runs.

| Option | What it does |
|---|---|
| `--captures DIR` | the folder with the captures (default `captures`) |
| `--skip-frames` | write the model only; do not decode. The frames already in `work/frames` must be byte for byte those of the last decode that passed (check `frames_verified`) |
| `--allow-other-video` | accept a video with another byte count (a re-muxed copy); the other checks then decide |
| `--force` | rebuild although `work/` holds a real COLMAP model. The model, `work/frames` and `work/sharpness.npy` are renamed (`sfm.colmap.json`, `sparse/<N>.colmap`, `frames.colmap`, `sharpness.colmap.npy`), never deleted. If one rename fails (on Windows, typically a frame open in an image viewer or an Explorer preview), the renames already done are undone and the run is refused (exit 2, one line that names the path). Close the program and run `--force` again |

What it writes, all in `captures/<clip>/work/`:

| File | Content |
|---|---|
| `sfm/sparse/<N>/cameras.txt`, `images.txt`, `points3D.txt` | a COLMAP text model: one camera, the registered images, the points |
| `frames/<index>.jpg` | the registered frames, decoded from the video (JPEG quality 95) |
| `sharpness.npy` | the sharpness of every decoded frame |
| `sfm.json` | `report.json`'s sfm block, the registered names and a `"rebuilt"` note. Written last, and only when no check failed |
| `rebuild.json` | every check, what was not run, the selected frames that are not rebuilt, `usable`, and the SHA-256 of every frame (`frames_sha256`) after a decode that passed |

The checks, and what each one protects against:

| Check | Fails when |
|---|---|
| `video_bytes` | the video is not the one the capture was made from (another byte count). Nothing is written |
| `model_reads_back` | pycolmap reads the text model back with other poses, points or camera than the exports |
| `decode` | the decoder gives another number of frames, or frames of another size. A decoder that returns the frames unrotated (landscape for a portrait capture) fails here; there is no option to turn them |
| `selection_reproduced` | the frames are not the ones COLMAP got: each registered frame must again be the sharpest of its window. This is the only check that sees frames one video frame off |
| `frames_match_poses` | the frames do not belong to their poses. Only frames whose error under their own pose and under a neighbour's differ by more than 2 grey levels count; at least 8 must count, and 90% of those must prefer their own pose |
| `frame_colours` | red and blue are swapped, or the colour was lost. Red and green swapped is caught only where the scene has enough green against red. Brightness, the BT.601/BT.709 matrix and the colour range are not judged |
| `frames_present` (with `--skip-frames`) | only some of the registered frames are in `work/frames` |
| `frames_verified` (with `--skip-frames`) | the frames there are not the hashed frames of a decode that passed. Without recorded hashes nothing is written |

Exit codes: 0 every check passed; 1 a check failed (do not use the folder); 2 wrong use or refused (nothing written). A folder is good only when the script exited with 0 and `rebuild.json` says `"usable": true`. When a check fails after the model is written, or the frames differ from their recorded hashes, a rebuilt `work/sfm.json` is removed on purpose, so that `train_splat.py` and `prep_instance.py` cannot start on it. A check that fails before anything is written (`video_bytes`, `decode` on the first frame, `frames_verified` without recorded hashes), like a refusal (exit 2), leaves the folder, and an earlier `sfm.json`, as it was.

What a rebuilt folder lacks: the 2D observations and tracks, `database.db`, `metrics.json`, the contact sheets, and any frame that was selected but not registered by COLMAP (the output and `rebuild.json` say how many). It is enough for `train_splat.py` and `prep_instance.py`.

`python -m cwar capture` refuses a rebuilt folder (one whose `work/sfm.json` has the `"rebuilt"` note) when the stages asked for include `analyse`, `report`, `sfm` without `frames`, or `frames` without `sfm`. Those stages would recompute the report from a model without tracks and overwrite the committed `cameras.json`, `points3D.ply` and `report.json`, or replace the checked frames. It exits with one line starting `capture:` and writes nothing, not even `work/meta.json`; a joint placement (`--joint`) refuses when any of its clips is rebuilt. A new run from the video (stages `meta,frames,sfm,report`: COLMAP again, hours long) is allowed and replaces the rebuilt model with a real one. Before 2026-12-23 nothing stopped this (the capture reviewer reproduced the overwrite on a scratch copy).

Not supported, refused with a reason: joint captures, several clips, several cameras, camera models other than SIMPLE_RADIAL, and captures without a model (`captures/IMG_1837`).

Folders rebuilt before 2026-12-22 have no `frames_sha256`. `--skip-frames` on them fails `frames_verified` and writes nothing; run once without it.

The two machines in `data/real` on the lead's machine were made this way on 2026-12-19, with the lead's own script, from which `rebuild_work.py` was made (it lives in the lead's scratch folder, called `R` here, not in the repository):

```bash
$GPY -I R/rebuild_work.py IMG_0030 IMG_0030/IMG_0030.MOV
$GPY -I R/rebuild_work.py IMG_0031 IMG_0030/IMG_0031.MOV
```

All five checks of that script passed on both clips (the lead's notes, 2026-12-19): the video byte counts, the model read back (245 images and 32,965 points; 243 and 30,900), the decode (7,346 and 7,287 frames), every registered frame the sharpest of its window (245 of 245; 243 of 243), and the walk frames matching their own poses (14 of 14; 15 of 15). `frame_colours` and `frames_verified` did not exist yet. On 2026-12-22 the capture reviewer found the two rebuilt work folders faithful to the committed exports: poses, points, and the frames byte for byte. `rebuild_work.py` itself, run on a scratch copy of IMG_0031, wrote the same model files (once line ends are compared as LF) and the same 243 frames. Both machines were then trained, prepared, lifted and given click pages with the commands of steps 1 to 4 below, which are the lead's commands for the Hamilton Beach. For the De'Longhi they were the same with `IMG_0031`, `delonghi`, `--yaw 18.5` (since 2026-12-23, step 2), `--walk-from 75.5`, `--train-frames 04591`, `--heldout-frames 00063,00316,01580,02669,03597,04389` and `clicks_delonghi.json`. The lead chose `--holdout-every 8`, the training frames and the held-out frames; nobody has confirmed those choices. The machines were then hand-labelled on 2026-12-20 and 21 (the final clicks are `data/real/clicks/redo5/` on the lead's machine), and evaluated on 2026-12-22 (`data/real/eval/pairs-redo5`, and again on the final code in `pairs-final`). On 2026-12-23 the De'Longhi was prepared again with `--yaw 18.5`, lifted and annotated again with the same clicks, and the evaluation ran again (`data/real/eval/pairs-yaw`). On 2026-12-24 the evaluation ran once more with two placements files beside its methods (`data/real/eval/pairs-ai`, step 7), and ten-step copies of both instances were made outside the folder the evaluation scans (`data/real/espresso-script`, step 5). IMG_1843 (a third machine) can be rebuilt, but has no blue ruler: `prep_instance.py` has no scale for it.

## The flow, step by step

### 1. Train a splat with held-out views (GPU environment)

```bash
$GPY scripts/real/train_splat.py captures/IMG_0030 captures/IMG_0030/work/splat-heldout --walk-from 77.0 --fps 59.971 \
    --holdout-every 8 --train-frames 05520,07311 --heldout-frames 00058,00307,01532,02713,03629,04566
```

This trains on the walk at the end of the take (the steps take the machine apart, which a static splat cannot show) and keeps some views out of training.

| Option | Meaning |
|---|---|
| `--walk-from SECONDS`, `--fps FPS` | where the walk starts (required) |
| `--holdout-every N` | hold out every Nth walk view (default 0: none) |
| `--heldout-frames a,b,...` | frame stems to hold out; may be tripod frames from before the walk (at rest, parts taken out) |
| `--train-frames a,b,...` | walk frames that must stay training views whatever N is: the frames the seed clicks use |
| `--iters` (15000), `--down` (4), `--sh` (3), `--seed` (0) | training settings |

Train into a folder of its own (`work/splat-heldout`), then point `prep_instance.py` at it. The held-out views are written to `views.json` and `rgb/` with `"split": "heldout"`, and `train_log.json` reports their PSNR.

Choose the held-out tripod frames outside the spans where a person's face is visible (`captures/<clip>/review.md` lists them), or blur them before the instance or a click page is shared. The capture reviewer found two test photos of the lead's run that show a face: hamilton-beach `00307` (IMG_0030) and delonghi `00316` (IMG_0031). Since 2026-12-23 the face is blurred in those copies (`heldout/`, `test/`, `live/rgb/`) and on the click pages of the two machines, which were built again. The capture folders (`work/frames`, `work/splat-heldout/rgb`) and the raw videos still show it, and `prep_instance.py` copies the unblurred photo again whenever it runs: blur it again after that.

### 2. Make the instance, in a normalised frame (`.venv`)

```bash
$PY scripts/real/prep_instance.py IMG_0030 data/real/espresso/hamilton-beach --ruler-m 0.32 --normalise \
    --splat-dir captures/IMG_0030/work/splat-heldout
```

This scales the splat to metres from the blue ruler, puts +Y up and the origin on the table, and crops to the machine. `--normalise` then turns the frame so that +Z is the machine's front and moves the origin under its footprint, so that two machines get comparable frames.

| Writes | |
|---|---|
| `splat.ply` | the instance splat |
| `train/` | the training views: `cameras.json` and `rgb/` |
| `heldout/` | the held-out views, same layout and frame |
| `test/` | a copy of `heldout/` (without held-out views: every 8th training view, which is not held out) |
| `prep.json` | the transform, the footprint fit (with `--normalise`), the turn (`yaw`, with `--yaw`), how far the machine's top is turned (`top`), and which kind of test split this is |

Other options: `--half`, `--top`, `--floor` (the crop, metres), `--min-opacity`, `--footprint-band`, and `--yaw DEG` (below). Read the output: when it prints `WARNING: the footprint fit is not reliable`, check the frame. Both of the lead's runs printed it. `prep.json`'s `top` block says how far the top quarter of the machine is turned in the frame (`yaw_deg`, from the smallest rectangle round it seen from above). In a normalised frame a turn of more than 4 degrees prints a warning too, with the `--yaw` that squares it.

`--yaw DEG` turns the frame by DEG degrees about +Y after `--normalise`, counter-clockwise seen from above, about the origin; the crop is taken after the turn. Like `--normalise` it changes the frame, so lift, annotate and evaluate again. A frame turned after `--normalise` stays canonical; `--yaw` alone does not make one canonical.

The De'Longhi needs it. The capture reviewer measured its top plate (24 to 32 cm) turned 18.5 degrees in the footprint's frame (2026-12-22); `top_rectangle` reads 17.5 there. So +Z was not its front, and the two machines' frames were not comparable, which weighs on every canonical and different-model number of the `pairs-redo5` and `pairs-final` runs. A top view showed the body square to the axes after a turn of 18.5 degrees, with the portafilter pointing along +Z as on the Hamilton Beach. Since 2026-12-23 it is prepared with:

```bash
$PY scripts/real/prep_instance.py IMG_0031 data/real/espresso/delonghi --ruler-m 0.32 --normalise \
    --splat-dir captures/IMG_0031/work/splat-heldout --yaw 18.5
```

Its top then reads -1.0 degrees; the Hamilton Beach reads +2.25 and is left as it is. The earlier De'Longhi instance is kept in `data/real/backup/delonghi-before-yaw` on the lead's machine, outside the folder the evaluation scans.

### 3. Lift the parts (`.venv`), and merge them if needed

```bash
$PY -m cwar --device cuda lift data/real/espresso/hamilton-beach --masks sam --features dinov2
```

This lifts SAM masks and DINOv2 features from the training views into parts (`lifted/`). It took 339 s and 976 s on the two machines (RTX 5060, the second while other jobs ran), and 1,073 s for the turned De'Longhi on 2026-12-23 (179 parts, as before, while the test suite ran on the CPU). Lift with the features the evaluation and the server will use: a reference lifted with other features is refused in one line (see step 7).

`cwar merge-parts` merges the pieces a part was lifted into, using which pieces the training masks keep together. It was not run on the two real machines, and on the first run's scans merging gave more matches but not more correct placements. Use it when a step's part is split into many pieces and the names stage (step 5) says no piece holds most of it. Name the parts first (merging never mixes names), then:

```bash
$PY -m cwar merge-parts data/real/espresso/hamilton-beach                # writes a sibling folder to look at
$PY -m cwar merge-parts data/real/espresso/hamilton-beach --in-place --guidance data/real/espresso/hamilton-beach/guidance.json
```

`--in-place` writes the merged map to `lifted/` and keeps the old one as `lifted_raw`; a second merge then starts `--from lifted_raw`. After an in-place merge, export again and remap or author the guidance again (`--guidance` remaps a package). `--add-evidence --masks sam` computes the merge evidence for part maps lifted before it was recorded. The thresholds (`--min-comembership`, `--min-pair-agreement`, `--min-view-share`, `--min-coobserved`, `--contact-gap`, `--max-group-size`, `--target-parts`) are untuned on real scans.

### 4. Click the spots and parts on the click page (`.venv`, then a browser)

```bash
$PY scripts/real/click_page.py data/real/espresso/hamilton-beach --task scripts/real/task_espresso.json \
    --out data/real/click_pages/hamilton-beach.html --clicks scripts/real/clicks_hamilton.json
```

This writes one self-contained HTML file. It works offline from `file://` and needs no server.

| Option | Default | Meaning |
|---|---|---|
| `instance` | | the instance folder (`train/`, `heldout/`) |
| `--task` | required | the task file (`task_espresso.json`) |
| `--out` | required | the HTML file to write |
| `--frames a,b` | none | frames to add; `split/name` picks a split |
| `--splits` | `train,heldout` | splits to take frames from |
| `--train-frames` | 12 | training frames, spread evenly over the capture |
| `--max-frames` | 40 | cap on the number of frames; held-out frames are thinned first |
| `--clicks FILE` | none | a clicks file to start from; its frames are added |
| `--model`, `--instance` | | product model and instance name written into the clicks file |
| `--jpeg-quality` | 85 | 1 to 95; 0 embeds lossless PNG |

The page has three modes:

| Mode (key) | What a click does |
|---|---|
| Spots (S) | marks where a hand would touch first for the selected step. A click on the same point in another photo is its second angle |
| Parts (P) | marks the selected part. Shift+click or right-click marks a point that is not the part |
| Hidden (H) | on a test photo, ticks the parts that are taken out or covered there |

Other keys: arrow keys previous or next photo; 1 to 9 pick a step (in Parts mode a part); Z or Delete undo; Esc cancel or unselect; mouse wheel or + and - zoom; F fit the photo; drag to move it.

What to click:
- One spot per step, where a hand would touch first, following the rule in the task file ("Where to click" on the page).
- Its second angle: the same point in a photo from another side. The page draws a dashed line along which the point must appear, and says how far round the photo is. It shows the angle as green from about 20 to 45 degrees, amber "wide" from 45 to 75, and "far" beyond. For a round part (a handle, a knob) take a photo 20 to 35 degrees round.
- Part clicks for the step parts and for the parts they can be confused with (all buttons and knobs), in at least 3 photos each. Give every part "not the part" clicks on what surrounds it, and on the neighbouring part in every photo where both appear (tray and grate, button and panel).
- On the test photos, mark in Hidden mode the parts that are taken out or covered.

Press "Download my clicks" when you finish or take a break. It saves `clicks_<instance>.json`. The copy the browser keeps is only a backup.

The page checks only the dashed line and the angle. The annotation (step 5) also checks the depth, which the page cannot see. Run the annotation on a copy of the instance before calling a spot done. The page says so as well: in its status bar after a second-angle click (unless it predicts that the click fails, which it says instead), and on every photo of a step that has both clicks.

### 4a. Or let an AI model propose the spots first (`.venv`)

Step 4 has a person click every spot twice. `propose_spots.py` is a first pass that leaves the person to confirm: it prepares a folder of photos that an AI model works through, and turns the model's answers into a clicks file. The tool has no AI in it and calls no outside service; the model is run by whoever runs the tool (for example an agent that is told to follow the folder's `instructions.md` and to open nothing else). It proposes spots only. Part clicks and hidden marks still come from a person, on the click page.

```bash
# 1. the folder: 12 training photos spread round the machine, cut to it, surroundings greyed, each with a pixel ruler
$PY scripts/real/propose_spots.py prepare --instance data/real/espresso/hamilton-beach \
    --task scripts/real/task_espresso.json --out out/proposals/hamilton-beach \
    --frames-4k captures/IMG_0030/work/frames --display <folder of blurred copies of frames>
# 2. keep the key outside the folder the model works in
mv out/proposals/hamilton-beach/key.json out/proposals/hamilton-beach.key.json
# 3. look at every out/proposals/hamilton-beach/pNN/photo.png (below); then a model follows
#    out/proposals/hamilton-beach/instructions.md and writes out/proposals/hamilton-beach/answers.json
# 4. the clicks file: the model's spots, with the parts and hidden marks of an existing clicks file
$PY scripts/real/propose_spots.py import --answers out/proposals/hamilton-beach/answers.json \
    --key out/proposals/hamilton-beach.key.json --out out/proposed_hamilton-beach.json \
    --clicks-in clicks_hamilton-beach.json
# 5. the check, on a COPY of the instance: splat.ply, prep.json, train/ and heldout/ are enough, in a folder that
#    has the instance's name; about 35 s on the CPU
$PY scripts/real/annotate_instance.py copy/espresso/hamilton-beach --clicks out/proposed_hamilton-beach.json \
    --task scripts/real/task_espresso.json --stages spots --device cpu
# 6. the model's spots against a person's
$PY scripts/real/propose_spots.py compare --a data/real/espresso/hamilton-beach --b copy/espresso/hamilton-beach
```

Prepare one folder per machine.

| Option of `prepare` | Default | Meaning |
|---|---|---|
| `--instance`, `--task`, `--out` | required | the instance folder, the task file, the folder to write (new or empty: a prepared folder is never written over) |
| `--frames-4k DIR` | none | full-resolution frames named `<stem>.jpg`; without it the photos are cut from the stored 540 x 960 photos |
| `--display DIR` | none | a folder whose frames are preferred to `--frames-4k`, for example copies with faces blurred |
| `--views N` | 12 | how many training photos |
| `--skip a,b,...` | none | training frames to leave out |
| `--include a,b,...` | none | training frames that must be among the photos |
| `--no-mask` | off | do not grey out what is outside the machine's outline |

What `prepare` writes into the folder: `pNN/photo.png` (the photo with its ruler) and `pNN/clean.png` (without), `zoom.py` (a copy of `propose_spots_zoom.py`, the zoom tool: a rectangle of a photo enlarged, with a ruler in the same coordinates, and a cross at a point when asked with `--mark`), `instructions.md` (the task's steps and rule, taken from the task file; how to read the ruler and to zoom; the answer format; that every spot is needed in two photos from clearly different angles), and `key.json` (which photo is which frame, where its cut sits, its camera).

**Keep the key outside the folder.** `key.json` names the paths of the frames before they were greyed and of the instance, and the model does not need it. `prepare` has no option for another place: move the file out before the folder goes to a model (command 2), and give `import` its path with `--key`. The folder's `instructions.md` still lists it among the folder's files.

How the photos are chosen: for each side of the machine in turn (front, back, left, right, top), photos that show it are added until two of them are at least 20 degrees apart; the rest of `--views` goes to the photo farthest in angle from those chosen so far. Only training views are used. `prepare` prints each chosen frame, where it was taken from, and for each side whether it is seen from two clearly different angles; when it is not, it says whether a larger `--views` would help or the capture has no such photos.

A side counts as seen when a photo looks at it from up to 65 degrees off its normal. A spot in a recess shows only from nearly straight on, so a side can be "seen from two clearly different angles" while a spot on it is in one photo only. This happened on the De'Longhi: with 8 photos the spot a person gave its water tank (a grip in a recess at the back) was in one photo, and no second photo could confirm it; with 12 it is in three. This is why 12 is the default. When a step stays unchecked or fails for this reason, prepare again with a larger `--views`, or name a second photo of that side with `--include`.

The instructions list which pairs of photos may be used together: every pair that is at least 15 degrees apart everywhere on the machine, which is what the check needs at the spot. With the 12 photos of each real machine that is every pair.

**For the operator, before the folder goes to a model.** Training photos can show a person or a room.
- By default everything outside the machine's outline is grey. The outline is drawn from the splat: its opaque Gaussians (opacity above 0.3) are projected into the photo, widened by 10 px, gaps closed with 41 px, holes filled (the sizes are for 540 x 960 photos and scale with the photo). The machine's own pixels are unchanged. Patches of the table top round the machine stay visible, because the splat holds Gaussians of the table.
- An instance without `splat.ply` is only cut by the machine's 3D bounds, and `--no-mask` does the same on purpose. In both cases the photos still show what stands round the machine, and `prepare` prints "NOT GREYED".
- `prepare` prints the frames it chose. Look at `pNN/photo.png` of each, at full size, before you pass the folder on. Leave a frame out with `--skip NAME` (into a new folder), and pass blurred copies with `--display`.
- The instructions tell the model to open only that folder and not to describe a person.
- `instructions.md` names the folder's absolute path and the Python that runs the zoom tool: a folder that was moved needs a new `prepare`.

The model writes `answers.json` into the folder, following `instructions.md`: per step the spot as a photo id and ruler coordinates, the same point in a second photo, a confidence, what it relied on, and a note.

What `import` does:
- It writes a `cw-clicks` version 1 file. Each spot has the frame and the pixel of the stored photo, and its check with frame and pixel, as the click page writes them. Steps are counted from 0 in the file, from 1 in the folder, the answers and the printout.
- `--clicks-in FILE`: the parts, the hidden marks and the model name are copied from that file. Its spots are not: a step the model left out has no spot. The file's notes say that the spots are a model's and that no person has confirmed them.
- Without `--clicks-in` the file has spots only. Since 2026-12-24 `annotate_instance.py --stages spots`, run alone, takes such a file, so proposals can be checked on a machine nobody has clicked. Every other stage still refuses it ("part ... has a spot but no clicks under "parts"", once per part): seed the click page with it (`click_page.py --clicks FILE`) and add the part clicks there, or import again with `--clicks-in`. The printout of `import` still says that `annotate_instance.py` refuses the file as it is; that is true for every stage but `spots` alone.
- It never overwrites a file, never changes `--clicks-in`, and never touches the browser's storage.
- An answers file that starts with a byte-order mark (Windows PowerShell writes one) is read like any other.
- It puts the result through the annotation's own validation, and prints per step, from the cameras alone, how many degrees apart the two photos are and how far the second point is from the first point's line of sight. It marks a pair that cannot pass the check (more than 12 px on 540 x 960 photos) or that will stay unchecked (less than 15 degrees). The check itself needs the splat's depth and runs in command 5 of the block above (`annotate_instance.py --stages spots`).

What `compare` prints: per step the part, how the spot of each annotation did in its second-photo check (passed, failed, unchecked, off its part, no spot), and the distance in centimetres between the two spots; then how many steps are within 3 cm, the median and the largest distance. It reads `object.json` (`anchors_gt`). A folder on which only `--stages spots` ran is read from `annotation/report.json`, and the table says so: those spots are checked in their second photo but not yet tested against their part. A copy that also holds the `object.json` of the instance it was copied from is still read from the spots stage: `compare` takes `object.json` only when stage object wrote it in that folder, or when it is of the same clicks as the spots. It warns when the two annotations are on different splats or have different instance names; distances mean something only when both are in the same frame.

Exit codes of all three commands: 2 and one line per problem when something cannot be used; otherwise 0.

State (2026-12-24): built; tested on procedural data (`python/tests/test_propose_spots.py`, 39 tests, on a synthetic machine; no model runs in the tests); run on the real machines, first without a model and then with one.

Without a model: `prepare` ran on both (12 photos each; every side seen from two angles at least 20 degrees apart). The person's own clicks, written as answers through the key and imported again, gave the same 7 spots on each machine. The person's 3D spots, projected into the 12 photos and given back as answers in other photos than the person used, were checked 7 of 7 on each machine by `annotate_instance.py --stages spots` on scratch copies, 0.0 to 0.2 cm from the person's spots.

With a model (the lead, 2026-12-24). Folders of the default 12 training photos per machine (4K frames, blurred display copies preferred, surroundings greyed), the key kept outside the folder. Two independent proposers per machine, each an agent running Claude Fable 5.2 (model id `claude-fable-5-2`) at effort "high" and following the folder's `instructions.md`. The four used 41 to 47 zooms each, 755 thousand tokens and 7 minutes together. By their own logs they stayed inside their folder: 220 file reads, all inside it, 4 listings of it, nothing else. The answers were imported with `--clicks-in data/real/clicks/redo5/<machine>.json` (the person's parts and hidden marks) and checked with `annotate_instance.py --stages spots --device cpu` on scratch copies of the instances.

| | Hamilton Beach (two runs) | De'Longhi (two runs) |
|---|---|---|
| spots that pass the second-photo check | 7 of 7 and 7 of 7 | 6 of 7 and 6 of 7 |
| within 3 cm of the person's spot (`compare`) | 6 of 7 and 6 of 7 | 7 of 7 and 7 of 7 |
| distance to the person's spot | 0.1 to 2.3 cm on six steps, the water tank 20.6 and 20.2 cm; median 0.5 and 0.7 cm | 0.2 to 2.7 cm (median about 1 cm; the drip tray 2.7 and 2.6 cm) |
| the two runs against each other | median 0.1 cm, largest 1.2 cm (the water tank) | median 0.0 cm, largest 0.5 cm |

- The De'Longhi spot that fails is the water tank, narrowly, in both runs: it falls 13.2 and 13.8 px from the second point where 12 are allowed, although it lies 0.8 and 0.9 cm from the person's spot. It is among the 7 of 7 within 3 cm.
- On the Hamilton Beach water tank the model took the tank's side wall under the lid, the person another grip. Both spots pass their check; they are about 20 cm apart.
- So in each of the two runs 13 of the 14 proposals of the two machines pass on the first try (26 of 28 together). Labelling by hand took five rounds of checking per machine ("What only a person can do").

What this run does not show, and what stays open:
- A person must confirm the proposals. Nobody has yet: the study owner's confirmation of the proposed spots is open, and the proposals were not used to build an instance (stages `parts` and `object` did not run on them).
- Both machines had been labelled by a person, whose spots are the yardstick here and whose part clicks went in with `--clicks-in`. Nothing was tried on a machine nobody has labelled (the third machine, IMG_1843, has no scale).
- Two machines of one kind of object, one model, two runs per machine. The model may know such products from its training.
- A moved folder needs a new `prepare`; patches of the table top stay visible in the photos; 12 photos and the 15-degree pair list fit these two machines, and a spot in a deeper recess on another machine can still be in one photo only.
- The answers, keys, instructions and imported clicks files of the four runs are in `data/real/pointing/labeller/` on the lead's machine (git-ignored, like all of `data/`). The prepared photo folders and the scratch copies were in a scratch folder that is not durable.

### 5. Annotate the instance (`.venv`)

```bash
$PY scripts/real/annotate_instance.py data/real/espresso/hamilton-beach --clicks clicks_hamilton-beach.json \
    --task scripts/real/task_espresso.json --masks sam --device cuda
```

This turns the clicks into the truth the evaluation and the server score against. On the lead's machine one run of all stages takes about 60 s on the GPU.

| Stage | What it does |
|---|---|
| `spots` | the 3D point of every spot, and its check in the second angle |
| `parts` | a mask per part and photo, voted onto the Gaussians: `gt_part.npy` |
| `object` | `object.json`: the parts table, the task, `anchors_gt` (the spots) |
| `live` | `live/` from `heldout/`: the test photos with part labels and depth (needs held-out views) |
| `names` | the lifted parts named after the physical parts |
| `guidance` | the guidance package `guidance.json` (the steps authored on the lifted parts) |

| Option | Meaning |
|---|---|
| `--stages a,b` | run only these, always in the order above. Each stage reads what the earlier ones wrote. Later outputs are then out of date (the summary says OUT OF DATE, the exit code stays 0): run the remaining stages before evaluating |
| `--masks sam` or `lifted` | SAM prompted by the clicks (default), or the lifted parts under the clicks |
| `--lifted` | the part-map folder to name and author on (default `lifted`; `lifted_raw` after an in-place merge) |
| `--rest` | the part that takes every Gaussian no clicked part claims (default `body`; `none`) |
| `--model`, `--category` | when the clicks file does not give them |
| `--device` | `cuda` or `cpu` |
| `--force` | run on earlier outputs that are out of date (warn only) |
| `--keep-bad-spots` | keep spots that failed their check or lie off their part, and score against them |
| `--name-min-share` | stage names: the share of a lifted piece its part must hold to name it (default 0.6). A lower share helps only when the part is the largest share of its piece; the warning says when no share can |

Exit codes: 2 and a list of problems when the clicks, the task or the instance cannot be used (another machine's clicks, a task that does not match, no `heldout/` for the live stage or for clicks on test photos). On an instance without `heldout/`, a photo name found nowhere is reported as a missing test photo, with the closest training photo names in case it is a typo. Otherwise 0, also when a spot is not used. A clicks file that has spots and no part clicks (step 4a) is taken by `--stages spots` alone, since 2026-12-24; every other stage refuses it.

It writes `annotation/` into the instance: `report.json` (everything that was decided), `clicks.json` and `task.json` (what was used), `masks/`, and the check pictures `check/<split>-<frame>.jpg`. The printed summary numbers steps from 1, as on the page; `report.json`, `object.json` (`anchors_gt`) and the export's `spots` count them from 0, and `guidance.json` (`content.step`) from 1.

Each spot gets one status:

| Status | Meaning | Scored against? |
|---|---|---|
| `checked_ok` | the second angle confirms it (within 12 px, the two clicks within 1.5 cm in 3D, the photos at least 15 degrees apart) | yes |
| `unchecked` | no second angle, the two photos too close, or the depth of one click disagrees and nothing says which | yes, exactly like a checked spot |
| `checked_bad` | the second angle contradicts it | no (yes with `--keep-bad-spots`) |
| `off_part` | it does not lie on its part (a spot within 1 cm of its part is moved onto it instead, "snapped") | no (yes with `--keep-bad-spots`) |
| `no_spot` | the click has no surface under it | no |

A step without a usable spot is not scored on that machine. The summary lists such steps under SPOT NOT USED.

How to read the check pictures: on the left, the masks and the clicks; on the right, the labels of the Gaussians as the splat renders them, with the spots. Once the object stage has run, the rings on the right come from `object.json`. Green is checked and amber unchecked; both are used. A red ring marked "not used" is a dropped spot, drawn where it was clicked. A grey dashed ring marked "(hidden)" is a spot hidden from that view by the evaluation's visibility rule (3 cm + 2% of the depth): on the real Hamilton Beach that is 27 of 84 rings. Steps that share a spot (the ten-step task below) are numbered together, "2, 10", since 2026-12-24; before, one number was drawn over the other. Read the summary's SPOT NOT USED lines rather than the colours.

When a part's mask is poor:
- "MASK SPILLED" or a spill warning: SAM took more than the part in that photo. Add "not the part" clicks around it there, or remove its clicks there. A mask counts as spilled when it is more than 4 times the median of the part's other masks and covers at least half of another clicked part's mask, and some other photo of the part shows that clicked part with its own mask outside the part's mask; or when it is more than 12 times that median, whatever it covers. The median is taken over the other masks that cover no other clicked part (over all of them when none is clean), so a spill repeated in half of the photos or more, the one that wins the vote and reaches the labels, is named too, as long as the parts it covers are clicked in some photo outside it. On the Hamilton Beach with an earlier set of clicks (redo3), the portafilter spilled in three photos, at 17, 20 and 28 times its size; with the final clicks (redo5) no spill warning fires on either machine (the labelling fixer, SAM on the GPU, on copies, 2026-12-22). The summary also lists the parts without "not the part" clicks, because nothing stops their masks from spilling. Watch each mask's pixel count in `report.json` (`stages.parts.parts.<name>.masks[].pixels`).
- A warning that ends "unless the <part> holds <other> on the machine, SAM took more than the part there": in the photos it names, the part's mask covers most of another clicked part's mask and is 4 to 12 times its size in the photos where it covers no other part, but no other photo with the part clicked shows the other part clicked mostly outside the part's mask. The tool cannot tell a spill from a part that holds the other (a panel round its button), so this is not a "MASK SPILLED". Look at the check pictures of those photos; if SAM took more than the part, add "not the part" clicks there. A real spill of that size gets only this warning too, in one photo or in several (in every photo, it gets the next warning instead), until a photo shows the covered part apart: in a photo where the part is already clicked and its mask covers no other part, click the covered part, so that its mask lies mostly outside the part's, and the spill becomes a named one. A new photo of the part adds its mask to the sizes the spill is compared with, and a large one can bring the spill to 4 times or less, which no warning reports.
- A warning that each mask of a part covers most of another clicked part's mask: no photo shows the part's own size. That is a spill in every photo, unless the part really holds those parts (a panel round its button). Add "not the part" clicks on what surrounds it.
- "SAME MASK": SAM gave two parts the same mask in one photo, and neither counts there. Click "not the part" on each one when marking the other.
- A names warning that a part has no lifted piece of its own: clicks cannot change that. A finer lifting can, or, when the part is the largest share of the piece, a lower `--name-min-share` (then run `--stages names,guidance`). The warning says when no share can: on the Hamilton Beach `power_button` is 47% of its piece and `body` 53%, so no share names it. There the power, brew and steam buttons have no piece of their own, so only the dense matcher can find them.
- The share of a part's Gaussians that are labelled understates how good its labels are: Gaussians that no photo sees (under a grate) stay unlabelled. Judge a part by the check pictures.

#### A task with more steps on the same parts (no new clicks)

```bash
$PY scripts/real/extend_task.py data/real/clicks/redo5/hamilton-beach.json \
    --task scripts/real/task_espresso_script.json --out data/real/clicks/script10/hamilton-beach.json
cp -r data/real/espresso/hamilton-beach data/real/espresso-script/hamilton-beach
$PY scripts/real/annotate_instance.py data/real/espresso-script/hamilton-beach \
    --clicks data/real/clicks/script10/hamilton-beach.json --task scripts/real/task_espresso_script.json \
    --stages spots,object,guidance --device cpu
```

`task_espresso_script.json` (task `espresso-script`) has ten steps on the seven parts of `task_espresso.json`: its seven steps with their wording, and three new ones, Remove the portafilter (step 3), Close the steam knob (step 9) and Turn off the power (step 10). The seven-step task, its clicks and its instances stay as they are, and every number of the evaluation is on the seven-step task. The ten-step task is for study blocks, which need 8 to 12 steps (`docs/studies.md`). The ten steps are the lead's default, not the study owner's choice: the study owner asked for nine or ten steps and did not name them.

By the labelling rule the right spot of a step is a point of its part, so a new step takes the spot of the step that is already on its part. `extend_task.py` writes the clicks file of the new task that way: every step gets the photo, the pixel, the second photo and the note of the old step on the same part; the part clicks, the hidden marks and the notes are carried over, and one line added to the notes says which old step each new step came from. It only reads the old clicks file and writes only `--out`.

It stops with one line and exit code 2 when a step of the new task is on a part without a spot in the old file (click that spot first), when two old steps on one part that the new task uses have different spots (it names them), when `--out` is the clicks file or the task file, when `--out` exists and `--overwrite` is not given, when `--out` cannot be written, and when the new task has the id of the old one. `--overwrite` replaces only a clicks file of the new task for the same machine, which is what an earlier run of the script wrote. Any other file that is there (the clicks of another machine or of the old task, a task file) is refused: clicks are hand work that git does not keep, and a mistyped `--out` must not cost them. The new task needs its own id: the click page keeps its autosaved clicks under `cw-clicks:<instance>:<task id>`, and the old task, its clicks and its instance stay as they are.

The part clicks do not change, so only the stages `spots`, `object` and `guidance` have to run again, on a copy of the instance: `gt_part.npy`, `live/` and the names of the lifted parts stay, SAM is not loaded, and nothing is left OUT OF DATE. On the CPU that takes 70 to 90 s per machine, most of it for the check pictures. The guidance package of the copy is named `espresso-script-<instance>`. Keep the copies outside the folder the pair evaluation scans (`data/real/espresso`).

Built; tested on procedural data (`python/tests/test_extend_task.py`, 11 tests); run on the real machines (on the CPU, 2026-12-24, and a second time on fresh copies with the same files as the result). It produced `data/real/clicks/script10/hamilton-beach.json` and `delonghi.json` (10 spots each from the 7 of `redo5`) and the ten-step copies `data/real/espresso-script/hamilton-beach` and `delonghi`. Both copies get 10 of 10 spots `checked_ok`; the seven shared steps lie within 0.0002 mm of the seven-step `object.json` (probably the seven-step run's GPU render against this CPU render; the device of that run is not recorded); `gt_part.npy` is the same file; each `guidance.json` has ten anchors on the lifted pieces of the seven-step package. On the Hamilton Beach the power and brew buttons still have no piece of their own, so its steps 2, 5 and 10 sit on unnamed pieces, as steps 2 and 4 of the seven-step task do. The check pictures of the two copies were drawn before the numbers of steps on one spot were written together, so they show the later number only (10 over 2, 9 over 8, 4 over 3). On the ten-step copies the code of `check_instance.py` was run with the device set to `cpu`, when the script still asked for the GPU by name: both renders match their photos (the copies' `splat.ply` and `train/` are the files of the seven-step instances).

To change the steps, edit `"steps"` in the task file and run both commands again (`--overwrite` for the clicks file), and change the list `TEN_STEPS` at the top of `python/tests/test_extend_task.py`, which holds the ten steps as they are now. The ten-step instances are not exported and not evaluated yet (step 6, and "What only a person can do").

### 6. Export the runtime assets (`.venv`)

```bash
$PY -m cwar export data/real/espresso/hamilton-beach --out data/instances/espresso/hamilton-beach           # as a reference
$PY -m cwar export data/real/espresso/delonghi --out data/instances/espresso-t/delonghi --gt              # as a target
mkdir -p data/guidance && cp data/real/espresso/hamilton-beach/guidance.json data/guidance/espresso-basics-hamilton-beach.json
```

A reference is exported without `--gt`: the transfer matches against its lifted parts. A target is exported with `--gt`: its export carries the annotated parts and the spots, so the server scores placements against them. One machine can be exported both ways under two names, as the lead's end-to-end run did (`espresso/m1` and `espresso-t/m1`). The guidance package names its reference as `<category>/<instance>` (`espresso/hamilton-beach`).

The server scores against the target capture's own labels (all its labelled Gaussians), found through the export's `source` folder. The response says `truth_points: "capture"`. When that folder or its labels are missing, the export is not a `--gt` export, or the capture was annotated again with other part names after the export, it says `"export sample"` and the export's points stand in. Only the last case also writes "Export the target again (cwar export)" to the server log; `truth_points` is the signal in every case. After annotating a capture again, export the target again. A machine against itself counts as one capture only when both exports name the same capture folder and agree in frame and bounds; export both again after rebuilding or re-preparing a capture.

The export's surface samples (`partmap.json`, `points`) are one opaque Gaussian per occupied 4 mm voxel of each part, since 2026-12-22 (the export records `points_voxel_m`); a part with fewer than 400 occupied voxels keeps one per voxel, topped up with others to 400 (`docs/pipeline.md`). Exported as targets with the new code (the lift fixer, on copies, 2026-12-22), the De'Longhi and the Hamilton Beach get 17,099 and 19,428 samples, 9,681 and 11,411 of them on `body`, and `partmap.json` grows from 215 and 195 kB to 1.1 and 1.3 MB. Exports without `points_voxel_m` hold at most 400 random samples per part, 5.0 and 6.3 mm apart on the two machines' bodies. They still load, but export them again: the runtime's pixel lift (`docs/runtime.md`) and the server's `export sample` scoring both read these samples.

The ten-step copies (`data/real/espresso-script/<machine>`, step 5) keep the category and the instance name of the machine they were copied from (`espresso/hamilton-beach`), and their splat and lifted parts are the same files, so a reference export of a ten-step copy should hold the same parts as one of the seven-step instance (no reference export of a copy has been made). A target export differs: it carries the task's id and its spots (seven or ten), so export a ten-step target under its own name, for example `--out data/instances/espresso-script-t/delonghi --gt`, where it cannot replace a seven-step export. Not done yet: no ten-step export is in `data/instances` and no ten-step package is in `data/guidance`. Both copies were exported as targets into a scratch folder only (10 spots each, task `espresso-script`), and the study planner read ten steps from them in both directions. The server has not served or placed a ten-step package.

### 7. Evaluate every ordered pair of machines (`.venv`)

```bash
$PY -m cwar --device cuda eval-pairs --root data/real/espresso --out data/real/eval/pairs-yaw --masks sam \
    --spot-cache data/real/eval/spot_cache
```

Every instance under `--root` with a lifted part map, a guidance package and training views is a reference. Every one with annotated parts, spots and `live/` is a target. Every ordered pair with the same task is evaluated, a machine against its own test photos included.

| Option | Default | Meaning |
|---|---|---|
| `--root` | required | the folder whose subfolders are the instances |
| `--instances a,b` | all | folder names inside `--root` |
| `--out` | `data/results/pairs` | the output folder; an existing file of that name is refused |
| `--methods` | all 11 | comma-separated; `none` scores the `--placements` files only: no feature extractor, no masks, no GPU |
| `--placements FILE` | none | a file of pin positions made outside the pipeline (by a person, by an AI model that was shown the photo), scored beside the methods under the method name the file gives. May be given several times (below) |
| `--masks` | `sam` | `sam`, `gt` or `gt-noisy` |
| `--features` | dinov2 when the weights are there | must be the features the references were lifted with, otherwise the run stops with one line naming the machine and both sizes |
| `--frames N` | all | only the first N frames of every target |
| `--split` | `live` | the evaluation split of the targets |
| `--lifted` | `lifted` | the references' part-map folder |
| `--calibration` | `leave-machine-out` | where a pair's confidences are fitted: on the pairs without its target machine, on every second frame of the pair itself (`within-target`, optimistic), or `none` |
| `--min-n` | 100 | labelled placements a fitted value needs; fewer is listed as insufficient |
| `--target-precision` | 0.5 | the precision the show threshold has to reach |
| `--show-method` | hybrid when it runs, else full | the method whose records give the show threshold |
| `--min-shown` | 10 | a show threshold must show at least this many placements |
| `--canonical` | `auto` | `auto`: per pair, on when both frames are normalised or the machine is the same; `on` or `off` for every pair |
| `--boot` | 2000 | bootstrap resamples for the intervals |
| `--no-depth` | | evaluate without depth |
| `--spot-cache` | inside each reference | folder for the pooled spot descriptors of the dense methods |

Wrong uses stop with one line before anything runs: an `--out` that is a file, unknown methods, features that do not match, a placements file that is missing, breaks its format or does not fit the run, `--methods none` without a placements file, and a target whose `hidden.json` is broken or names a part or photo the target lacks. A machine without marked spots is not used as a target, and a pair whose two machines have different tasks is skipped; `summary.md` lists both with the reason. When no pair is left, the run stops with one line, "there is no pair to evaluate", which gives every machine's reasons and the skipped pairs. It writes five files and one folder:

| File | Content |
|---|---|
| `records.jsonl` | one record per placement: pair, method, step, test photo, error class, distance, confidence, fold |
| `records_show.jsonl` | the in-sample records the show threshold is chosen on (fold `all-pairs`, the show method only) |
| `summary.json` | every number of the summary, with the intervals and the per-pair calibration |
| `summary.md` | the tables for a person |
| `calibration.json` | the values fitted on all pairs: the calibration file for the server |
| `profiles/<kind of pair>/<method>.json` | since 2026-12-24: one error profile per method and kind of pair, in the format `cwar plan --profile` reads. The folder is not emptied first: use a new `--out` for a run with other methods. What such a profile of the two real machines can be used for is in `docs/studies.md` |

How to read `summary.md`:
- "By kind of pair" is the headline: per kind of pair (same_machine, same_model, different_model, all pairs) and method, the shares of visible spots that are correct, on the right part, and within 2, 3 and 5 cm, with 95% intervals from a bootstrap over test photos. The intervals resample photos, not machines.
- "Pins for spots that are not visible" says how often a method pins a spot that the photo does not show.
- "Oracle-alignment residual" is how far apart the two machines' spots stay after the best alignment fitted on the spots themselves: how different the layouts are.
- "Calibration": a value marked * rests on fewer than `--min-n` labelled placements. The show threshold is chosen in sample. The "held out" precision beside it holds the confidences out, not the choice of threshold. A kind whose threshold is not reached reads "none reaches it (best precision p over n placements)", or "none reaches it (no threshold shows <min-shown> of its n placements)" when the kind has fewer placements than `--min-shown`.
- "Leave-machine-out folds" says what each pair was calibrated on. With two machines, every pair is calibrated on the other machine against itself, so the different-model pairs run with same-machine values. The "Warnings" at the end say so.
- Step numbers count from 1. The lead's `pairs-redo5` was made before 2026-12-22's fixes: it has no `records_show.jsonl`, its `summary.json` labels the oracle residual's spots by step from 0, and its skipped steps would count from 0 (it has none). The lead ran it again on the final code into `data/real/eval/pairs-final`, in five files: the same records up to float rounding, and the same shares and calibration file.
- `data/real/eval/pairs-yaw` (2026-12-23) is the run on the instances as they are now, after the De'Longhi frame was turned by 18.5 degrees and one test photo of each machine was blurred. It took 34 min 32 s, because the SAM masks of the De'Longhi's 18 test photos and of the blurred Hamilton Beach photo, and the De'Longhi's spot descriptors, were computed again (17 of the 18 De'Longhi masks came out bit-identical). `--root` takes every instance folder under it: keep a backup of an instance outside it (`data/real/backup/`).
- The turn moved full and hybrid by 3 points on the De'Longhi against itself, where the photos, the lifted parts and the calibration values were the same: the part matcher places an anchor through axis-aligned part boxes, so its placements depend on the frame's orientation. `dense` and `canonical` did not move there. See the main `README.md` for the numbers.
- "Placements from files" lists every `--placements` file with the photos it covers and its own n, and "Error profiles" has a table per kind of pair (class mix, the two offset levels, the mean confidence per class, each with the number of placements it rests on).
- `data/real/eval/pairs-ai` (2026-12-24) is the run with all 11 methods and the two files of the AI pointing test (below). Its 5,390 records of the 11 methods equal those of `pairs-yaw` in every scoring field (largest differences: confidence 1.0e-06, distance 5.6e-09 m). It holds a `profiles` folder; `pairs-yaw` and the runs before it were made before the command wrote one.
- `data/real/eval/x-nodepth` (2026-12-24, on the GPU, about 4 minutes with `x-nodepth-scored`) is the run with `--no-depth`: the pins as the server places them for a frame without depth (the headset). With `--no-depth` the evaluation judges in the image, by another rule than "on the part and within 3 cm", so its summary is not comparable with the runs above. Its pins were therefore written out as placements files, one per method, and judged by the usual rule with `--methods none --placements` into `data/real/eval/x-nodepth-scored` (the scripts and the files are in `data/real/pointing/nodepth/`): the pixel is lifted with the depth rendered from the target's scan, which stands for the runtime's lift, so a perfect registration is assumed. Correct of the 162 visible anchors, without depth and (with depth): full 26 (141) on the same machine and 16 (18) on the other machine, hybrid 96 (126) and 43 (51), dense 105 (105) and 47 (47). The same two machines and 35 test photos; the confidences of these pins were not evaluated; nothing has run on a headset. See `docs/transfer.md`, *Kind of pair*.
- `data/real/eval/x-zoom-off`, `x-zoom-t4`, `x-zoom-f4`, `x-zoom-f2` and `x-zoom-f2-lean` (2026-12-24, on the GPU) are runs with tiled features: DINOv2 run on overlapping tiles of the 4K frame of every photo instead of on the 540 x 960 photo (`docs/transfer.md`, *Tiled features*). They hold `dense` and `single_frame` only. They were not made with the command, which has no option for the tiling, but with a scratch driver that hands `eval-pairs` its extractor; `zoom.json` in each folder has the settings, the seconds per photo and the peak GPU memory. `x-zoom-off` is the driver with the tiling off: its records equal those of `pairs-yaw`. `x-zoom-f2-lean` repeats `x-zoom-f2` after a change that saves memory, with the same records. A run took 4 to 16 minutes. Their spot descriptors are in `data/real/x-exp/zoom/spot_cache`, one file per tiling.
- `data/real/eval/x-zoom-t4-nodetail` (2026-12-24) is the control of those runs: the same tiles on the stored photo enlarged four times, without the 4K frame (dense 121 on the same machine and 62 on the other, against 121 and 69 with the 4K tiles).
- `data/real/eval/pairs-anywhere` (2026-12-24, on the GPU, about 8 minutes) is the run under the study owner's rule: `--anywhere-on water_tank,portafilter,drip_tray` added to the command of `pairs-ai`. On those three parts a pin anywhere on the part is correct; the other parts keep 3 cm. Its summary states the rule in its first lines (`docs/transfer.md`, *The study owner's rule*).

#### Pin positions made outside the pipeline (`--placements`)

`eval-pairs --placements FILE` scores pin positions that did not come from the pipeline: a person clicked them, or an AI model that was shown the photo named them. They go through the same code as the placements of the evaluation's own methods: the pixel is lifted with the frame's depth, the part it lands on is read from the labels, the distance to the right spot is measured and the taxonomy gives the class. The records have `source` `"external"`.

```json
{"format": "cw-placements", "version": 1, "method": "ai_text", "note": "free text",
 "placements": [{"target": "hamilton-beach", "frame": "03629", "step": 2, "uv": [612.4, 705.1],
                 "confidence": 0.9, "visible": true, "reference": "delonghi"}]}
```

| Key | Meaning |
|---|---|
| `method` | the name the records appear under: letters, digits, `_`, `-`, `.`. Not the name of a method of the evaluation, not `none` or `pooled`, and two files of one run may not share it; case is ignored in all three (the name is also the name of the profile file) |
| `target`, `frame`, `step` | the folder name of the target instance, a frame of the evaluated split (with or without its extension), the step number counted from 1 |
| `uv` | the pixel in the photo as the instance stores it, or `null` when nothing was placed. On the two real machines the stored photos are 540 x 960 and the 4K frames four times that: a 4K pixel divided by 4. A pixel outside the stored photo is refused |
| `confidence` | optional, in [0, 1]. Without it the confidence measures leave the record out |
| `visible` | optional. `false`: the method said the spot cannot be seen. The pin is scored all the same |
| `reference` | optional. Given: the placement belongs to the pair reference -> target only. Left out: it is used under every reference of that target, so the method's rows for two kinds of pair hold the same pins, not two results |

A method from a file is evaluated on a pair only in the frames for which its file holds at least one placement for that pair. In such a frame a step without a placement is a `missing` record; a frame the file does not cover gives no record. So compare a file with the other methods on the same photos only: `summary.md` shows the method's own n and the photos covered. Nothing is fitted for a file or from one: its confidences are the file's, and the show threshold cannot be chosen on it. The full format and what is refused are in `docs/pipeline.md`.

To score files alone, without the GPU (about 10 s on the two machines):

```bash
$PY -m cwar --device cpu eval-pairs --root data/real/espresso --out <a new folder> --methods none \
    --placements <file.json>
```

No model is loaded, `records_show.jsonl` is empty and `calibration.json` holds no fitted value: it is not a file to copy to a server (step 8).

Built; tested on procedural data (`python/tests/test_eval_external.py`, 63 tests; the profiles in `python/tests/test_pair_profiles.py`, 11 tests); run on the real machines with the worked example that follows.

**Worked example: the blind AI pointing test (2026-12-23 and 24).** An AI model was shown one test photo of a machine, the texts of the seven task steps and the labelling rule, and answered with a pixel for the right spot of each step. Nothing of the pipeline is used: no scan of a reference, no part map, no matching. It is an outside baseline and a measurement, not a method of the server: nothing in the repository calls an AI model or an outside service.

- Photos: all 35 test photos of the two real machines (hamilton-beach 17, delonghi 18; 25 viewpoints, the six tripod photos of a machine being one viewpoint). Each photo was cut to the machine out of the 4K video frame by the machine's projected 3D bounds, with a pixel ruler along its top and left edges. The model had a zoom tool that enlarges a rectangle with a finer ruler.
- Model: Claude Fable 5.2 (model id `claude-fable-5-2`), run as agents of Claude Code at effort "high", each agent with two or three photos of one machine.
- Two conditions. `ai_text`: steps and rule only. `ai_ref`: the same, plus two or three training photos of the other machine with the right spot of every step marked by a ring and the step's number.
- `ai_text` is the first test (2026-12-23, 4 agents, 12 front-facing photos, the surroundings not greyed) plus 10 agents on the other 23 photos (2026-12-24, everything outside the machine's outline greyed). `ai_ref`: 12 agents, all 35 photos, greyed (2026-12-24).
- Blind: the agents were told to open nothing but their photo folder. Checked afterwards from their own logs: in the full run 22 agents made 472 file reads, all inside their own folder, 137 zooms and 47 writes of their answers file, nothing else; in the first test 4 agents, every read inside the test folder, 86 zooms.
- One answer of each condition was outside the stored photo (delonghi 06809, step 1, a spot the evaluation calls not visible) and is written as "placed nothing".

```bash
$PY -m cwar --device cuda eval-pairs --root data/real/espresso --out data/real/eval/pairs-ai --masks sam \
    --spot-cache data/real/x-exp/spot_cache_448 \
    --placements data/real/pointing/ai_text.json --placements data/real/pointing/ai_ref.json
```

Visible anchors: 162 per kind of pair. Correct means on the step's part and within 3 cm of the marked spot. From `data/real/eval/pairs-ai/records.jsonl`:

| method | kind of pair | correct | on the right part | within 3 cm |
|---|---|---|---|---|
| ai_ref | different_model | 132 | 150 | 133 |
| ai_text | uses no reference: the same pins under both kinds | 129 | 146 | 132 |
| hybrid | different_model | 51 | 91 | 59 |
| dense | different_model | 47 | 77 | 68 |
| full | different_model | 18 | 64 | 19 |
| full | same_machine | 141 | 143 | 146 |
| hybrid | same_machine | 126 | 131 | 140 |
| dense | same_machine | 105 | 112 | 130 |
| manual | both kinds | 131 | 135 | 156 |

- `ai_text` against hybrid on the other machine: +48.1 points, 95% interval [+37.9, +55.3] (viewpoints resampled, the independent scorer).
- The reference photos add nothing that can be told from noise: `ai_ref` against `ai_text` +1.2 points [-2.4, +6.1] (9 anchors gained, 7 lost; the independent scorer counts 131 against 129, the evaluation 132 because it judges one pin on a pixel without depth in the image, as it does for every method).
- Buttons (power and brew, 52 visible cases): 47 in both conditions; hybrid from the other machine 7, full 3, dense 2; on the same machine full 40, hybrid 29, dense 22.
- Where it misses: the Hamilton Beach water tank, 1 of 14 in both conditions (12 of 14 on the tank, median 11 to 12 cm from the marked grip), and the De'Longhi drip tray, 4 of 14 (`ai_text`) and 7 of 14 (`ai_ref`). Without these two cells: 124 of 134 (`ai_text`), 123 of 134 (`ai_ref`, by the independent scorer; 124 in the evaluation's records, because of the pin on a pixel without depth).
- Harder views: `ai_text` is right on 64 of 73 anchors of the 12 photos of the first test and on 65 of 89 of the other 23; on the 25 photos that show the power button 116 of 139, on the other 10 photos 13 of 23.
- Its own confidence: AUROC 0.91 (`ai_text`) and 0.88 (`ai_ref`, by the independent scorer; 0.87 in the evaluation's `summary.md`). At 0.6 or more, 117 of 124 pins are right (`ai_text`) and 120 of 128 (`ai_ref`); at 0.9 or more, 35 of 36 and 31 of 32. In the first test alone all 56 pins at 0.6 or more were right; that did not hold on the full set.
- Visibility: of the 83 anchors the evaluation calls not visible the model said "not visible" for 52 (`ai_text`) and 62 (`ai_ref`); of the 162 visible ones it said "not visible" for 11 and 13.
- A ceiling of the yardstick: the hand-marked spots themselves, given as pixels, score 146 of 162 (buttons 47 of 52; Hamilton Beach water tank 6 of 14), because 16 "visible" spots lift onto another surface. So 146 is the most any method that answers with a pixel can reach on these photos. On those 146: `ai_text` 128, `ai_ref` 129 (130 in the evaluation's records), full on the same machine 127, hybrid from the other machine 50. Full on the same machine is right on 14 of the other 16, because it places a 3D position through the scan's frame.
- Cost: the full run took 22 agents, 2.45 million tokens and 14 minutes for 58 photo passes (about 42 thousand tokens a pass); the first test 0.4 million tokens for 12 photos, about 1.5 minutes a photo.

Limits of this result: two machines of one kind of object; the same 35 test photos, from 25 viewpoints, as every other number; the photos are frames of the scans' own videos, and the depth for the scoring is rendered from the target's scan; one model, one run per photo and condition, except that fresh agents answered the 12 photos of the first test a second time (61 of 73 correct against 64, the pins a median of 0.23 cm apart; `data/real/pointing/repeat/`, details in `docs/transfer.md`); the model may know such products from its training; a pixel answer is bound by the ceiling above; each agent saw two or three photos of the same machine.

Where the files are: `data/real/pointing/` holds `ai_text.json` and `ai_ref.json` (the placements files), `answers/` (the agents' own files), `key/` (photo id to machine, frame and cut box), `score_all.txt`, and `tools/`: how the photos were prepared, the prompts as the workflow scripts, the independent scorer `score_all.py` and the blindness check `check_blind.py`. `data/` is git-ignored, so this folder and `data/real/eval/pairs-ai` exist on the lead's machine only, and the scripts in `tools/` are not part of the repository.

### 8. Give the server the calibration file

```bash
mkdir -p data/calibration && cp data/real/eval/pairs-yaw/calibration.json data/calibration/transfer.json
```

The server reads `<data root>/calibration/transfer.json` again whenever it changes. A file it cannot read is not applied; the response's `calibration.error` says why. Per pair the server finds the pair kind (same_machine, same_model, different_model) and takes:

| Value | From the file |
|---|---|
| temperature, "not visible" score | the one value of the file |
| fallback hit rate (the confidence of a geometry fallback) | the pair's kind, else pooled, else the code default |
| dense ceiling (the highest confidence of a dense placement) | the table fitted for the method in use (hybrid or dense), by kind, else pooled, else the code default 0.32. Another method's ceiling is never used |
| show threshold | reported for the method it was measured for (`show_method`, hybrid by default; the evaluation's "full" is the server's "parts"); for any other method it is null with source "other method". It is reported, not applied: the app does not hide anything by it yet |

Values the file marks insufficient are applied all the same, and listed under `calibration.insufficient` in the response. The dense ceiling is the chance of being correct when the spot is visible: a spot that is not visible can be placed and shown at the ceiling.

### 9. Run a transfer, bake a plan, take screenshots

Start the server in another terminal:

```bash
$PY -m cwar serve --data data --port 8771 --host 127.0.0.1
```

When no method is asked for, the server chooses: the environment variable `CWAR_TRANSFER_METHOD` if it is set (`parts`, `hybrid` or `dense`), else by the kind of the pair: `hybrid` when the target is another model than the reference (the Hamilton Beach against the De'Longhi) and `parts` when it is the same machine or the same model. Before 2026-12-23 it was `parts` for every pair. On the runtime page, `?transfer=parts|hybrid|dense` overrides it for a live block. The response says which method ran and who chose it (`method`, `method_source`: `request`, `environment` or `pair_kind`). If hybrid is the server's own choice and the reference's spot descriptors cannot be built, `parts` runs and `method_fallback` says why; hybrid that was asked for is not replaced, and the request fails as before (`docs/runtime.md`, *Live condition*). The default by kind of pair is built and tested on procedural data; the server has not been run with it on the real machines. The server has no features option: it uses DINOv2 when `models/dinov2-small` is there, else handcrafted features. For methods parts and hybrid it answers 400 when the reference was lifted with other features; method dense still works.

One transfer, scored, without the app (the script does not create the output folder):

```bash
mkdir -p out
TGT_SPLIT=heldout METHOD=hybrid $PY scripts/real/transfer_demo.py data espresso/hamilton-beach \
    data/guidance/espresso-basics-hamilton-beach.json data/real/espresso/hamilton-beach 05520.png \
    data/real/espresso/delonghi 03597.png out/transfer_03597.json out/transfer_03597.jpg espresso-t/delonghi
```

Arguments: data root, reference key, guidance file, reference instance and one of its training frames (for the picture), target instance and frame, output JSON and JPEG, and the target key (which scores the placements). Depth is rendered from the target's splat, as a stand-in for phone depth; it needs the GPU.

| Variable | Values |
|---|---|
| `TGT_SPLIT` | `train` (default) or `heldout`: the target folder the frame and its camera come from. Use `heldout` for a view the splat never saw |
| `METHOD` | `parts`, `hybrid` or `dense` (default `CWAR_TRANSFER_METHOD`, else by the kind of the pair: `hybrid` on a different model and without a target key, `parts` on the same machine or model) |
| `CANONICAL` | `auto` (default), `on`, `off`: the canonical alignment. Auto is on when the target key is given and both exports have a canonical frame, or both are one capture ("same machine") |
| `MASK_BG` | `1` greys out everything the target's splat does not cover |

The server reviewer measured 15 to 25 s per transfer for parts and 60 to 100 s for the first hybrid transfer of a reference (spot descriptors pooled on first use), on the RTX 5060. The pooled descriptors are cached and stay valid when an instance is copied (`cp -r` or `cp -rp`); they are pooled again when the training views, their cameras or the contents of `splat.ply` change. The cache key changed on 2026-12-22, so each existing cache of a real machine is pooled again once. Since 2026-12-23 a transfer without a method on a different model is a hybrid transfer, so the first one of a reference takes that long. `transfer_demo.py` prints `method_source` and `method_fallback` beside `method`. The script was not run in the work that changed its default: it renders the depth on the GPU (the device is fixed in the script).

A one-block plan for the app, and a screenshot of every step:

```bash
$PY scripts/real/build_plan.py out/transfer_03597.json data/guidance/espresso-basics-hamilton-beach.json \
    espresso-t/delonghi espresso/hamilton-beach confirm out/plan_03597.json
node scripts/real/shot_real.js out/plan_03597.json out/shot_03597
```

`build_plan.py` takes the transfer JSON, the guidance, the target key, the reference key, the technique and the output plan. It reads `data/instances/<target>/partmap.json` relative to the working directory, so run it from the folder that holds the data root as `data` (the repository root for `data/`). It pins each step at the scored placement and asks for confirmation by the server's rule. A step the server could not score is written with `"scored": false` and kind `unscored`; `python/cwar/study/process.py` gives it the error class `unscored` and counts it neither as correct nor as an error. `shot_real.js` needs the server running on port 8771 (or a base URL as third argument) and Playwright from `web/node_modules`.

To view a machine in the app: `$PY -m cwar serve --data data` and open `/?mode=author&instance=espresso-t/delonghi`.

## What only a person can do

- **Clicking.** The plan estimated about an hour per machine. On the two real machines it took five rounds: four rounds of annotating each download and clicking again until every spot passed, then a review of every spot against the labelling rule. What made the rounds converge, and what the labelling showed:
  - The page's check passes spots the annotation fails. The cameras circle the machine at about one height, so the dashed line runs nearly level, and along a level part (a portafilter handle, a tank's tab) it cannot fix where the point is. Test a candidate click on a copy of the instance (about 60 s for all stages) before calling it done.
  - For a round part, choose a second photo 20 to 35 degrees round. Photos 60 degrees or more apart see sides of a handle about 2 cm apart, over the 1.5 cm limit.
  - A part with no "not the part" clicks can spill over most of the machine. The Hamilton Beach portafilter had 17,130 Gaussians before 10 negative clicks and 5,243 after.
  - A part that lifts out with another is clicked as that part (each tank's lid is part of its tank).
  - When the scan shows a part in another state than a test photo (both scans have the steam wand swung out), tick that part hidden in that photo.
  - The splat can be centimetres off on dark, featureless faces (about 5 cm on the back of the De'Longhi tank).
  - A first pass by an AI model can propose the spots (step 4a). On the two real machines 13 of 14 proposals passed the second-photo check on the first try, in each of two runs. It does not replace the person: the part clicks, the hidden marks, the check pictures and the decision that a spot is right stay with a person, and nobody has confirmed the proposed spots yet.
- **Checking the check pictures** and the summary after every annotation: spills, same masks, spots not used, parts without a piece of their own.
- **The two-state capture** (parts in place, then removed), for the translucent tank and the shiny drip grate, which do not lift.
- **Retraining the splats with held-out views** for any new capture, and choosing the held-out frames (outside the face spans).
- **Decisions still open** (the study owner's):
  - The labelling rule in `task_espresso.json` is a draft (its `"rule"` says so).
  - Decided 2026-12-24: tank, portafilter and drip tray are right anywhere on the part (`--anywhere-on`). Still open: whether the study plans and the server's scoring follow it, and whether `pairs-anywhere` becomes the reported run.
  - The power and brew buttons both have the kind (`concept`) "button" there, so swapping them counts as a repeated-part error.
  - Whether a fallback is shown at all on a different model. By default a different model now runs `hybrid`, which places no geometry fallback (fallback share 0.00 in the pair evaluation); the question stays for `parts` when it is asked for, and for a step on which `hybrid` could not run and `parts` ran instead.
  - The show threshold is measured and reported, but the app does not apply it yet.
  - The visibility tolerance of the evaluation (3 cm + 2% of the depth) counts some spots as visible through a few centimetres of the machine.
  - IMG_1843 has no scale.
  - The ten steps of `task_espresso_script.json` (step 5) are the lead's default, not the study owner's choice. Three of them reuse the spot of another step on the same part (Remove and Lock the portafilter, Open and Close the steam knob, Turn on and Turn off the power). Whether a hand touches the same point for both is the study owner's call; so is whether each machine is switched off with the button that switches it on.
  - In that task step 1 removes the water tank and no step puts it back; step 3 removes the portafilter, which the scans show locked in. The filmed script puts the tank and the tray back within their steps, and no take shows a power-off press for step 10.
  - With ten steps, three parts are scored twice: steps 3, 9 and 10 have the reference spot of steps 4, 8 and 2, so they are expected to get the same placements (not measured: the pair evaluation has not been run on the ten-step task). No study config names the task, and no ten-step export or package is in the server's data root (step 6).
  - The confirmation of the spots an AI model proposed for the two machines (step 4a).
  - Whether a frame without depth (the headset) should default to `hybrid` or `dense` on every kind of pair: without depth the part matcher, the server's default on the same machine and model, is the weakest of the three methods (step 7, `x-nodepth`). The default has not been changed.
  - Whether to build the command for the tiled features (plan item 6 of 2026-12-23): on these two machines dense with them is correct on 132 of 162 visible anchors on the same machine and 68 on the other, against 105 and 47; a 4K photo then takes 2.8 s instead of 0.05 s.

## Files in this folder

| File | What it is |
|---|---|
| `rebuild_work.py` | rebuild a capture's work folder from the video (above) |
| `train_splat.py`, `prep_instance.py`, `check_instance.py` | splat, instance, a check picture of the instance. Since 2026-12-24 `check_instance.py` no longer needs a GPU: its device is `CWAR_DEVICE`, else the GPU when there is one, else the CPU |
| `click_page.py`, `click_page_check.mjs` | the click page, and its headless check (`python/tests/test_click_page.py` runs it when `CWAR_NODE` is set) |
| `propose_spots.py`, `propose_spots_zoom.py` | a first pass at the spots by an AI model: the folder it works through, its answers as a clicks file, and a comparison of two annotations (step 4a). The second file is the zoom tool copied into the folder |
| `annotate_instance.py` | the annotation |
| `task_espresso.json` | the task: the seven steps of `espresso-basics` (1 water tank, 2 power button, 3 portafilter, 4 brew button, 5 drip tray, 6 steam wand, 7 steam knob), the parts' kinds and the labelling rule (a draft) |
| `task_espresso_script.json` | the ten-step task `espresso-script` on the same seven parts, for study blocks (the lead's default): the seven steps of `espresso-basics`, plus 3 remove the portafilter, 9 close the steam knob, 10 turn off the power; same parts' kinds and labelling rule |
| `extend_task.py` | the clicks file of a longer task from the clicks of a task on the same parts, without new clicks (step 5) |
| `clicks_hamilton.json`, `clicks_delonghi.json` | seed clicks: what the labelling started from, with the first run's spots, unchecked. They are not the labels |
| `transfer_demo.py`, `build_plan.py`, `shot_real.js` | one transfer, a plan, screenshots. `transfer_demo.py` renders its depth on the GPU: the device is fixed in the script |
| `name_parts.py`, `author_steps.py`, `labels_*.json`, `steps_hamilton.json` | the first run's naming and authoring (the annotation's names and guidance stages replace them). Both scripts fix their device to the GPU |
| `requirements-gpu.txt`, `environment-gpu.yml` | the two GPU environments |

The labelled clicks of the two real machines (`data/real/clicks/redo5/hamilton-beach.json` and `delonghi.json`, with the earlier rounds `redo1` to `redo4`), the ten-step clicks made from them (`data/real/clicks/script10/`), the ten-step copies of the instances (`data/real/espresso-script/`) and the files of the AI pointing test and of the first-pass labelling run (`data/real/pointing/`) are git-ignored, like all of `data/`. They exist only on the lead's machine.

## The first run (2026-12-14), as it was run

This is the record of the first run, kept as it was. Its flow is replaced by the one above; do not use it for new work.

These scripts ran the whole pipeline on two real espresso machines on 2026-12-14. The chain went from phone video to steps shown in the app's desktop simulation. The Hamilton Beach (`captures/IMG_0030`) is the reference and the De'Longhi (`captures/IMG_0031`) is the target. The outputs, figures and results are in `data/results/real/` (see its README), which is gitignored and is not on the machine that holds the rebuilt captures.

Run everything from the repo root. The GPU steps use a separate environment, `..\.venv-gpu`, outside the repo; see `requirements-gpu.txt` to recreate it. SAM and DINOv2 weights are read from `CWAR_MODELS_DIR`.

```powershell
$GPY = "..\.venv-gpu\Scripts\python.exe"
$env:CWAR_MODELS_DIR = "$PWD\models"
```

| Step | Script | Time on an RTX 4060 Laptop |
|---|---|---|
| 1. Splat from the walk at the end of each take | `train_splat.py` | 26 min / 15 min |
| 2. Metric instance frame and crop | `prep_instance.py`, `check_instance.py` | seconds |
| 3. Lift SAM masks and DINOv2 features into parts | `python -m cwar lift` | 7.3 / 7.7 min |
| 4. Name the parts the steps use (hand labels, also the scoring truth) | `name_parts.py` + `labels_*.json` | seconds |
| 5. Runtime copies for the app | `python -m cwar export` | seconds |
| 6. Author the steps on the reference | `author_steps.py` + `steps_hamilton.json` | seconds |
| 7. Transfer to one frame of the target, scored | `transfer_demo.py` | about 10 s |
| 8. Plan for the app, and a screenshot of every step | `build_plan.py`, `shot_real.js` | about 1 min |

```powershell
# 1. Gaussian splat on the walk frames only (the steps take the machine apart, which a static splat cannot show)
& $GPY -X utf8 scripts/real/train_splat.py captures/IMG_0030 captures/IMG_0030/work/splat --walk-from 77.0 --fps 59.971
& $GPY -X utf8 scripts/real/train_splat.py captures/IMG_0031 captures/IMG_0031/work/splat --walk-from 75.5 --fps 59.971

# 2. Metres from the 0.32 m blue ruler, +Y up, +Z toward the tripod camera, origin on the table; cropped to the machine
& $GPY -B scripts/real/prep_instance.py IMG_0030 data/real/espresso/hamilton-beach --ruler-m 0.32
& $GPY -B scripts/real/prep_instance.py IMG_0031 data/real/espresso/delonghi --ruler-m 0.32
& $GPY -B scripts/real/check_instance.py data/real/espresso/hamilton-beach data/results/real/instances/check_hamilton.jpg

# 3. Parts
& $GPY -B -m cwar --device cuda lift data/real/espresso/hamilton-beach --masks sam --features dinov2
& $GPY -B -m cwar --device cuda lift data/real/espresso/delonghi --masks sam --features dinov2

# 4. Names (clears all names first, then names the part under each labelled pixel)
& $GPY -B scripts/real/name_parts.py data/real/espresso/delonghi 04591.png scripts/real/labels_delonghi.json data/results/real/instances/named_delonghi.jpg
& $GPY -B scripts/real/name_parts.py data/real/espresso/hamilton-beach 07311.png scripts/real/labels_hamilton.json data/results/real/instances/named_hamilton.jpg

# 5. Runtime assets (no --gt: real machines have no ground-truth part file)
& $GPY -B -m cwar export data/real/espresso/hamilton-beach --out data/instances/espresso-real/hamilton-beach
& $GPY -B -m cwar export data/real/espresso/delonghi --out data/instances/espresso-real/delonghi

# 6. Steps (the tank step is skipped: no lifted part under its pixel)
& $GPY -B scripts/real/author_steps.py data/real/espresso/hamilton-beach 07311.png hb-real espresso-real/hamilton-beach data/guidance/hb-real.json data/results/real/instances/authored_hamilton.jpg scripts/real/steps_hamilton.json

# 7. Transfer to a De'Longhi frame; depth comes from the target's splat (a stand-in for phone depth)
& $GPY -B scripts/real/transfer_demo.py data espresso-real/hamilton-beach data/guidance/hb-real.json data/real/espresso/hamilton-beach 07311.png data/real/espresso/delonghi 04591.png data/results/real/transfer/transfer_04591.json data/results/real/transfer/transfer_04591.jpg espresso-real/delonghi
#    Controls on the reference machine itself: target data/real/espresso/hamilton-beach, frame 07168.png or 04670.png,
#    last argument espresso-real/hamilton-beach. Background greyed out: set $env:MASK_BG = "1" first.

# 8. One-block plan, then screenshots (start the server first in another terminal:
#    .venv\Scripts\python -m cwar serve --data data --port 8771 --host 127.0.0.1)
.venv\Scripts\python scripts/real/build_plan.py data/results/real/transfer/transfer_04591.json data/guidance/hb-real.json espresso-real/delonghi espresso-real/hamilton-beach candidates data/results/real/app/plan_real.json
node scripts/real/shot_real.js data/results/real/app/plan_real.json data/results/real/app/shot_real
```

To view the result in the app, run `.venv\Scripts\python -m cwar serve --data data` and open `/?mode=author&instance=espresso-real/delonghi`.

Checked after the move into the repo: steps 6 to 8 reproduce the saved results to within 0.1 mm. Steps 1 to 5 were not re-run, because they would overwrite the splats and part maps. The `data/real/espresso` instances on the lead's machine today are NOT this run's: they were made again from the videos on 2026-12-19, with held-out views and `--normalise` (see above).

Known limits of this run, and what changed since (the code as it stands on 2026-12-22):
- `build_plan.py` sets `confirm_required` to false for every step. *Removed by this work:* the server now computes `confirm_required` (always for a fallback or a dense placement, and for a match below the confirm threshold), and `build_plan.py` takes it from the transfer.
- `build_plan.py` pins each step at its scored placement and lists the live candidates after it. This changed after the first screenshots: before, the candidates view pinned a step on its first live candidate, which for a fallback was a region the matcher had given to another part. The app's own live path (`web/src/live.ts`) still does that. *Removed by this work:* the server now sends the placement first among the candidates, flagged `placed`, and `web/src/live.ts` (`liveDisplay`) pins the step there.
- For geometry fallbacks, the confidence the service reports is the matcher's "not visible" probability (checked in the code and on all 36 saved placements). *Removed by this work:* a fallback now reports its measured hit rate as its confidence (0.07 by default, or the calibration file's value for the pair's kind), and P(not visible) separately as `p_not_visible`.
- The improvement plan is in [docs/real-capture-improvements.md](../../docs/real-capture-improvements.md) (a copy of `data/results/real/improvements.md`, with a status section added on 2026-12-22).
