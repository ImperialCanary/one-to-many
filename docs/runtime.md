# WebXR apparatus: authoring, runtime, console, questionnaires (Sections 5.2, 5.4, 6)

One web app (`web/`, three.js + WebXR, no framework), served by `python -m cwar serve`. It has four
modes:

| URL | who | what |
|---|---|---|
| `/?mode=console` | experimenter, laptop | create sessions from plans, drive the runtime, code behaviour, launch questionnaires |
| `/?mode=run&session=<id>` | participant, Quest 3 | passthrough AR guidance (add `&sim` for the desktop simulation) |
| `/?mode=author&instance=<cat>/<inst>` | author | anchor steps to parts, name and merge parts, set landmarks |
| `/?mode=questionnaire&session=<id>&block=<b>` | participant, tablet | NASA-TLX, trust, demographics, post-study |

## Running it

```bash
cd web && npm install && npm run build && cd ..
python -m cwar serve --data data            # http://localhost:8000
```

During development run `npm run dev` in `web/`; Vite proxies `/api` and `/ws` to port 8000.

### Quest 3

WebXR needs a secure context. Use one of these:

- **USB.** `adb reverse tcp:8000 tcp:8000`, then open `http://localhost:8000/?mode=run&session=...` in
  the Quest Browser. Localhost counts as secure.
- **Wi-Fi.** Serve HTTPS with a certificate the headset trusts:
  `python -m cwar serve --ssl-certfile cert.pem --ssl-keyfile key.pem`. A self-signed certificate made
  with `mkcert` works once its root is installed on the headset.

"Enter AR (passthrough)" requests `immersive-ar` with `local-floor`, plus optional `hand-tracking`,
`anchors`, `hit-test` and `camera-access`.

## Splat rendering (`web/src/render/splat.ts`)

The renderer draws instanced quads with exactly the projection model of the Python rasterizer:

- 2D covariance from the 3D covariance with the 0.3 px low-pass;
- quads spanning ±3 sigma along the eigenvectors;
- `alpha = min(0.99, o exp(-r^2/2))`;
- back-to-front premultiplied blending after a worker-side 16-bit counting sort.

Part ids travel with every splat, so parts can be tinted or the rest dimmed. Clicks pick on the CPU and
snap to parts. An end-to-end test renders a capture frame in headless Chromium and compares it with the
Python rasterizer's image of the same camera: **PSNR 52 dB**. To inspect the two images after changing
the renderer, start the server on port 8765 and run `node e2e/debug-parity.mjs <out dir>`.

## Authoring (Section 5.2)

- **Splat surface.** The reference splat on the desktop or in VR. Hovering highlights the part under
  the pointer. Typing an instruction and clicking a part creates an anchor: the click snaps to the part
  region and is stored as `(part id, normalised offset, content)`. Content types are `instruction`,
  `label` and `glyph`.
- **Video-frame surface.** One of the capture frames. The click is lifted onto the splat along the
  frame's camera ray: the frame-based authoring status quo, for the formative comparison.
- **Physical surface.** Passthrough AR on the registered physical reference.
- **Part editing.** Rename parts and set their *concept* (repeated parts share one), merge
  over-segmented parts (recorded as aliases), and place registration landmarks.
- **Formative sessions.** "Log as formative session" records anchor creation, edits and timings in a
  session log, enough for the 6 to 8 formative sessions.

## Participant runtime (Sections 5.4, 6)

The experimenter starts each block from the console. For every step the runtime:

1. Loads the target's annotated part map and, in simulation, its splat as a stand-in for the physical
   object.
2. Shows the step through the block's technique (`web/src/techniques.ts`):

   | technique | rendering |
   |---|---|
   | `plain` | label + leader line + marker at the displayed anchor |
   | `confidence` | opacity, outline and hedged wording from the shown confidence (>=0.8 solid; 0.5-0.8 dashed, "Likely: ..."; <0.5 dotted, "Possibly: ...?") |
   | `candidates` | the top-3 candidate parts glow at decreasing strength, the label sits on the best, "or here?" markers on the others |
   | `reference` | the authored reference splat as a miniature beside the object, with the authored anchor and part highlighted |
   | `confirm` | on low-confidence steps: "Is this the <part>?" with Yes/No; "No" walks down the candidates, then asks the participant to find the part |

3. Logs `step_start` with the manipulation, gaze AOI changes, fingertip touches, poses at 10 Hz,
   confirmation prompts and responses, and `step_end`.

Participants press **Done** or **Problem** on a panel below their line of sight (`N`/`P` keys in
simulation). The experimenter can complete steps and code behaviour from the console.

**Registration.** In passthrough the physical object must be registered. The experimenter touches the
target's landmarks with a controller tip, or holds an index fingertip on each for 1.5 s. A rigid fit
(Horn's method) shows its RMS before it is accepted. Choose four or more landmarks on rigid, well-spread
parts.

**Gaze areas of interest.** Quest 3 has no eye tracking, so head gaze is the proxy. A forward ray is
tested against the labels, the reference view, panels and the target's parts, giving `label`,
`reference`, `panel`, `part:<id>` or `none`. The part is found by the pixel lift's own rule (see
"Frames with and without depth" below; `PartIndex.liftRay`): the front-most part-map sample in the
narrowest cylinder round the ray that holds any, of 4 to 15 mm radius. Until 2026-12-22 it was the front-most
sample within 2 cm of the ray, which often named a part in front of the one under the ray. A ray that
passes 15 to 20 mm from every part now gives no part. AOI logs from before and after this change are not
comparable. Measured by the web fixer on the camera rays through the 1177 visible real placements (the
evaluation's cameras, no headset): the AOI part equals the evaluation's landed part 876 times with the
old exports (798 with the 2 cm rule), and 990 to 1001 times with the targets exported again (769 to 784
with the 2 cm rule; 8 exports that differ in the random sample kept per voxel, below). Exporting a target
again changes the AOI part of 234 of the 1177 rays (300 with the 2 cm rule).

**Touches.** A fingertip or controller tip within 1.5 cm of a part's surface samples for 250 ms logs a
`touch`. In simulation, clicking the object logs a simulated touch; its part comes from the click's ray,
by the same rule as the gaze AOI.

**Part highlights.** The `candidates` technique and the `confirm` prompt highlight a part by drawing
points at its export samples (`web/src/render/overlay.ts`). At most 400 are drawn (`HIGHLIGHT_MAX_POINTS`),
taken evenly through the export's list, so a part always gives the same picture; a part with 400 or fewer
is drawn in full. Exports before 2026-12-22 held 400 random samples per part, so a large part stays a
speckle, as it was, instead of turning into a solid region. Measured by the web fixer on the two real
machines (6 evaluation cameras per machine), against the old exports: the body's highlight covers 1.2 to
1.4 times the pixels it did (5.6 to 6.9 times if every sample were drawn), and its mean overlap is 1.3
against 1.6 to 1.8. Buttons cover the same pixels as before. The Hamilton Beach steam wand covers 1.68
times the pixels, because its samples now cover the whole wand instead of clumping at its dense end; the
De'Longhi's steam wand and steam knob cover 1.07 to 1.13 times.

## Experimenter console

The console shows the plan and the current step's ground truth: true part, displayed part,
manipulation, offset, shown confidence and whether a confirm prompt fires. For a live step it adds what
the pipeline did (see *Live condition* below). The participant never sees this.

| action | key |
|---|---|
| complete the step | Space |
| code a wrong-part action | W |
| code a verbal detection (also sent to the runtime as an experimenter report) | D |
| code recovery | R |
| free-text note | — |

At the end of a block it links the questionnaire for that block. The event log updates live.

## Event log

`data/sessions/<id>/events.jsonl`. The schema is documented in `python/cwar/study/process.py`. The
server stamps every event with `ts_server`. Telemetry is posted in batches every second and retried on
failure. Test sessions created by the end-to-end suite are marked `exclude` and ignored by
`cwar process`.

## Live condition

Blocks with condition `live` place each anchor at run time. For every step the runtime sends the current
frame, its intrinsics and pose, the registration (`object_to_world`) and, in the desktop simulation, a
depth map rendered on the CPU, to `POST /api/transfer`. The server runs SAM, DINOv2 and the matcher, and
scores the placement against the target's annotation (`docs/transfer.md`). While the pipeline runs,
nothing is drawn and the console says "live step: the pipeline is placing the anchor...".

**Method.** `?transfer=parts|hybrid|dense` on the runtime page sets the method, for example
`/?mode=run&session=<id>&sim&transfer=hybrid`. Without it the plan block's `transfer_method` applies.
Without either, the request names no method and the server chooses (`transfer_method` in
`python/cwar/server/app.py`): `CWAR_TRANSFER_METHOD` when the server was started with it, else by the kind
of the pair (`docs/transfer.md`, *Kind of pair*): `hybrid` when the target is another model than the
reference, `parts` when it is the same machine or the same model. Before 2026-12-23 the last step was
`parts` for every pair. An unknown name is refused by the server (400), and the step shows the failure
message below. A name of blanks only is an unknown name ("unknown transfer method ''"); an empty name is no
name.

The response says which method ran and who chose it:

| key | content |
|---|---|
| `method` | the method that ran: `parts`, `hybrid` or `dense` |
| `method_requested` | the method the request named, null when it named none |
| `method_source` | who chose the method: `request` (the block or the URL), `environment` (`CWAR_TRANSFER_METHOD`) or `pair_kind` (the default of the pair's kind) |
| `method_fallback` | null, or one line when `hybrid` was the default of the pair's kind and could not run, so that `parts` ran: "hybrid, the default for a different_model pair, could not run (<reason>); parts ran instead" |

**When the default cannot run.** If `hybrid` is the server's own choice (`method_source` `pair_kind`) and
cannot run, the server runs `parts` instead of failing the step, and the step is shown as usual. Two
cases: the reference's spot descriptors cannot be built (its capture folder has no training views, or any
error while they are pooled, a guidance package whose anchor positions cannot be read included), and a
request without depth whose image has another size than its camera, which only the part matcher takes.
The calibration is then looked up for `parts`, and the server logs one warning ("transfer on reference
<key>: hybrid, the default for a different_model pair, could not run (...); parts ran instead"). The line
is one line whatever the error says. A failure is not remembered: the next request tries `hybrid` again.
An error after the spot descriptors are built, in the spot matching of the frame itself, is not caught:
the step fails as it would for `hybrid` asked for. A method that was asked for, by the block, the URL or
`CWAR_TRANSFER_METHOD`, is never replaced: the request fails as before (400 "reference ... has no training
views ...; use method parts" when the training views are missing; another error while pooling is the
server's 500). A reference lifted with other features than the server runs is a 400 for the default too,
as it is for `parts` and `hybrid` asked for.

**What the default rests on, and what was not measured.** The default is built and tested on procedural
data (`python/tests/test_transfer_service.py`, `python/tests/test_server.py`). The server has not been run
with it on the real machines. The numbers behind it are the evaluation's, which was run on the real
machines (`data/real/eval/pairs-yaw`): on the other machine the part matcher is correct on 18 of the 162
visible anchors and hybrid on 51; on the same machine the part matcher is correct on 141 and hybrid on
126. Their limits: two machines of one kind of object, 35 test photos from 25 viewpoints that are frames
of the scans' own videos, and a depth map rendered from the target's scan. No pair of two captures of one
model has been measured, so `same_model` keeps `parts`. On a frame without depth (the headset) the default
is the same: `hybrid` on a different model, `parts` on the same machine or model. Through the server that
path is tested on procedural data only. The evaluation measured pins placed without depth on the real
machines on 2026-12-24, and there the part matcher is the weakest of the three methods on both kinds of
pair; the default was chosen from the numbers with depth and has not been changed (see *Frames with and
without depth* below).

**The first hybrid step of a reference** pools the reference's spot descriptors and writes them to
`<reference capture>/spots/`. The server reviewer measured 60 to 100 s for it on the RTX 5060
(`scripts/real/README.md`, step 9), and every other transfer waits meanwhile. With the default this
is the first live step on a different model: run one transfer on the pair before a session. The
procedural instances of the demo data root carry no model name, so a reference and another instance are a
`different_model` pair there, and a live block without a method runs `hybrid`.

**Two methods in one study.** A study whose live blocks name no method, on a server started without
`CWAR_TRANSFER_METHOD`, runs two methods: `hybrid` in the blocks whose target is another model than the
reference, `parts` in the blocks on the same machine or the same model. Within a `hybrid` block, a step
on which the default could not run is placed by `parts`. The `step_start` of a live step tells them apart
(`docs/studies.md`, *The live condition*): `method` is the method that ran, `pair_kind` the kind of the
pair, `method_requested` what the block or the URL asked for (null: nobody asked), `method_source` and
`method_fallback` the server's two keys. So `parts` on a `different_model` pair with `method_requested`
null is `CWAR_TRANSFER_METHOD=parts` when `method_source` is `environment`, and `hybrid` that fell back
when `method_source` is `pair_kind` and `method_fallback` holds the server's line. A `step_start` written
by the web app before 2026-12-24 lacks the two keys, and both are null when the server does not send them
(a server from before the change, whose default was `parts` for every pair). Without them only the
server's own log, with its warning per fallback, tells the two cases apart.

**Which part is named.** The label, the confirm question and the "find it yourself" message name the part
the server scored the step against: the part of the hand-marked spot. That need not be the part the plan
names after the reference piece the anchor was authored on. On the procedural demo pair, step 2 asks for
the power switch where the plan says "body". When the server had no truth for the step, the plan's part
name is used.

**The confirm prompt.** Under the `confirm` technique a live step asks "Is this the <part>?" whenever the
server flags the placement (`confirm_required`): always for a geometry fallback or a dense spot match,
which are guesses whatever their number, and for a matched part whose confidence is below 0.6 (the study
default `confirm_threshold`). Other techniques never ask. "No" walks down the candidates, then asks the
participant to find the part.

**When nothing is shown.** The participant reads one of three messages:

| case | message |
|---|---|
| the pipeline placed nothing for the step | "The system could not place this step. <step text> (find the <part> yourself)" |
| the request failed | "Live placement failed: Error: transfer: <status> <the server's answer>", for example a 400 with its one-line reason |
| the device gives no camera frames | "Live placement needs camera frames, which this device does not provide. Use the desktop simulation or a handheld device." |

The failure message shows the raw server text to the participant; the experimenter sees it in the console
too.

**The console's truth panel** for a live step:

```
<step text>
true part: <part scored against> - displayed on: <part under the marker>
manipulation: live offset 2.2 cm - shown confidence 35% - confirm prompt
live placement: dense spot match - confidence 35% - P(part not visible) 45%
transfer: method hybrid - pair different model - canonical frame not used (reference frame not canonical) - scored against the marked spot
```

The fourth line names the kind of placement: matched part, geometry fallback (no part matched), dense
spot match, nothing placed, nothing placed (no camera frame), or nothing placed (the request failed),
followed by the error. The fifth line names the method that ran and the kind of the pair, and then says
what the step was scored against: "the marked spot", "the point derived from the anchor offset", the same
followed by "by the runtime (the frame had no depth)", or "not scored (no truth for this step)". When the
pair's default method could not run on the step, the line ends with the server's line about it
(`method_fallback`): "transfer: method parts - pair different model - ... - hybrid, the default for a
different_model pair, could not run (<reason>); parts ran instead". When nothing was displayed, the second
line reads "true part: <part> - nothing displayed". The example values are those of step 1 in the lead's run on procedural
stand-ins (2026-12-19, method hybrid, confirm technique): a dense placement 2.2 cm from the marked spot.

**Frames with and without depth.** The desktop simulation sends depth, so the server places in 3D and
scores (`scored_by` `server`). On the headset, WebXR frames carry no depth: the server returns a pixel
and the error class `missing`, and the runtime lifts the pixel onto the target's part map along the camera
ray. On a different model that pixel now comes from `hybrid` unless a method was asked for: a matched part
where the part matcher found one, else the best spot match in the whole image (before 2026-12-23: the part
matcher's geometric guess). The runtime takes the front-most part-map sample in a cylinder around the
ray. The cylinder's radius for each part is that part's own sample spacing (the median distance from a sample to the nearest other sample of
the part, which the runtime estimates from a few hundred of its samples), clamped to 4 to 15 mm. When no
part has a sample that close to the ray, every part's radius is 8 mm, and then 15 mm. The gaze AOI and
simulated touches use the same rule. It then scores that point itself
against the true position the server sent (`scored_by` `client`). The two are not produced the same way;
keep them apart in an analysis.

Exports that carry `points_voxel_m` (since 2026-12-22) have one sample per occupied 4 mm voxel of each
part (`docs/pipeline.md`). Where a part's Gaussians lie further apart than the voxel, so do its samples.
On the two real machines every part's spacing is 4 mm or less (at most 2.8 and 2.9 mm as the runtime
estimates it, 3.0 and 2.9 mm over all samples), so every first cylinder has a 4 mm radius, as with the
earlier fixed rule. On the procedural instances the spacing is 11 to 12 mm on the cabinet's side, top and
bottom panels and shelf (7.5 mm on its back panel), about 10 mm on the bicycle's spokes and 5 mm on the
espresso body, and their cylinders have that radius. Older exports had at most 400 samples per part (400
on every large part), with a spacing of 5.0 and 6.3 mm on the bodies of the two real machines, and a
cylinder of 4 mm radius passed between them onto a part behind. With such an export the body now gets a
radius of 5 to 6.3 mm, which helps only a little (part agreement 874 to 876
instead of 870 in the measurements below). Export old instances again.

Measured by the lift and web fixers on the two real machines (2026-12-22, the De'Longhi in its frame from
before the turn of 2026-12-23; not measured again since), with the evaluation's cameras and placements, 1177 visible placements, targets exported again and the browser's own lift:
- the lifted part equals the evaluation's landed part 990 to 1001 times, against 1160 for the part map at
  the evaluation's own point (870 and 940 with the old exports and the old lift). Which Gaussian of a
  voxel an export keeps is random (reproducible), and the count depends on it: over 4 seeds, 990 to 997
  with the current code (990 for the export it writes) and 995 to 1001 with the code of earlier that day
  (1001 for the lift fixer's export);
- over these 8 exports, 5.2 to 5.4% of lifts land more than 3 cm behind the visible surface (9.4% before)
  and 16.0 to 17.0% more than 1 cm in front of it (16.2%); the median lift error is 5.7 mm (8.4 mm);
- scoring the evaluation's own points on the lift fixer's export, the client counts 466 correct against
  the evaluation's 463 (523 before, with the sparser samples). This was not measured again on the export
  the code now writes.

**Small parts in front of the body.** The lift takes the front-most sample in the narrowest cylinder, so
the denser body often catches a ray about 1 cm in front of a button or knob. On the 605 placements whose
landed part is the step's own part, the lift agrees 593 times with the old exports and 572 to 578 times
with the targets exported again (8 exports), inside the net gain above. Preferring a smaller part's
sample 2 to 4 mm from the ray and up to 1 to 1.5 cm behind the hit brings this up to 577 to 587 on the
export the code writes (583 to 587 at 3 and 4 mm). But on all 8 exports every variant tried costs
placements on the body (on that export 320 down to 299 at 3 mm, 1 cm and a part with at most a tenth of
the front part's samples; down to 247 at the widest setting). On that export every variant also costs
overall agreement (990 down to 989 at 2 mm, 1 cm and a tenth, to 986 at 3 mm, 1 cm and a tenth, and to 946
at worst); on 4 of the other 7 exports a variant at 2 mm and 1 cm gains up to 6. So it was not adopted
(the web fixer). A real fix needs the surface: depth rendered from the registered target splat at the pixel.

The headset path was checked with these real cameras and placements and on procedural part maps, never on
a device. `hybrid` as the default on a frame without depth is tested on procedural data: it runs, and
places the anchors the part matcher did not match by spot matching in the image
(`test_the_default_on_a_frame_without_depth_is_hybrid_in_the_image`). It has not been run on the real
machines through the server and the runtime's lift.

**How often a pin placed without depth is right** was measured by the evaluation instead (run on the real
machines, 2026-12-24). `cwar eval-pairs --no-depth` placed the pins as the server does for a frame without
depth: the shared frame of reference and target is off ("no depth map") and the part matcher works in the
image alone. Each pixel was then judged by the usual rule (on the step's part and within 3 cm of the marked
spot), lifted with the depth rendered from the target's scan. That stands for the runtime's lift onto the
registered part map, so a perfect registration is assumed. Correct of the 162 visible anchors per kind of
pair:

| method | same machine, with depth | same machine, without | different model, with depth | different model, without |
|---|---|---|---|---|
| the part matcher (`parts`, the evaluation's `full`) | 141 | 26 | 18 | 16 |
| `hybrid` | 126 | 96 | 51 | 43 |
| `dense` | 105 | 105 | 47 | 47 |

The part matcher on the same machine loses 71.0 points (95% interval [-80.9, -63.0], 25 viewpoints
resampled): 99 of its 141 correct pins with depth were the authored position carried through the shared
frame, which is off without a depth map. `hybrid` on the same machine loses 18.5 points [-26.9, -10.3];
on a different model its change (-4.9 points [-11.5, +2.6]) and the part matcher's (-1.2 [-7.3, +3.3])
cannot be told from no change; `dense` is unchanged. Without depth `dense` and `hybrid` cannot be told
apart, and both are far above the part matcher on both kinds of pair. So on a headset the default of a
same-machine or same-model block (`parts`) is the weakest of the three. The default has not been changed:
whether a frame without depth should default to `hybrid` or `dense` on every kind of pair is the study
owner's decision (open). Limits: the same two machines and 35 test photos from 25 viewpoints, frames of
the scans' own videos; a perfect registration is assumed; the confidences of these pins were not
evaluated; nothing has run on a headset. The differences between methods, the buttons and the file
locations are in `docs/transfer.md` (*Kind of pair*, **Frames without depth**).

**Late answers.** A placement that arrives after its step was completed, or after its block ended or was
restarted, is dropped: nothing is drawn and no `step_start` is logged for it, only its `step_end`.

What a live step logs, and how an unscored step looks in the log, is in
[studies.md](studies.md#the-live-condition). On a headset this needs camera frames. The code requests the
WebXR `camera-access` feature, but Quest Browser support has not been verified; on devices without it,
use the desktop simulation or a handheld AR device.
