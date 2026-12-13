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
`reference`, `panel`, `part:<id>` or `none`.

**Touches.** A fingertip or controller tip within 1.5 cm of a part's surface samples for 250 ms logs a
`touch`. In simulation, clicking the object logs a simulated touch.

## Experimenter console

The console shows the plan and the current step's ground truth: true part, displayed part,
manipulation, offset, shown confidence and whether a confirm prompt fires. The participant never sees
this.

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

Blocks with condition `live` place each anchor at run time. The runtime sends the current frame,
intrinsics, pose and registration to `POST /api/transfer`; the server runs SAM, DINOv2 and the graph
matcher, then scores the placement against the target's annotation. On a headset this needs camera
frames. The code requests the WebXR `camera-access` feature, but Quest Browser support has not been
verified; on devices without it, use the desktop simulation or a handheld AR device.
