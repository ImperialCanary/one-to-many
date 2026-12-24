// The "live" condition: anchors placed at run time by the transfer pipeline (POST /api/transfer)
// instead of by the injection harness. Frames come from the desktop simulation (the stand-in splat,
// rendered with a CPU depth map) or, on devices exposing WebXR raw camera access, from the camera.

import * as THREE from 'three';
import type { PartIndex } from './lib/partmap';
import { classifyPlacement, displayCandidates, liveConfirmRequired, liveInfo, LOOKUP_M } from './lib/placement';
import type { Candidate, Display, ErrorClass, LiveInfo, PlanBlock, PlanStep, Technique, TransferResponse, Vec3 } from './lib/types';
import type { SplatMesh } from './render/splat';
import type { XRApp } from './xr/app';

export interface Frame {
  image: Blob;
  width: number;
  height: number;
  camera: { width: number; height: number; fx: number; fy: number; cx: number; cy: number; w2c: number[][]; name: string };
  depth: Float32Array | null; // row-major, top row first, metres along the optical axis (NaN = unknown)
}

/** OpenCV-convention intrinsics and world->camera pose for a three.js perspective camera. */
export function cameraDict(cam: THREE.PerspectiveCamera, width: number, height: number): Frame['camera'] {
  cam.updateMatrixWorld();
  const fy = height / 2 / Math.tan(((cam.fov * Math.PI) / 180) / 2);
  const v = cam.matrixWorldInverse.elements; // column-major GL view matrix (x right, y up, z back)
  const gl = [
    [v[0], v[4], v[8], v[12]],
    [v[1], v[5], v[9], v[13]],
    [v[2], v[6], v[10], v[14]],
    [0, 0, 0, 1],
  ];
  const w2c = [gl[0], gl[1].map((x) => -x), gl[2].map((x) => -x), gl[3]];
  return { width, height, fx: fy, fy, cx: width / 2, cy: height / 2, w2c, name: 'live' };
}

/** Depth map from splat centres (z-buffer with a small footprint) for the simulated camera. */
export function splatDepth(splat: SplatMesh, cam: THREE.PerspectiveCamera, width: number, height: number, radius = 2): Float32Array {
  const depth = new Float32Array(width * height).fill(Number.POSITIVE_INFINITY);
  splat.updateMatrixWorld();
  const mv = new THREE.Matrix4().multiplyMatrices(cam.matrixWorldInverse, splat.matrixWorld);
  const m = mv.elements;
  const fy = height / 2 / Math.tan(((cam.fov * Math.PI) / 180) / 2);
  const P = splat.data.positions;
  for (let i = 0; i < splat.data.count; i++) {
    if (splat.data.colors[4 * i + 3] < 80) continue;
    const x = P[3 * i], y = P[3 * i + 1], z = P[3 * i + 2];
    const cx = m[0] * x + m[4] * y + m[8] * z + m[12];
    const cy = m[1] * x + m[5] * y + m[9] * z + m[13];
    const cz = -(m[2] * x + m[6] * y + m[10] * z + m[14]);
    if (cz <= 0.01) continue;
    const u = (fy * cx) / cz + width / 2;
    const vv = (-fy * cy) / cz + height / 2;
    const ui = Math.floor(u), vi = Math.floor(vv);
    for (let dy = -radius; dy <= radius; dy++) {
      for (let dx = -radius; dx <= radius; dx++) {
        const px = ui + dx, py = vi + dy;
        if (px < 0 || py < 0 || px >= width || py >= height || dx * dx + dy * dy > radius * radius) continue;
        const k = py * width + px;
        if (cz < depth[k]) depth[k] = cz;
      }
    }
  }
  for (let k = 0; k < depth.length; k++) if (!Number.isFinite(depth[k])) depth[k] = Number.NaN;
  return depth;
}

/** Capture the simulated view: the stand-in object only, at a fixed resolution. */
export async function captureSimFrame(app: XRApp, standIn: SplatMesh, width = 640, height = 480): Promise<Frame> {
  const cam = app.camera.clone();
  cam.aspect = width / height;
  cam.updateProjectionMatrix();
  const target = new THREE.WebGLRenderTarget(width, height, { colorSpace: THREE.NoColorSpace });
  // the simulated camera sees only the physical object's stand-in: no grid, labels, panels or reference view
  const hide: THREE.Object3D[] = [];
  app.scene.traverse((o) => {
    if (o === app.scene || o === standIn || o.visible === false) return;
    let keep = false;
    for (let p: THREE.Object3D | null = standIn; p; p = p.parent) if (p === o) keep = true;
    if (!keep && !(o as THREE.Light).isLight) hide.push(o);
  });
  const vis = hide.map((o) => o.visible);
  hide.forEach((o) => (o.visible = false));
  const bg = app.scene.background;
  app.scene.background = new THREE.Color(0.8, 0.8, 0.8);
  await standIn.sortNow(cam);
  app.renderer.setRenderTarget(target);
  app.renderer.render(app.scene, cam);
  const px = new Uint8Array(width * height * 4);
  app.renderer.readRenderTargetPixels(target, 0, 0, width, height, px);
  app.renderer.setRenderTarget(null);
  app.scene.background = bg;
  hide.forEach((o, i) => (o.visible = vis[i]));
  target.dispose();
  const c = document.createElement('canvas');
  c.width = width;
  c.height = height;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(width, height);
  for (let y = 0; y < height; y++) img.data.set(px.subarray((height - 1 - y) * width * 4, (height - y) * width * 4), y * width * 4);
  ctx.putImageData(img, 0, 0);
  const blob = await new Promise<Blob>((r) => c.toBlob((b) => r(b!), 'image/png'));
  return { image: blob, width, height, camera: cameraDict(cam, width, height), depth: splatDepth(standIn, cam, width, height) };
}

/** Experimental: a passthrough camera frame via WebXR Raw Camera Access (where the browser supports it). */
export async function captureXRFrame(app: XRApp): Promise<Frame | null> {
  const session = app.renderer.xr.getSession() as (XRSession & { enabledFeatures?: string[] }) | null;
  if (!session || !(session.enabledFeatures ?? []).includes('camera-access')) return null;
  const gl = app.renderer.getContext() as WebGL2RenderingContext;
  const frame = (app.renderer.xr as unknown as { getFrame: () => XRFrame }).getFrame();
  const ref = app.renderer.xr.getReferenceSpace();
  const pose = frame && ref ? frame.getViewerPose(ref) : null;
  const view = pose?.views[0] as (XRView & { camera?: { width: number; height: number } }) | undefined;
  if (!view?.camera) return null;
  const Binding = (window as unknown as { XRWebGLBinding?: new (s: XRSession, g: WebGL2RenderingContext) => { getCameraImage: (c: unknown) => WebGLTexture } }).XRWebGLBinding;
  if (!Binding) return null;
  const tex = new Binding(session, gl).getCameraImage(view.camera);
  const { width, height } = view.camera;
  const fb = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  const px = new Uint8Array(width * height * 4);
  gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, px);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.deleteFramebuffer(fb);
  const c = document.createElement('canvas');
  c.width = width;
  c.height = height;
  const ctx = c.getContext('2d')!;
  const img = ctx.createImageData(width, height);
  for (let y = 0; y < height; y++) img.data.set(px.subarray((height - 1 - y) * width * 4, (height - y) * width * 4), y * width * 4);
  ctx.putImageData(img, 0, 0);
  const blob = await new Promise<Blob>((r) => c.toBlob((b) => r(b!), 'image/png'));
  const p = view.projectionMatrix;
  const fx = (p[0] * width) / 2;
  const fy = (p[5] * height) / 2;
  const m = new THREE.Matrix4().fromArray(view.transform.inverse.matrix);
  const e = m.elements;
  const glr = [[e[0], e[4], e[8], e[12]], [e[1], e[5], e[9], e[13]], [e[2], e[6], e[10], e[14]], [0, 0, 0, 1]];
  const w2c = [glr[0], glr[1].map((x) => -x), glr[2].map((x) => -x), glr[3]];
  return { image: blob, width, height, depth: null,
    camera: { width, height, fx, fy, cx: width / 2 - (p[8] * width) / 2, cy: height / 2 + (p[9] * height) / 2, w2c, name: 'xr-camera' } };
}

/**
 * The form of POST /api/transfer. `method` ('parts' | 'hybrid' | 'dense') is sent only when given, so that
 * the server's default applies otherwise (its CWAR_TRANSFER_METHOD, else by the kind of the pair: 'hybrid' on a
 * different model, 'parts' on the same machine or model).
 */
export function transferForm(frame: Frame, block: Pick<PlanBlock, 'reference_instance' | 'guidance' | 'target_instance'>,
  objectToWorld: THREE.Matrix4, method: string | null = null): FormData {
  const fd = new FormData();
  fd.append('image', frame.image, 'frame.png');
  if (frame.depth) fd.append('depth', new Blob([frame.depth.buffer as ArrayBuffer]), 'depth.f32');
  fd.append('camera', JSON.stringify(frame.camera));
  fd.append('reference', block.reference_instance);
  fd.append('guidance', block.guidance);
  fd.append('target', block.target_instance);
  fd.append('object_to_world', JSON.stringify(Array.from(objectToWorld.elements)));
  if (method) fd.append('method', method);
  return fd;
}

/** Run the transfer pipeline on one frame. Returns the whole response, not only its placements. */
export async function requestTransfer(frame: Frame, block: PlanBlock, objectToWorld: THREE.Matrix4,
  method: string | null = null): Promise<TransferResponse> {
  const res = await fetch('/api/transfer', { method: 'POST', body: transferForm(frame, block, objectToWorld, method) });
  if (!res.ok) throw new Error(`transfer: ${res.status} ${await res.text()}`);
  const out = (await res.json()) as TransferResponse;
  if (!out || !Array.isArray(out.placements)) throw new Error('transfer: the response has no placements');
  return out;
}

/** The lift's cylinder radii and per-part factor (partmap.ts, PartIndex.liftRay). */
export { LIFT_RADII_M, LIFT_SPACING_FACTOR } from './lib/partmap';

/**
 * The part a world ray (head gaze, a mouse pointer) points at: the part map's sample it lifts onto, by the
 * pixel lift's own rule. The front-most sample within 2 cm of the ray, used before, was often a part in front
 * of the one under the ray, and the more often the denser the exported samples (on the real machines it
 * agreed with the evaluation's landed part 798 and 773 times of 1177, against 876 and 990 for this rule).
 */
export function rayToPart(parts: PartIndex, ray: THREE.Ray, objectToWorld: THREE.Matrix4): number | null {
  const r = ray.clone().applyMatrix4(objectToWorld.clone().invert());
  return parts.liftRay([r.origin.x, r.origin.y, r.origin.z], [r.direction.x, r.direction.y, r.direction.z])?.part ?? null;
}

/** Lift a pixel onto the registered part map along the camera ray (when no depth was available). */
function uvToObject(uv: [number, number], cam: Frame['camera'], parts: PartIndex, worldToObject: THREE.Matrix4): Vec3 | null {
  const R = cam.w2c;
  const dc = new THREE.Vector3((uv[0] - cam.cx) / cam.fx, (uv[1] - cam.cy) / cam.fy, 1);
  const Rt = new THREE.Matrix3().set(R[0][0], R[1][0], R[2][0], R[0][1], R[1][1], R[2][1], R[0][2], R[1][2], R[2][2]);
  const t = new THREE.Vector3(R[0][3], R[1][3], R[2][3]);
  const origin = t.clone().applyMatrix3(Rt).multiplyScalar(-1).applyMatrix4(worldToObject);
  const dir = dc.applyMatrix3(Rt).transformDirection(worldToObject);
  return parts.liftRay([origin.x, origin.y, origin.z], [dir.x, dir.y, dir.z])?.point ?? null;
}

/**
 * The display of a live step from the transfer response, with what is logged about it.
 *
 * Every technique pins its marker on `display.position`, or on `display.candidates[0]` (candidates, confirm):
 * the two are the same point, the scored placement. `confirm_required` is whether the confirm prompt fires,
 * which only the confirm technique does; `extra.needs_confirmation` is the placement's own flag.
 * `methodRequested` is what was asked of the server (null: its default) and is only logged.
 *
 * `target_part` and `target_name` are the part the step is scored against, and the caller must put them on
 * the step it shows and logs. The server scores against the hand-marked spot of the step, whose part need not
 * be the plan's: the plan takes the target's part that has the name of the lifted reference part the anchor
 * was authored on (a power switch authored on the piece "body" has the plan target "body"). The plan's part
 * is kept only when the server named none (no truth for the step, or an older server).
 *
 * A frame without depth gives the server no 3D position: it answers error class 'missing' for a placement
 * that the runtime then lifts onto the part map and shows. Such a placement is scored here, against the true
 * position the server sent (`extra.scored_by` 'client'), instead of being logged as missing at offset 0.
 */
export function liveDisplay(step: PlanStep, response: TransferResponse, frame: Frame, parts: PartIndex,
  objectToWorld: THREE.Matrix4, technique: Technique = 'plain', methodRequested: string | null = null):
  { display: Display | null; extra: LiveInfo; confirm_required: boolean; target_part: number; target_name: string } {
  const p = response.placements.find((x) => x.anchor_id === step.anchor_id);
  const scoredPart = typeof p?.target_part === 'number' ? p.target_part : null;
  const target_part = scoredPart ?? step.target_part;
  const target_name = scoredPart === null ? step.part_name : parts.part(scoredPart)?.name || step.part_name;
  const w2o = objectToWorld.clone().invert();
  const pos = p ? p.xyz_object ?? (p.uv ? uvToObject(p.uv, frame.camera, parts, w2o) : null) : null;
  const extra: LiveInfo = { ...liveInfo(response, p, !!pos, methodRequested), target_name, scored_by: null };
  if (!p || !pos) return { display: null, extra, confirm_required: false, target_part, target_name };
  const listed = p.candidates
    .map((c) => ({ c, xyz: c.xyz_object ?? (c.uv ? uvToObject(c.uv, frame.camera, parts, w2o) : null) }))
    .filter((x) => x.xyz)
    .map(({ c, xyz }): Candidate => {
      const part = c.part ?? parts.nearestPart(xyz!, LOOKUP_M)?.part ?? -1;
      return { part, name: part >= 0 ? parts.label(part) : '', prob: c.prob, position: xyz!, ...(c.placed ? { placed: true } : {}) };
    });
  // the part under the placement: as scored by the server, else as the server put it on the placement's own entry
  const own = p.candidates.find((c) => c.placed);
  const landed = p.landed_part ?? own?.part ?? parts.nearestPart(pos, LOOKUP_M)?.part ?? -1;
  const landedName = landed >= 0 ? parts.label(landed) : '';
  const candidates = displayCandidates({ part: landed, name: landedName, confidence: p.confidence, position: pos }, listed);
  // error_class is null when the server had no truth for the step: the display then reads 'correct', as it
  // always did, and extra.scored_by (null) and extra.truth_source (null) are what say that it was not scored.
  // Such a step has no offset and no true position (null): a made-up 0 would read as a perfect placement.
  let score: { error_class: ErrorClass; semantic_kind: string | null; offset_m: number | null } = { error_class: 'correct', semantic_kind: null, offset_m: null };
  if (p.error_class === 'missing') {
    if (scoredPart !== null && p.true_position) {
      const offset_m = Math.hypot(pos[0] - p.true_position[0], pos[1] - p.true_position[1], pos[2] - p.true_position[2]);
      score = { ...classifyPlacement(scoredPart, landed, offset_m, parts), offset_m };
      extra.scored_by = 'client';
    }
  } else if (p.error_class != null) {
    score = { error_class: p.error_class as ErrorClass, semantic_kind: p.semantic_kind ?? null, offset_m: p.distance_m ?? null };
    extra.scored_by = 'server';
  }
  const display: Display = {
    kind: 'live', error_class: score.error_class, semantic_kind: score.semantic_kind,
    target_part, target_name, displayed_part: landed,
    displayed_name: landed >= 0 ? parts.label(landed) : 'none', position: pos, true_position: p.true_position ?? null,
    offset_m: score.offset_m, confidence: p.confidence, candidates, source: p.source, p_not_visible: p.p_not_visible ?? null,
  };
  return { display, extra, confirm_required: liveConfirmRequired(technique, p, p.confirm_required), target_part, target_name };
}
