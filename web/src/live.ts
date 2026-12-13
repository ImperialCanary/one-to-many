// The "live" condition: anchors placed at run time by the transfer pipeline (POST /api/transfer)
// instead of by the injection harness. Frames come from the desktop simulation (the stand-in splat,
// rendered with a CPU depth map) or, on devices exposing WebXR raw camera access, from the camera.

import * as THREE from 'three';
import type { PartIndex } from './lib/partmap';
import type { Display, PlanBlock, PlanStep, Vec3 } from './lib/types';
import type { SplatMesh } from './render/splat';
import type { XRApp } from './xr/app';

export interface Frame {
  image: Blob;
  width: number;
  height: number;
  camera: { width: number; height: number; fx: number; fy: number; cx: number; cy: number; w2c: number[][]; name: string };
  depth: Float32Array | null; // row-major, top row first, metres along the optical axis (NaN = unknown)
}

interface LivePlacement {
  anchor_id: string;
  uv: [number, number] | null;
  xyz_object: Vec3 | null;
  confidence: number;
  source: string;
  landed_part?: number | null;
  error_class?: string;
  semantic_kind?: string | null;
  distance_m?: number | null;
  true_position?: Vec3;
  true_rank?: number | null;
  placement_iou?: number;
  placement_purity?: number | null;
  placement_coverage?: number | null;
  candidates: { prob: number; part?: number | null; xyz_object?: Vec3 | null; uv?: [number, number] | null }[];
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

export async function requestTransfer(frame: Frame, block: PlanBlock, objectToWorld: THREE.Matrix4): Promise<LivePlacement[]> {
  const fd = new FormData();
  fd.append('image', frame.image, 'frame.png');
  if (frame.depth) fd.append('depth', new Blob([frame.depth.buffer as ArrayBuffer]), 'depth.f32');
  fd.append('camera', JSON.stringify(frame.camera));
  fd.append('reference', block.reference_instance);
  fd.append('guidance', block.guidance);
  fd.append('target', block.target_instance);
  fd.append('object_to_world', JSON.stringify(Array.from(objectToWorld.elements)));
  const res = await fetch('/api/transfer', { method: 'POST', body: fd });
  if (!res.ok) throw new Error(`transfer: ${res.status} ${await res.text()}`);
  return (await res.json()).placements as LivePlacement[];
}

/** Lift a pixel onto the registered part map along the camera ray (when no depth was available). */
function uvToObject(uv: [number, number], cam: Frame['camera'], parts: PartIndex, worldToObject: THREE.Matrix4): Vec3 | null {
  const R = cam.w2c;
  const dc = new THREE.Vector3((uv[0] - cam.cx) / cam.fx, (uv[1] - cam.cy) / cam.fy, 1);
  const Rt = new THREE.Matrix3().set(R[0][0], R[1][0], R[2][0], R[0][1], R[1][1], R[2][1], R[0][2], R[1][2], R[2][2]);
  const t = new THREE.Vector3(R[0][3], R[1][3], R[2][3]);
  const origin = t.clone().applyMatrix3(Rt).multiplyScalar(-1).applyMatrix4(worldToObject);
  const dir = dc.applyMatrix3(Rt).transformDirection(worldToObject);
  const hit = parts.rayPart([origin.x, origin.y, origin.z], [dir.x, dir.y, dir.z], 0.015);
  return hit ? hit.point : null;
}

export function liveDisplay(step: PlanStep, placements: LivePlacement[], frame: Frame, parts: PartIndex,
  objectToWorld: THREE.Matrix4): { display: Display | null; extra: Record<string, unknown> } {
  const p = placements.find((x) => x.anchor_id === step.anchor_id);
  const w2o = objectToWorld.clone().invert();
  const pos = p ? p.xyz_object ?? (p.uv ? uvToObject(p.uv, frame.camera, parts, w2o) : null) : null;
  const extra = {
    live: true, source: p?.source ?? 'none', placement_iou: p?.placement_iou ?? null, true_rank: p?.true_rank ?? null,
    placement_purity: p?.placement_purity ?? null, placement_coverage: p?.placement_coverage ?? null,
  };
  if (!p || !pos) return { display: null, extra };
  const landed = p.landed_part ?? parts.nearestPart(pos, 0.02)?.part ?? -1;
  const candidates = p.candidates
    .map((c) => ({ c, xyz: c.xyz_object ?? (c.uv ? uvToObject(c.uv, frame.camera, parts, w2o) : null) }))
    .filter((x) => x.xyz)
    .map(({ c, xyz }) => {
      const part = c.part ?? parts.nearestPart(xyz!, 0.02)?.part ?? -1;
      return { part, name: part >= 0 ? parts.label(part) : '', prob: c.prob, position: xyz! };
    });
  const display: Display = {
    kind: 'live', error_class: (p.error_class as Display['error_class']) ?? 'correct', semantic_kind: p.semantic_kind ?? null,
    target_part: step.target_part, target_name: step.part_name, displayed_part: landed,
    displayed_name: landed >= 0 ? parts.label(landed) : 'none', position: pos, true_position: p.true_position ?? pos,
    offset_m: p.distance_m ?? 0, confidence: p.confidence, candidates,
  };
  return { display, extra };
}
