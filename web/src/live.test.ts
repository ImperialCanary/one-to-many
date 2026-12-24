import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as THREE from 'three';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { PartIndex } from './lib/partmap';
import type { PlanBlock, PlanStep, TransferPlacement, TransferResponse, Vec3, WebPartMap } from './lib/types';
import { LIFT_RADII_M, liveDisplay, rayToPart, requestTransfer, transferForm, type Frame } from './live';

const here = dirname(fileURLToPath(import.meta.url));
const fx = JSON.parse(readFileSync(join(here, 'lib', '__fixtures__', 'anchors.json'), 'utf8')) as {
  partmap: WebPartMap;
  anchors: { part: number; position: Vec3 }[];
};
const parts = new PartIndex(fx.partmap);
const onPart0 = fx.anchors[0].position; // a surface point of part 0
const onPart1 = fx.anchors[3].position; // a surface point of part 1
const alsoPart1 = fx.anchors[5].position;
const nowhere: Vec3 = [5, 5, 5];

// a camera 1 m in front of onPart0, looking down -z (OpenCV axes: x right, y down, z forward)
const camera: Frame['camera'] = {
  width: 64, height: 48, fx: 60, fy: 60, cx: 32, cy: 24, name: 'test',
  w2c: [[1, 0, 0, -onPart0[0]], [0, -1, 0, onPart0[1]], [0, 0, -1, onPart0[2] + 1], [0, 0, 0, 1]],
};
const frame: Frame = { image: new Blob(['png']), width: 64, height: 48, camera, depth: null };
const identity = new THREE.Matrix4();
const step: PlanStep = {
  index: 0, step_id: 's1', anchor_id: 'a1', text: 'Press the button.', part_name: 'p0', target_part: 0,
  display: null as unknown as PlanStep['display'], confirm_required: false, live: true,
};
const top = {
  n_segments: 12, n_inliers: 5, model: null, model_source: 'canonical', support: 5, chance_support: 1.2, fallback_hit_rate: 0.07,
  method: 'parts', frame: 'object', canonical: true, canonical_reason: 'both frames canonical',
  calibration: { file: null, pair_kind: 'different_model' },
} as const;
const respond = (...placements: TransferPlacement[]): TransferResponse => ({ ...top, placements });

/** A placement as the server of contract 4 sends it with a target: candidates in display order, scoring keys present. */
function placement(over: Partial<TransferPlacement> = {}): TransferPlacement {
  return {
    anchor_id: 'a1', ref_part: 3, region: 2, region_id: 7, uv: [32, 24], xyz: onPart0, xyz_object: onPart0, confidence: 0.83,
    source: 'match', p_not_visible: 0.04, model_source: 'canonical', confirm_required: false,
    candidates: [
      { region: 2, region_id: 7, prob: 0.83, uv: [32, 24], xyz: onPart0, xyz_object: onPart0, part: 0, placed: true },
      { region: 5, region_id: 9, prob: 0.1, uv: [50, 10], xyz: onPart1, xyz_object: onPart1, part: 1 },
    ],
    target_part: 0, landed_part: 0, error_class: 'correct', semantic_kind: null, geometric_kind: null, distance_m: 0.004,
    true_position: [onPart0[0], onPart0[1] + 0.004, onPart0[2]], truth_source: 'spot', placement_iou: 0.8, placement_purity: 0.9,
    placement_coverage: 0.85, true_rank: 1, ...over,
  };
}

/** The same step as a geometry fallback: no segment of its own, so every other candidate is another part's region. */
const fallback = (over: Partial<TransferPlacement> = {}) => placement({
  region: -1, region_id: null, confidence: 0.07, source: 'geometry', p_not_visible: 0.78, confirm_required: true,
  xyz: onPart0, xyz_object: onPart0, landed_part: 0,
  candidates: [
    { region: -1, region_id: null, prob: 0.07, uv: [32, 24], xyz: onPart0, xyz_object: onPart0, part: 0, placed: true },
    { region: 5, region_id: 9, prob: 0.4, uv: [50, 10], xyz: onPart1, xyz_object: onPart1, part: 1 },
  ], ...over,
});

describe('liveDisplay: the display of a live step from the transfer response', () => {
  it('shows a match at its position, with the placement as the first candidate', () => {
    const { display, extra, confirm_required } = liveDisplay(step, respond(placement()), frame, parts, identity, 'candidates');
    expect(display).toMatchObject({
      kind: 'live', error_class: 'correct', target_part: 0, target_name: 'p0', displayed_part: 0, displayed_name: 'part 0',
      position: onPart0, offset_m: 0.004, confidence: 0.83, source: 'match', p_not_visible: 0.04,
    });
    expect(display!.true_position).toEqual([onPart0[0], onPart0[1] + 0.004, onPart0[2]]);
    expect(display!.candidates).toEqual([
      { part: 0, name: 'part 0', prob: 0.83, position: onPart0, placed: true },
      { part: 1, name: 'part 1', prob: 0.1, position: onPart1 },
    ]);
    expect(confirm_required).toBe(false);
    expect(extra).toMatchObject({
      live: true, source: 'match', needs_confirmation: false, truth_source: 'spot', true_rank: 1, placement_iou: 0.8,
      method: 'parts', method_requested: null, frame: 'object', canonical: true, canonical_reason: 'both frames canonical',
      model_source: 'canonical', pair_kind: 'different_model',
    });
  });

  it('pins a fallback on the scored placement under every technique', () => {
    for (const technique of ['plain', 'confidence', 'candidates', 'reference', 'confirm'] as const) {
      const { display, confirm_required } = liveDisplay(step, respond(fallback()), frame, parts, identity, technique);
      // plain, confidence and reference draw at display.position; candidates and confirm at candidates[0]
      expect(display!.position).toEqual(onPart0);
      expect(display!.candidates[0]).toEqual({ part: 0, name: 'part 0', prob: 0.07, position: onPart0, placed: true });
      expect(display!.candidates.filter((c) => c.placed)).toHaveLength(1);
      expect(display!.confidence).toBe(0.07); // the fallback's hit rate, not P(part not visible)
      expect(display!.p_not_visible).toBe(0.78);
      expect(confirm_required).toBe(technique === 'confirm');
    }
  });

  it('puts the placement first for a server that lists a fallback\'s candidates in the matcher\'s order', () => {
    // the first server: no flags, a fallback has no entry of its own and carries P(not visible) as its confidence
    const old: TransferPlacement = {
      anchor_id: 'a1', uv: [32, 24], xyz_object: onPart0, confidence: 0.78, source: 'geometry',
      candidates: [{ prob: 0.78, uv: null, xyz_object: null }, { prob: 0.4, uv: [50, 10], xyz_object: onPart1 }],
    };
    const { display, extra, confirm_required } = liveDisplay(step, { placements: [old] }, frame, parts, identity, 'confirm');
    expect(display!.candidates).toEqual([
      { part: 0, name: 'part 0', prob: 0.78, position: onPart0, placed: true },
      { part: 1, name: 'part 1', prob: 0.4, position: onPart1 },
    ]);
    expect(display!.displayed_part).toBe(0); // looked up on the part map: the server scored nothing
    expect(confirm_required).toBe(true); // a guess asks whatever number it carries
    expect(extra).toMatchObject({ source: 'geometry', needs_confirmation: true, method: null, pair_kind: null });
    expect(extra).not.toHaveProperty('truth_source');
  });

  it('moves a match that got its second choice to the front (older server)', () => {
    const second = placement({ xyz_object: onPart1, landed_part: 1, confirm_required: undefined, confidence: 0.3, candidates: [
      { prob: 0.5, xyz_object: onPart0, part: 0 }, { prob: 0.3, xyz_object: onPart1, part: 1 }] });
    const { display, confirm_required } = liveDisplay(step, respond(second), frame, parts, identity, 'confirm');
    expect(display!.candidates.map((c) => [c.part, c.prob, !!c.placed])).toEqual([[1, 0.3, true], [0, 0.5, false]]);
    expect(display!.candidates[0].position).toEqual(display!.position);
    expect(confirm_required).toBe(true); // a match below the threshold
  });

  it('takes the server\'s confirm flag, and asks only under the confirm technique', () => {
    const sure = placement({ confirm_required: true });
    expect(liveDisplay(step, respond(sure), frame, parts, identity, 'confirm').confirm_required).toBe(true);
    expect(liveDisplay(step, respond(sure), frame, parts, identity, 'plain').confirm_required).toBe(false);
    expect(liveDisplay(step, respond(sure), frame, parts, identity, 'plain').extra.needs_confirmation).toBe(true);
    const waved = fallback({ confirm_required: false });
    expect(liveDisplay(step, respond(waved), frame, parts, identity, 'confirm').confirm_required).toBe(false);
    expect(liveDisplay(step, respond(placement()), frame, parts, identity).confirm_required).toBe(false);
  });

  it('shows a dense spot match like any other placement and logs its similarity', () => {
    const dense = fallback({ source: 'dense', confidence: 0.12, p_not_visible: null, similarity: 0.71, peak_share: 0.5, raw_confidence: 0.27,
      candidates: [{ region: -1, region_id: null, prob: 0.12, uv: [32, 24], xyz_object: onPart0, part: 0, placed: true },
        { region: -1, region_id: null, prob: 0.05, uv: [40, 30], xyz_object: alsoPart1, part: 1 }] });
    const res = { ...respond(dense), method: 'dense', model_source: null, canonical: false, canonical_reason: 'not used by method dense' } as TransferResponse;
    const { display, extra, confirm_required } = liveDisplay(step, res, frame, parts, identity, 'confirm', 'dense');
    expect(display).toMatchObject({ source: 'dense', confidence: 0.12, p_not_visible: null, position: onPart0 });
    expect(display!.candidates[0]).toMatchObject({ placed: true, position: onPart0, prob: 0.12 });
    expect(confirm_required).toBe(true);
    expect(extra).toMatchObject({ source: 'dense', method: 'dense', method_requested: 'dense', canonical: false,
      canonical_reason: 'not used by method dense', similarity: 0.71, peak_share: 0.5, raw_confidence: 0.27 });
  });

  it('has no display when nothing was placed, and still says what the pipeline did', () => {
    const none = placement({ source: 'none', uv: null, xyz: null, xyz_object: null, confidence: 0, p_not_visible: 0.91,
      confirm_required: false, candidates: [], landed_part: null, error_class: 'missing', distance_m: null, true_rank: null });
    const { display, extra, confirm_required } = liveDisplay(step, respond(none), frame, parts, identity, 'confirm');
    expect(display).toBeNull();
    expect(confirm_required).toBe(false);
    expect(extra).toMatchObject({ live: true, source: 'none', needs_confirmation: false, p_not_visible: 0.91, method: 'parts',
      pair_kind: 'different_model', truth_source: 'spot' });
  });

  it('has no display when the response holds nothing for the step', () => {
    const other = placement({ anchor_id: 'a2' });
    const { display, extra, confirm_required } = liveDisplay(step, respond(other), frame, parts, identity, 'confirm');
    expect(display).toBeNull();
    expect(confirm_required).toBe(false);
    expect(extra).toMatchObject({ source: 'none', needs_confirmation: false, method: 'parts' });
  });

  it('leaves out candidates without a position and names the part of the others', () => {
    const p = fallback({ candidates: [
      { region: -1, region_id: null, prob: 0.07, xyz_object: onPart0, part: 0, placed: true },
      { region: -1, region_id: null, prob: 0.5, uv: null, xyz: null, xyz_object: null }, // "not visible"
      { region: 4, region_id: 8, prob: 0.3, xyz_object: onPart1, part: null }, // the server found no part under it
      { region: 6, region_id: 3, prob: 0.1, xyz_object: nowhere, part: null },
    ] });
    const { display } = liveDisplay(step, respond(p), frame, parts, identity, 'candidates');
    expect(display!.candidates).toEqual([
      { part: 0, name: 'part 0', prob: 0.07, position: onPart0, placed: true },
      { part: 1, name: 'part 1', prob: 0.3, position: onPart1 },
      { part: -1, name: '', prob: 0.1, position: nowhere },
    ]);
  });

  it('reads the scoring: the error class, the distance, the true position and the part it landed on', () => {
    const wrong = placement({ xyz_object: onPart1, landed_part: 1, error_class: 'semantic', semantic_kind: 'adjacent', distance_m: 0.21,
      true_position: onPart0, true_rank: 2, candidates: [{ prob: 0.83, xyz_object: onPart1, part: 1, placed: true },
        { prob: 0.1, xyz_object: onPart0, part: 0 }] });
    const { display, extra } = liveDisplay(step, respond(wrong), frame, parts, identity);
    expect(display).toMatchObject({ error_class: 'semantic', semantic_kind: 'adjacent', displayed_part: 1, displayed_name: 'part 1',
      target_part: 0, offset_m: 0.21, true_position: onPart0, position: onPart1 });
    expect(extra.true_rank).toBe(2);
  });

  it('marks a step without truth as not scored instead of claiming a result', () => {
    // with a target but no counterpart of the step: every scoring key is null; the entry of the placement has its part
    const unscored = placement({ target_part: null, landed_part: null, error_class: null, distance_m: null, true_position: null,
      truth_source: null, true_rank: null, placement_iou: null, placement_purity: null, placement_coverage: null,
      xyz_object: onPart1, candidates: [{ prob: 0.83, xyz_object: onPart1, part: 1, placed: true }] });
    const { display, extra } = liveDisplay(step, respond(unscored), frame, parts, identity);
    expect(extra.truth_source).toBeNull();
    // no truth: no offset and no true position, rather than a made-up 0 at the placement itself
    expect(display).toMatchObject({ displayed_part: 1, offset_m: null, true_position: null });
    // the display keeps the class the analysis reads as "no error"; truth_source null is what says it was not scored
    expect(display!.error_class).toBe('correct');
  });

  it('shows, asks about and logs the part the server scored against, not the plan\'s', () => {
    // the plan's target is the target's part named like the lifted reference piece the anchor was authored on
    // ("body" for a power switch); the server scores against the marked spot, which lies on another part
    const planned: PlanStep = { ...step, target_part: 0, part_name: 'body' };
    const spot = placement({ target_part: 1, xyz_object: onPart1, landed_part: 1, true_position: onPart1, distance_m: 0,
      candidates: [{ prob: 0.83, xyz_object: onPart1, part: 1, placed: true }] });
    const out = liveDisplay(planned, respond(spot), frame, parts, identity, 'confirm');
    expect(out.target_part).toBe(1);
    expect(out.target_name).toBe('p1');
    expect(out.display).toMatchObject({ target_part: 1, target_name: 'p1', displayed_part: 1, error_class: 'correct' });
    expect(out.extra.target_name).toBe('p1');
    // also when nothing could be placed: the participant is then told to find that part
    const none = placement({ target_part: 1, source: 'none', uv: null, xyz: null, xyz_object: null, candidates: [], error_class: 'missing' });
    expect(liveDisplay(planned, respond(none), frame, parts, identity)).toMatchObject({ display: null, target_part: 1, target_name: 'p1' });
    // the plan's part stands only when the server named none: no truth for the step, an older server, no placement
    const unscored = placement({ target_part: null, error_class: null, truth_source: null });
    expect(liveDisplay(planned, respond(unscored), frame, parts, identity)).toMatchObject({ target_part: 0, target_name: 'body',
      display: { target_part: 0, target_name: 'body' }, extra: { target_name: 'body' } });
    const { target_part: _none, ...old } = placement();
    expect(liveDisplay(planned, respond(old), frame, parts, identity)).toMatchObject({ target_part: 0, target_name: 'body' });
    expect(liveDisplay(planned, respond(), frame, parts, identity)).toMatchObject({ display: null, target_part: 0, target_name: 'body' });
  });

  it('takes the server\'s placed flag over the positions and the order of the list', () => {
    // the flagged entry is second and does not lie at the placement: without the flag it would be listed as an
    // alternative and a third entry would be made for the placement
    const p = placement({ candidates: [{ prob: 0.5, xyz_object: onPart1, part: 1 }, { prob: 0.3, xyz_object: alsoPart1, part: 1, placed: true }] });
    expect(liveDisplay(step, respond(p), frame, parts, identity, 'candidates').display!.candidates).toEqual([
      { part: 0, name: 'part 0', prob: 0.3, position: onPart0, placed: true },
      { part: 1, name: 'part 1', prob: 0.5, position: onPart1 },
    ]);
  });

  it('takes the parts the server found under the placement and under each candidate', () => {
    // not scored (no truth), so landed_part is null: the placement's own entry says where it lies, and the part
    // map is asked only when the server said nothing. The server's lookup need not agree with the nearest part.
    const p = placement({ target_part: null, landed_part: null, error_class: null, truth_source: null, candidates: [
      { prob: 0.83, xyz_object: onPart0, part: 1, placed: true }, { prob: 0.1, xyz_object: onPart1, part: 0 },
      { prob: 0.05, xyz_object: alsoPart1 }] });
    const { display } = liveDisplay(step, respond(p), frame, parts, identity);
    expect(display).toMatchObject({ displayed_part: 1, displayed_name: 'part 1' });
    expect(display!.candidates.map((c) => c.part)).toEqual([1, 0, 1]);
    expect(liveDisplay(step, respond({ ...p, landed_part: 0 }), frame, parts, identity).display!.displayed_part).toBe(0);
  });

  it('says who scored the step', () => {
    expect(liveDisplay(step, respond(placement()), frame, parts, identity).extra.scored_by).toBe('server');
    const unscored = placement({ target_part: null, landed_part: null, error_class: null, distance_m: null, true_position: null, truth_source: null });
    expect(liveDisplay(step, respond(unscored), frame, parts, identity).extra.scored_by).toBeNull();
    const none = placement({ source: 'none', uv: null, xyz: null, xyz_object: null, candidates: [], error_class: 'missing' });
    expect(liveDisplay(step, respond(none), frame, parts, identity).extra.scored_by).toBeNull();
  });

  it('lifts a pixel onto the part map when the frame had no depth', () => {
    // the XR camera path: uv only. The pixel at the principal point looks straight at onPart0.
    const flat = placement({ xyz: null, xyz_object: null, landed_part: null, error_class: 'missing', distance_m: null,
      candidates: [{ prob: 0.83, uv: [32, 24], xyz: null, xyz_object: null, placed: true }, { prob: 0.1, uv: [5000, 5000], xyz_object: null }] });
    const { display } = liveDisplay(step, respond(flat), frame, parts, identity, 'candidates');
    expect(display).not.toBeNull();
    expect(display!.displayed_part).toBe(0);
    expect(Math.hypot(display!.position[0] - onPart0[0], display!.position[1] - onPart0[1])).toBeLessThan(0.015);
    expect(display!.candidates).toHaveLength(1); // the second pixel's ray misses the object
    expect(display!.candidates[0]).toMatchObject({ placed: true, part: 0, position: display!.position });
    // a registered object that is not at the origin: the same camera, the object moved 5 m away, sees nothing
    const moved = new THREE.Matrix4().makeTranslation(5, 0, 0);
    expect(liveDisplay(step, respond(flat), frame, parts, moved).display).toBeNull();
    // the camera moved along with the object sees the same point, and the display is in the object's frame
    const w2c = camera.w2c.map((r) => [...r]);
    w2c[0][3] -= 5;
    const there = liveDisplay(step, respond(flat), { ...frame, camera: { ...camera, w2c } }, parts, moved, 'candidates').display;
    expect(there).not.toBeNull();
    expect(there!.displayed_part).toBe(0);
    there!.position.forEach((x, i) => expect(x).toBeCloseTo(display!.position[i], 9));
  });

  it('lifts a pixel onto the part it shows, not onto a part in front of it a centimetre off the ray', () => {
    // samples 3 mm apart, as in an exported part map: a back plate around the ray at z 0, and a front plate at
    // z 0.3 whose edge is 1 cm off the ray, so the ray passes it and meets the back plate
    const grid = (x0: number, x1: number, z: number): Vec3[] => {
      const out: Vec3[] = [];
      for (let x = x0; x <= x1 + 1e-9; x += 0.003) for (let y = -0.06; y <= 0.06 + 1e-9; y += 0.003) out.push([x, y, z]);
      return out;
    };
    const back = grid(-0.06, 0.06, 0);
    const front = grid(0.01, 0.1, 0.3);
    const part = (id: number, name: string, pts: Vec3[]) => ({
      id, name, concept: name, label: name, n: pts.length, centroid: pts[0], box_center: pts[0], box_half: [0.05, 0.05, 0.01] as Vec3,
      obb_center: pts[0], obb_axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] as [Vec3, Vec3, Vec3], obb_half: [0.05, 0.05, 0.01] as Vec3,
      color: [1, 1, 1] as Vec3 });
    const plates = new PartIndex({ format: 'cw-partmap-web', version: 1, parts: [part(0, 'back', back), part(1, 'front', front)],
      edges: [], points: { 0: back, 1: front }, bounds: { min: [-0.06, -0.06, 0], max: [0.1, 0.06, 0.3] },
      object_frame: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] });
    // a camera 1 m above the origin looking down -z; the principal point's pixel shows the back plate at the origin
    const cam: Frame['camera'] = { ...camera, w2c: [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 1], [0, 0, 0, 1]] };
    const truth: Vec3 = [0, 0, 0];
    const flat = placement({ xyz: null, xyz_object: null, landed_part: null, error_class: 'missing', distance_m: null, true_rank: null,
      target_part: 0, true_position: truth, candidates: [{ prob: 0.83, uv: [32, 24], xyz: null, xyz_object: null, part: null, placed: true }] });
    const { display, extra } = liveDisplay(step, respond(flat), { ...frame, camera: cam }, plates, identity);
    expect(display).toMatchObject({ displayed_part: 0, error_class: 'correct' });
    expect(display!.offset_m).toBeLessThan(0.004);
    expect(extra.scored_by).toBe('client');
    // where the narrow cylinder holds no sample (a hole in the back plate), the lift still finds the nearest surface
    const holed = new PartIndex({ ...plates.web, points: { 0: back.filter((q) => Math.hypot(q[0], q[1]) > 0.006), 1: front } });
    const bridged = liveDisplay(step, respond(flat), { ...frame, camera: cam }, holed, identity).display;
    expect(bridged).toMatchObject({ displayed_part: 0 });
    expect(bridged!.offset_m).toBeLessThan(0.008);
  });

  it('lifts a pixel onto a sparse part in front, not through it onto a dense part behind', () => {
    // An export from before 2026-12-22: 400 samples on a large part (here 1 cm apart) and dense samples on a
    // button (2 mm apart) 2 cm behind it. The pixel shows the large part between four of its samples, 7 mm
    // from each: a 4 mm cylinder would pass through it and land on the button, which cannot be seen from here.
    const grid = (z: number, step: number, half: number): Vec3[] => {
      const out: Vec3[] = [];
      for (let i = -Math.round(half / step); i <= Math.round(half / step); i++) {
        for (let j = -Math.round(half / step); j <= Math.round(half / step); j++) out.push([i * step, j * step, z]);
      }
      return out;
    };
    const body = grid(0.3, 0.01, 0.05);
    const button = grid(0.32, 0.002, 0.02);
    const part = (id: number, name: string, pts: Vec3[]) => ({
      id, name, concept: name, label: name, n: pts.length, centroid: pts[0], box_center: pts[0], box_half: [0.05, 0.05, 0.001] as Vec3,
      obb_center: pts[0], obb_axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] as [Vec3, Vec3, Vec3], obb_half: [0.05, 0.05, 0.001] as Vec3,
      color: [1, 1, 1] as Vec3 });
    const sparse = new PartIndex({ format: 'cw-partmap-web', version: 1, parts: [part(0, 'body', body), part(1, 'button', button)],
      edges: [], points: { 0: body, 1: button }, bounds: { min: [-0.05, -0.05, 0.3], max: [0.05, 0.05, 0.32] },
      object_frame: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] });
    expect(sparse.spacing(0)).toBeCloseTo(0.01, 6);
    // a camera at the origin looking down +z (OpenCV axes): the pixel of the body point [5 mm, 5 mm, 0.3]
    const cam: Frame['camera'] = { width: 640, height: 480, fx: 500, fy: 500, cx: 320, cy: 240, name: 't',
      w2c: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] };
    const seen: Vec3 = [0.005, 0.005, 0.3];
    const uv: [number, number] = [cam.fx * seen[0] / seen[2] + cam.cx, cam.fy * seen[1] / seen[2] + cam.cy];
    // the step's spot is on the button behind: a placement shown on the body in front is not correct
    const flat = placement({ uv, xyz: null, xyz_object: null, landed_part: null, error_class: 'missing', distance_m: null, true_rank: null,
      target_part: 1, true_position: [0.005, 0.005, 0.32], candidates: [{ prob: 0.83, uv, xyz: null, xyz_object: null, part: null, placed: true }] });
    const { display, extra } = liveDisplay({ ...step, target_part: 1, part_name: 'button' }, respond(flat), { ...frame, camera: cam }, sparse, identity);
    expect(display).toMatchObject({ displayed_part: 0, displayed_name: 'body', target_part: 1 });
    expect(display!.position[2]).toBeCloseTo(0.3, 6);
    expect(display!.error_class).not.toBe('correct');
    expect(extra.scored_by).toBe('client');
  });

  it('keeps the first cylinder of a part with samples 2 cm apart within the widest radius', () => {
    // A part with samples 22 mm apart (its spacing reads as one grid cell, 2 cm) 1 cm in front of a dense plate.
    // The ray passes 17 mm from the part's nearest sample: a first cylinder as wide as the part's spacing would
    // take that sample, the clamp at the widest radius (15 mm) lets the ray through to the plate it does meet.
    const sparse: Vec3[] = [];
    for (let i = 0; i < 5; i++) for (let j = -1; j <= 1; j++) sparse.push([0.017 + 0.022 * i, 0.022 * j, 0.29]);
    const plate: Vec3[] = [];
    for (let i = -5; i <= 5; i++) for (let j = -5; j <= 5; j++) plate.push([0.002 * i, 0.002 * j, 0.3]);
    const part = (id: number, name: string, pts: Vec3[]) => ({
      id, name, concept: name, label: name, n: pts.length, centroid: pts[0], box_center: pts[0], box_half: [0.05, 0.05, 0.001] as Vec3,
      obb_center: pts[0], obb_axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] as [Vec3, Vec3, Vec3], obb_half: [0.05, 0.05, 0.001] as Vec3,
      color: [1, 1, 1] as Vec3 });
    const idx = new PartIndex({ format: 'cw-partmap-web', version: 1, parts: [part(0, 'plate', plate), part(1, 'rail', sparse)],
      edges: [], points: { 0: plate, 1: sparse }, bounds: { min: [-0.01, -0.022, 0.29], max: [0.105, 0.022, 0.3] },
      object_frame: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] });
    expect(idx.spacing(1)).toBeCloseTo(0.02, 6);
    expect(LIFT_RADII_M[LIFT_RADII_M.length - 1]).toBeLessThan(0.017);
    expect(idx.rayPart([0, 0, 0], [0, 0, 1], (pid) => (pid === 1 ? idx.spacing(1) : 0.004))?.part).toBe(1); // no clamp
    const hit = idx.liftRay([0, 0, 0], [0, 0, 1]);
    expect(hit?.part).toBe(0);
    expect(hit!.point[2]).toBeCloseTo(0.3, 6);
    // the pixel lift of a placement takes the same way
    const cam: Frame['camera'] = { width: 640, height: 480, fx: 500, fy: 500, cx: 320, cy: 240, name: 't',
      w2c: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] };
    const flat = placement({ uv: [320, 240], xyz: null, xyz_object: null, landed_part: null, error_class: 'missing', distance_m: null,
      true_rank: null, target_part: 0, true_position: [0, 0, 0.3], candidates: [] });
    const { display } = liveDisplay(step, respond(flat), { ...frame, camera: cam }, idx, identity);
    expect(display).toMatchObject({ displayed_part: 0, error_class: 'correct' });
  });

  it('finds the part a gaze or pointer ray points at as the lift does, not the front-most part within 2 cm', () => {
    // a knob (samples 2 mm apart) under the ray, and the edge of a panel 3 cm nearer the eye and 12 mm off the
    // ray: the front-most sample within 2 cm of the ray is the panel's, which the ray does not touch
    const grid = (x0: number, x1: number, y0: number, y1: number, z: number, s: number): Vec3[] => {
      const out: Vec3[] = [];
      for (let x = x0; x <= x1 + 1e-9; x += s) for (let y = y0; y <= y1 + 1e-9; y += s) out.push([x, y, z]);
      return out;
    };
    const knob = grid(-0.01, 0.01, -0.01, 0.01, 0.5, 0.002);
    const panel = grid(0.012, 0.06, -0.03, 0.03, 0.47, 0.003);
    const part = (id: number, name: string, pts: Vec3[]) => ({
      id, name, concept: name, label: name, n: pts.length, centroid: pts[0], box_center: pts[0], box_half: [0.03, 0.03, 0.001] as Vec3,
      obb_center: pts[0], obb_axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] as [Vec3, Vec3, Vec3], obb_half: [0.03, 0.03, 0.001] as Vec3,
      color: [1, 1, 1] as Vec3 });
    const idx = new PartIndex({ format: 'cw-partmap-web', version: 1, parts: [part(0, 'knob', knob), part(1, 'panel', panel)],
      edges: [], points: { 0: knob, 1: panel }, bounds: { min: [-0.01, -0.03, 0.47], max: [0.06, 0.03, 0.5] },
      object_frame: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] });
    // the object stands turned and moved in the world
    const objectToWorld = new THREE.Matrix4().makeRotationY(0.7).setPosition(0.2, 1.0, -0.3);
    const worldRay = (o: Vec3) => new THREE.Ray(new THREE.Vector3(...o).applyMatrix4(objectToWorld),
      new THREE.Vector3(0, 0, 1).transformDirection(objectToWorld));
    expect(idx.rayPart([0, 0, 0], [0, 0, 1], 0.02)?.part).toBe(1); // the rule the gaze AOI used before
    expect(rayToPart(idx, worldRay([0, 0, 0]), objectToWorld)).toBe(0);
    // a ray 1 cm past the knob's edge still finds it (the lift widens to bridge holes); one far off finds nothing
    expect(rayToPart(idx, worldRay([-0.02, 0, 0]), objectToWorld)).toBe(0);
    expect(rayToPart(idx, worldRay([-0.1, 0, 0]), objectToWorld)).toBeNull();
  });

  it('gives no offset for a placement the server scored without a distance', () => {
    // the server always sends its distance when it scores; should one ever come without, it is not a perfect 0
    const { display, extra } = liveDisplay(step, respond(placement({ error_class: 'geometric', distance_m: null })), frame, parts, identity);
    expect(display).toMatchObject({ error_class: 'geometric', offset_m: null });
    expect(extra.scored_by).toBe('server');
  });

  it('scores a placement it lifted itself, which the server could only call missing', () => {
    // without depth the server has no 3D position: error class 'missing', no distance, no landed part
    const truth: Vec3 = [onPart0[0], onPart0[1] + 0.004, onPart0[2]];
    const flat = placement({ xyz: null, xyz_object: null, landed_part: null, error_class: 'missing', distance_m: null, true_rank: null,
      true_position: truth, candidates: [{ prob: 0.83, uv: [32, 24], xyz: null, xyz_object: null, part: null, placed: true }] });
    const { display, extra } = liveDisplay(step, respond(flat), frame, parts, identity);
    const offset = Math.hypot(...display!.position.map((x, i) => x - truth[i]));
    expect(display!.offset_m).toBeCloseTo(offset, 12);
    expect(display!.error_class).toBe(offset <= 0.03 ? 'correct' : 'geometric'); // on the target part
    expect(display!.true_position).toEqual(truth);
    expect(extra).toMatchObject({ scored_by: 'client', truth_source: 'spot' });
    // the same pixel for a step whose spot is on the other part (same concept): a repeated-part error
    const other = liveDisplay(step, respond({ ...flat, target_part: 1, true_position: onPart1 }), frame, parts, identity);
    expect(other.display).toMatchObject({ error_class: 'semantic', semantic_kind: 'repeated', displayed_part: 0, target_part: 1 });
    expect(other.display!.offset_m).toBeCloseTo(Math.hypot(...other.display!.position.map((x, i) => x - onPart1[i])), 12);
    expect(other.extra.scored_by).toBe('client');
    // a server that scored is never second-guessed, and a step without truth stays unscored
    const scored = liveDisplay(step, respond(placement({ error_class: 'gross', distance_m: 0.004 })), frame, parts, identity);
    expect(scored.display).toMatchObject({ error_class: 'gross', offset_m: 0.004 });
    const blind = liveDisplay(step, respond({ ...flat, target_part: null, true_position: null, truth_source: null, error_class: null }), frame, parts, identity);
    expect(blind.display).toMatchObject({ error_class: 'correct', offset_m: null, true_position: null });
    expect(blind.extra.scored_by).toBeNull();
  });
});

describe('the transfer request', () => {
  const block = { reference_instance: 'espresso/ref', guidance: 'espresso-shot', target_instance: 'espresso/t1' } as PlanBlock;
  const o2w = new THREE.Matrix4().makeTranslation(1, 2, 3);
  afterEach(() => vi.unstubAllGlobals());

  it('sends the frame, the pair and the pose, and no method unless one is asked for', () => {
    const fd = transferForm(frame, block, o2w);
    expect(fd.get('reference')).toBe('espresso/ref');
    expect(fd.get('guidance')).toBe('espresso-shot');
    expect(fd.get('target')).toBe('espresso/t1');
    expect(JSON.parse(fd.get('camera') as string)).toEqual(camera);
    expect(JSON.parse(fd.get('object_to_world') as string)).toEqual([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 2, 3, 1]); // column-major
    expect(fd.get('image')).toBeInstanceOf(Blob);
    expect(fd.has('depth')).toBe(false);
    expect(fd.has('method')).toBe(false); // the server's default applies
    expect(transferForm(frame, block, o2w, null).has('method')).toBe(false);
    expect(transferForm(frame, block, o2w, 'hybrid').get('method')).toBe('hybrid');
    const withDepth = transferForm({ ...frame, depth: new Float32Array(64 * 48) }, block, o2w);
    expect((withDepth.get('depth') as Blob).size).toBe(64 * 48 * 4);
  });

  it('returns the whole response', async () => {
    const body = respond(placement());
    const fetchMock = vi.fn(async (_url: string, _init: { method: string; body: FormData }) => new Response(JSON.stringify(body), { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);
    const res = await requestTransfer(frame, block, o2w, 'dense');
    expect(res).toEqual(body);
    expect(res.method).toBe('parts');
    expect(res.calibration?.pair_kind).toBe('different_model');
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/transfer');
    expect(init.method).toBe('POST');
    expect(init.body.get('method')).toBe('dense');
    await requestTransfer(frame, block, o2w);
    expect(fetchMock.mock.calls[1][1].body.has('method')).toBe(false);
  });

  it('fails with the server\'s message, and on a response without placements', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('{"detail":"unknown transfer method \'magic\'"}', { status: 400 })));
    await expect(requestTransfer(frame, block, o2w, 'magic')).rejects.toThrow(/transfer: 400 .*unknown transfer method/);
    vi.stubGlobal('fetch', vi.fn(async () => new Response('{"message":"API running"}', { status: 200 })));
    await expect(requestTransfer(frame, block, o2w)).rejects.toThrow(/no placements/);
  });
});
