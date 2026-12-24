import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import * as THREE from 'three';
import { displaySamples, HIGHLIGHT_MAX_POINTS, PartOverlay } from '../render/overlay';
import { sortIndices } from '../render/sortWorker';
import { parseCwsplat } from '../render/splat';
import { confidenceStyle, hedged } from './confidence';
import { fitRigid, mat3MulVec, quatToMat3, symEig4, toMatrix4Array } from './math';
import { PartIndex } from './partmap';
import { candidateHighlights, classifyPlacement, CORRECT_M, displayCandidates, liveConfirmRequired, liveInfo, liveSummary, LOOKUP_M,
  needsConfirmation, placementKind, targetLabel, transferMethod } from './placement';
import { Telemetry, type Sink } from './telemetry';
import type { Candidate, TelemetryEvent, TransferPlacement, TransferResponse, Vec3, WebPart, WebPartMap } from './types';

const here = dirname(fileURLToPath(import.meta.url));
const fixture = (name: string) => join(here, '__fixtures__', name);

describe('math', () => {
  it('symEig4 diagonalises a symmetric matrix', () => {
    const A = [
      [4, 1, 0.5, 0],
      [1, 3, 0, 0.2],
      [0.5, 0, 2, 0.1],
      [0, 0.2, 0.1, 1],
    ];
    const { values, vectors } = symEig4(A);
    for (let k = 0; k < 4; k++) {
      const v = [0, 1, 2, 3].map((i) => vectors[i][k]);
      const Av = A.map((row) => row.reduce((s, a, j) => s + a * v[j], 0));
      Av.forEach((x, i) => expect(x).toBeCloseTo(values[k] * v[i], 9));
    }
  });

  it('fitRigid recovers a known rotation and translation', () => {
    const R = quatToMat3(0.9, 0.1, -0.3, 0.2);
    const t: Vec3 = [0.4, 1.1, -0.7];
    const src: Vec3[] = [
      [0, 0, 0],
      [0.5, 0, 0],
      [0, 0.3, 0.1],
      [0.2, 0.4, 0.6],
      [-0.3, 0.1, 0.2],
    ];
    const dst = src.map((p) => {
      const q = mat3MulVec(R, p);
      return [q[0] + t[0], q[1] + t[1], q[2] + t[2]] as Vec3;
    });
    const fit = fitRigid(src, dst);
    expect(fit.rms).toBeLessThan(1e-9);
    fit.R.forEach((x, i) => expect(x).toBeCloseTo(R[i], 9));
    fit.t.forEach((x, i) => expect(x).toBeCloseTo(t[i], 9));
    const m = toMatrix4Array(fit.R, fit.t);
    expect(m[12]).toBeCloseTo(t[0], 9);
    expect(m[15]).toBe(1);
  });

  it('fitRigid needs three points', () => {
    expect(() => fitRigid([[0, 0, 0]], [[1, 1, 1]])).toThrow();
  });
});

describe('cwsplat format (written by Python)', () => {
  it('parses positions, covariance, opacity and parts', () => {
    const buf = readFileSync(fixture('tiny.cwsplat'));
    const exp = JSON.parse(readFileSync(fixture('tiny.expected.json'), 'utf8'));
    const d = parseCwsplat(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
    expect(d.count).toBe(exp.count);
    for (let i = 0; i < d.count; i++) {
      for (let k = 0; k < 3; k++) expect(d.positions[3 * i + k]).toBeCloseTo(exp.positions[i][k], 6);
      expect(d.cov[6 * i]).toBeCloseTo(exp.cov_xx[i], 6);
      expect(d.cov[6 * i + 4]).toBeCloseTo(exp.cov_yz[i], 6);
      expect(d.colors[4 * i + 3]).toBe(exp.alpha[i]);
      expect(d.parts[i]).toBe(exp.parts[i]);
    }
    expect(d.meta.fixture).toBe(true);
  });
});

describe('PartIndex (same anchor convention as Python)', () => {
  const fx = JSON.parse(readFileSync(fixture('anchors.json'), 'utf8')) as {
    partmap: WebPartMap;
    anchors: { part: number; offset: Vec3; position: Vec3; offset_back: Vec3 }[];
  };
  const idx = new PartIndex(fx.partmap);

  it('maps offsets to the same snapped points', () => {
    for (const a of fx.anchors) {
      const p = idx.offsetToPoint(a.part, a.offset);
      p.forEach((x, k) => expect(x).toBeCloseTo(a.position[k], 5));
      const back = idx.pointToOffset(a.part, a.position);
      back.forEach((x, k) => expect(x).toBeCloseTo(a.offset_back[k], 5));
    }
  });

  it('finds the nearest part and ray hits', () => {
    const a = fx.anchors[0];
    expect(idx.nearestPart(a.position, 0.01)?.part).toBe(a.part);
    expect(idx.nearestPart([5, 5, 5], 0.05)).toBeNull();
    const target = a.position;
    const origin: Vec3 = [target[0], target[1], target[2] + 1];
    const hit = idx.rayPart(origin, [0, 0, -1], 0.02);
    expect(hit?.part).toBe(a.part);
  });

  it('looks samples up through its grid exactly as a scan over every sample would', () => {
    // three parts of random samples, two of them overlapping, spread over more than a grid cell
    let seed = 7;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const cloud = (c: Vec3, half: number, n: number): Vec3[] =>
      Array.from({ length: n }, () => c.map((x) => +(x + (rnd() * 2 - 1) * half).toFixed(4)) as Vec3);
    const pts = [cloud([0, 0, 0], 0.08, 900), cloud([0.05, 0, 0.02], 0.03, 300), cloud([-0.2, 0.1, 0], 0.01, 40)];
    pts[1].push(pts[0][5]); // a sample shared by two parts: the first part keeps it
    const part = (id: number): WebPart => ({ ...fx.partmap.parts[0], id, name: `q${id}` });
    const map: WebPartMap = { ...fx.partmap, parts: [part(0), part(1), part(2)], aliases: {}, edges: [],
      points: { 0: pts[0], 1: pts[1], 2: pts[2] } };
    const grid = new PartIndex(map);
    const all = pts.flatMap((l, id) => l.map((q) => ({ id, q })));
    const scanNear = (q: Vec3, r: number) => {
      let best: { part: number; dist: number } | null = null;
      for (const s of all) {
        const d = Math.hypot(s.q[0] - q[0], s.q[1] - q[1], s.q[2] - q[2]);
        if (d < r && (!best || d < best.dist)) best = { part: s.id, dist: d };
      }
      return best;
    };
    const scanRay = (o: Vec3, d: Vec3, r: (id: number) => number) => {
      let best: { part: number; t: number } | null = null;
      for (const s of all) {
        const v: Vec3 = [s.q[0] - o[0], s.q[1] - o[1], s.q[2] - o[2]];
        const t = v[0] * d[0] + v[1] * d[1] + v[2] * d[2];
        if (t > 0 && v[0] ** 2 + v[1] ** 2 + v[2] ** 2 - t * t < r(s.id) ** 2 && (!best || t < best.t)) best = { part: s.id, t };
      }
      return best;
    };
    for (let k = 0; k < 300; k++) {
      const q: Vec3 = [rnd() * 0.4 - 0.25, rnd() * 0.3 - 0.1, rnd() * 0.2 - 0.1];
      const r = [0.003, 0.015, 0.05, 1][k % 4];
      const want = scanNear(q, r);
      const got = grid.nearestPart(q, r);
      expect(got?.part).toBe(want?.part);
      if (want) expect(got!.dist).toBeCloseTo(want.dist, 6);
      const o: Vec3 = [rnd() - 0.5, rnd() - 0.5, 0.6];
      const aim: Vec3 = [rnd() * 0.3 - 0.2, rnd() * 0.2 - 0.1, rnd() * 0.1 - 0.05];
      const n = Math.hypot(aim[0] - o[0], aim[1] - o[1], aim[2] - o[2]);
      const d: Vec3 = [(aim[0] - o[0]) / n, (aim[1] - o[1]) / n, (aim[2] - o[2]) / n];
      const radius = (id: number) => [0.004, 0.012, 0.02][id];
      for (const rr of [0.004, radius]) {
        const w = scanRay(o, d, typeof rr === 'number' ? () => rr : rr);
        const h = grid.rayPart(o, d, rr);
        expect(h?.part).toBe(w?.part);
        if (w) expect(h!.t).toBeCloseTo(w.t, 6);
      }
    }
    expect(grid.points(1)).toHaveLength(3 * 301);
    expect(grid.nearestPart(pts[0][5], 1e-6)?.part).toBe(0);
  });

  it('measures how far apart the samples of each part lie', () => {
    const row = (n: number, step: number, y: number): Vec3[] => Array.from({ length: n }, (_, i) => [i * step, y, 0] as Vec3);
    const part = (id: number): WebPart => ({ ...fx.partmap.parts[0], id, name: `r${id}` });
    const map: WebPartMap = { ...fx.partmap, parts: [part(0), part(1), part(2)], aliases: {}, edges: [],
      points: { 0: row(50, 0.006, 0), 1: row(50, 0.001, 0.003), 2: row(1, 0, 0.5) } };
    const ix = new PartIndex(map);
    expect(ix.spacing(0)).toBeCloseTo(0.006, 6); // not the 3 mm to the other part's row beside it
    expect(ix.spacing(1)).toBeCloseTo(0.001, 6);
    expect(ix.spacing(2)).toBe(0);
    expect(new PartIndex({ ...map, points: {} }).rayPart([0, 0, 1], [0, 0, -1], 0.01)).toBeNull();
  });

  it('resolves merge aliases and adjacency', () => {
    expect(idx.adjacent(0, 1)).toBe(true);
    const merged = new PartIndex({ ...fx.partmap, aliases: { '1': 0 } });
    expect(merged.resolve(1)).toBe(0);
    expect(merged.parts.map((p) => p.id)).toEqual([0]);
    expect(merged.adjacent(0, 1)).toBe(false);
  });

  it('places labels above and away from the object', () => {
    const a = fx.anchors[0].position;
    const l = idx.labelPosition(a, 0.1);
    expect(l[1]).toBeGreaterThan(a[1]);
    expect(Math.hypot(l[0] - a[0], l[1] - a[1], l[2] - a[2])).toBeCloseTo(0.1, 6);
  });
});

describe('part highlights', () => {
  // a body with an export's dense samples (one per 4 mm voxel) and a button with a few dozen
  const body: Vec3[] = [];
  for (let i = 0; i < 50; i++) for (let j = 0; j < 40; j++) body.push([0.004 * i, 0.004 * j, 0]);
  const button: Vec3[] = Array.from({ length: 150 }, (_, i) => [0.1 + 0.0002 * (i % 15), 0.05 + 0.0002 * Math.floor(i / 15), 0.01] as Vec3);
  const part = (id: number, name: string, pts: Vec3[]): WebPart => ({
    id, name, concept: name, label: name, n: pts.length, centroid: pts[0], box_center: pts[0], box_half: [0.1, 0.08, 0.01],
    obb_center: pts[0], obb_axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], obb_half: [0.1, 0.08, 0.01], color: [1, 1, 1] });
  const parts = new PartIndex({ format: 'cw-partmap-web', version: 1, parts: [part(0, 'body', body), part(1, 'button', button)],
    edges: [], points: { 0: body, 1: button }, bounds: { min: [0, 0, 0], max: [0.2, 0.16, 0.01] },
    object_frame: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] });
  const drawn = (o: PartOverlay) => o.children.filter((c) => c instanceof THREE.Points)
    .map((c) => (c as THREE.Points).geometry.getAttribute('position').array as Float32Array);

  it('draw at most HIGHLIGHT_MAX_POINTS samples of a large part, spread through it, and every sample of a small one', () => {
    const o = new PartOverlay(parts);
    o.highlight(0, { color: 0xffffff, opacity: 0.5, box: true });
    o.highlight(1, { color: 0xffffff, opacity: 0.5 });
    const [b, k] = drawn(o);
    expect(b.length / 3).toBe(HIGHLIGHT_MAX_POINTS);
    expect(Array.from(k)).toEqual(Array.from(parts.points(1)));
    // every drawn point is a sample of the body, and they reach across it, not only its first rows
    const keys = new Set(body.map((q) => q.map((x) => Math.fround(x)).join()));
    for (let i = 0; i < b.length; i += 3) expect(keys.has([b[i], b[i + 1], b[i + 2]].join())).toBe(true);
    const xs = Array.from(b).filter((_, i) => i % 3 === 0);
    expect(Math.max(...xs) - Math.min(...xs)).toBeGreaterThan(0.18);
    // the same samples every time, and the part map's own samples are left as they were
    expect(Array.from(displaySamples(parts.points(0)))).toEqual(Array.from(b));
    expect(parts.points(0).length).toBe(3 * body.length);
    o.clearHighlights();
    expect(o.children).toHaveLength(0);
  });
});

describe('confidence styling', () => {
  it('maps confidence to levels', () => {
    expect(confidenceStyle(0.9).level).toBe('high');
    expect(confidenceStyle(0.6).level).toBe('medium');
    expect(confidenceStyle(0.2).level).toBe('low');
    expect(confidenceStyle(0.2).opacity).toBeLessThan(confidenceStyle(0.9).opacity);
  });
  it('hedges the wording', () => {
    expect(hedged('Open the clamp.', confidenceStyle(0.95))).toBe('Open the clamp.');
    expect(hedged('Open the clamp.', confidenceStyle(0.6))).toBe('Likely: open the clamp');
    expect(hedged('Open the clamp.', confidenceStyle(0.3))).toBe('Possibly: open the clamp?');
  });
});

describe('telemetry', () => {
  it('batches, retries failed posts and rate-limits poses', async () => {
    const sent: TelemetryEvent[][] = [];
    let fail = true;
    const sink: Sink = {
      post: async (ev) => {
        if (fail) {
          fail = false;
          throw new Error('offline');
        }
        sent.push(ev);
      },
    };
    let now = 1000;
    const tel = new Telemetry(sink, 'test', 10, 0, () => now);
    tel.log('step_start', { step: 0 });
    tel.pose([0, 0, 0, 0, 0, 0, 1]);
    now += 20;
    tel.pose([0, 0, 0, 0, 0, 0, 1]); // dropped: within 100 ms
    now += 200;
    tel.pose([0, 0, 0, 0, 0, 0, 1]);
    await tel.flush(); // fails, events stay queued
    expect(tel.pending()).toBe(3);
    await tel.flush();
    expect(tel.pending()).toBe(0);
    expect(sent[0].map((e) => e.type)).toEqual(['step_start', 'pose', 'pose']);
    expect(sent[0][0]).toMatchObject({ t: 1000, src: 'test', step: 0 });
  });
});

describe('splat depth sort', () => {
  it('orders splats back to front for the view', () => {
    // camera at the origin looking down -z (identity view): z = -5 is farther than z = -1
    const pos = new Float32Array([0, 0, -1, 0, 0, -5, 0, 0, -3]);
    const view = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    expect(Array.from(sortIndices(pos, 3, view))).toEqual([1, 2, 0]);
  });
});

describe('live placement display', () => {
  const others: Candidate[] = [
    { part: 4, name: 'knob', prob: 0.4, position: [0.1, 0.2, 0] },
    { part: 7, name: 'tray', prob: 0.2, position: [0, 0.05, 0.1] },
  ];
  const placed = { part: 2, name: 'button', confidence: 0.07, position: [0, 0.3, 0.05] as Vec3 };
  const first = { part: 2, name: 'button', prob: 0.07, position: placed.position, placed: true };

  it('pins a fallback on its scored placement, not on another part\'s region', () => {
    const c = displayCandidates(placed, others);
    expect(c).toEqual([first, ...others]);
  });

  it('flags a match whose first candidate already is the placement, and keeps the order', () => {
    const matched = { part: 4, name: 'knob', confidence: 0.4, position: [0.1, 0.2, 0.0004] as Vec3 };
    const c = displayCandidates(matched, others);
    expect(c).toEqual([{ part: 4, name: 'knob', prob: 0.4, position: matched.position, placed: true }, others[1]]);
    expect(c.filter((x) => x.placed)).toHaveLength(1);
  });

  it('keeps a placement the server already flagged, and moves it to the front', () => {
    const flagged: Candidate[] = [others[0], { ...first }];
    expect(displayCandidates(placed, flagged)).toEqual([first, others[0]]);
    // already in the server's display order: nothing moves, nothing is added
    expect(displayCandidates(placed, [{ ...first }, ...others])).toEqual([first, ...others]);
  });

  it('trusts the server\'s flag over the positions, and puts entry 0 on the placement', () => {
    // the flagged entry is a few millimetres off (lifted along another ray): it is still the placement's entry
    const off: Candidate[] = [others[0], { part: 9, name: 'lid', prob: 0.3, position: [0, 0.31, 0.05], placed: true }];
    const c = displayCandidates(placed, off);
    expect(c).toEqual([{ ...first, prob: 0.3 }, others[0]]);
  });

  it('moves a match that was the part\'s second choice to the front instead of listing it twice', () => {
    const second = { part: 7, name: 'tray', confidence: 0.2, position: [0, 0.05, 0.1] as Vec3 };
    const c = displayCandidates(second, others);
    expect(c).toHaveLength(2);
    expect(c[0]).toMatchObject({ part: 7, prob: 0.2, placed: true });
    expect(c[1]).toEqual(others[0]);
  });

  it('shows the placement when there are no candidates at all', () => {
    expect(displayCandidates(placed, [])).toEqual([first]);
  });

  it('never flags a second entry', () => {
    const two: Candidate[] = [{ ...first }, { ...others[0], placed: true }];
    expect(displayCandidates(placed, two).map((x) => !!x.placed)).toEqual([true, false]);
  });

  it('asks to confirm every guess, and a match only below the threshold', () => {
    expect(needsConfirmation({ confidence: 0.9, source: 'match' })).toBe(false);
    expect(needsConfirmation({ confidence: 0.59, source: 'match' })).toBe(true);
    expect(needsConfirmation({ confidence: 0.6, source: 'match' })).toBe(false);
    expect(needsConfirmation({ confidence: 0.3, source: 'match' }, null, 0.25)).toBe(false);
    // the first server reported P(not visible) on a fallback: 78% on a guess must still ask
    expect(needsConfirmation({ confidence: 0.78, source: 'geometry' })).toBe(true);
    expect(needsConfirmation({ confidence: 0.95, source: 'dense' })).toBe(true);
    // the server's flag wins, either way
    expect(needsConfirmation({ confidence: 0.9, source: 'match' }, true)).toBe(true);
    expect(needsConfirmation({ confidence: 0.07, source: 'geometry' }, false)).toBe(false);
  });

  it('shows the confirm prompt only under the confirm technique', () => {
    const fallback = { confidence: 0.78, source: 'geometry' };
    expect(liveConfirmRequired('confirm', fallback)).toBe(true);
    expect(liveConfirmRequired('confirm', { confidence: 0.9, source: 'match' })).toBe(false);
    expect(liveConfirmRequired('confirm', { confidence: 0.9, source: 'match' }, true)).toBe(true);
    expect(liveConfirmRequired('confirm', fallback, false)).toBe(false);
    for (const t of ['plain', 'confidence', 'candidates', 'reference'] as const) {
      expect(liveConfirmRequired(t, fallback)).toBe(false);
      expect(liveConfirmRequired(t, fallback, true)).toBe(false);
    }
  });

  it('highlights a part once, in the style of its best candidate', () => {
    const op = [0.95, 0.55, 0.35];
    expect(candidateHighlights([{ part: 2 }, { part: 4 }, { part: 7 }, { part: 8 }], op)).toEqual([
      { part: 2, opacity: 0.95, box: true }, { part: 4, opacity: 0.55, box: false },
      { part: 7, opacity: 0.35, box: false }, { part: 8, opacity: 0.3, box: false }]);
    // a fallback that fell on part 4 next to a region of part 4: the placement keeps its box and its opacity
    expect(candidateHighlights([{ part: 4 }, { part: 4 }, { part: 7 }], op)).toEqual([
      { part: 4, opacity: 0.95, box: true }, { part: 7, opacity: 0.35, box: false }]);
    // merged parts are one part
    expect(candidateHighlights([{ part: 4 }, { part: 5 }], op, (p) => (p === 5 ? 4 : p))).toEqual([{ part: 4, opacity: 0.95, box: true }]);
  });
});

describe('transfer method', () => {
  it('is not sent unless the plan or the URL names one', () => {
    expect(transferMethod()).toBeNull();
    expect(transferMethod(undefined, null)).toBeNull();
    expect(transferMethod('', '  ')).toBeNull();
  });

  it('takes the URL parameter before the plan block', () => {
    expect(transferMethod('hybrid', null)).toBe('hybrid');
    expect(transferMethod(undefined, 'dense')).toBe('dense');
    expect(transferMethod('hybrid', 'dense')).toBe('dense');
    expect(transferMethod('hybrid', '')).toBe('hybrid');
    expect(transferMethod(null, ' Dense ')).toBe('dense');
  });
});

describe('the words for a step\'s target part', () => {
  const parts = new PartIndex(JSON.parse(readFileSync(fixture('anchors.json'), 'utf8')).partmap as WebPartMap);

  it('uses the part\'s label when the part is known', () => {
    expect(targetLabel(parts, 1, 'power_switch')).toBe('part 1');
  });

  it('falls back to the step\'s part name, never to "part null"', () => {
    // a step the server could not score in a baked plan (target_part null), or an id the part map does not have
    expect(targetLabel(parts, null, 'power_switch')).toBe('power switch');
    expect(targetLabel(parts, undefined, 'steam_wand')).toBe('steam wand');
    expect(targetLabel(parts, -1, 'drip_tray')).toBe('drip tray');
    expect(targetLabel(parts, 99, 'knob')).toBe('knob');
    expect(targetLabel(parts, null, '')).toBe('part');
    expect(targetLabel(parts, null)).toBe('part');
  });
});

describe('scoring a placement the server could not (the taxonomy of python/cwar/errors/taxonomy.py)', () => {
  // parts 0 and 1 are two buttons (one concept), 2 touches 0, 3 is unrelated, 4 has no concept like 3
  const concepts = ['button', 'button', 'body', '', ''];
  const lookup = {
    part: (pid: number) => (concepts[pid] === undefined ? undefined : ({ concept: concepts[pid] } as WebPart)),
    adjacent: (a: number, b: number) => `${Math.min(a, b)}:${Math.max(a, b)}` === '0:2',
  };

  it('is correct on the target part within 3 cm, geometric beyond', () => {
    expect(classifyPlacement(0, 0, 0.03, lookup)).toEqual({ error_class: 'correct', semantic_kind: null });
    expect(classifyPlacement(0, 0, 0.031, lookup)).toEqual({ error_class: 'geometric', semantic_kind: null });
    expect(classifyPlacement(0, 0, 0.04, lookup, 0.05).error_class).toBe('correct');
    expect(CORRECT_M).toBe(0.03);
    expect(LOOKUP_M).toBe(0.02);
  });

  it('is geometric off the object, however near or far', () => {
    expect(classifyPlacement(0, -1, 0.001, lookup).error_class).toBe('geometric');
    expect(classifyPlacement(0, null, 0.5, lookup).error_class).toBe('geometric');
  });

  it('is semantic on a part of the same concept or a neighbour, gross elsewhere', () => {
    expect(classifyPlacement(0, 1, 0.01, lookup)).toEqual({ error_class: 'semantic', semantic_kind: 'repeated' });
    expect(classifyPlacement(0, 2, 0.01, lookup)).toEqual({ error_class: 'semantic', semantic_kind: 'neighbor' });
    expect(classifyPlacement(2, 0, 0.01, lookup)).toEqual({ error_class: 'semantic', semantic_kind: 'neighbor' });
    expect(classifyPlacement(0, 3, 0.01, lookup)).toEqual({ error_class: 'gross', semantic_kind: null });
    expect(classifyPlacement(3, 4, 0.01, lookup).error_class).toBe('gross'); // two parts without a concept are not alike
  });
});

describe('what the console says about a live placement', () => {
  it('names the kind of placement', () => {
    expect(placementKind('match')).toBe('matched part');
    expect(placementKind('geometry')).toMatch(/^geometry fallback/);
    expect(placementKind('dense')).toBe('dense spot match');
    expect(placementKind('none')).toBe('nothing placed');
    expect(placementKind('error')).toMatch(/^nothing placed/);
    expect(placementKind('no-frame')).toMatch(/^nothing placed/);
    expect(placementKind('something-new')).toBe('something-new');
  });

  it('gives the confidence of what was placed and P(part not visible) where the matcher gave one', () => {
    expect(liveSummary({ source: 'geometry', p_not_visible: 0.78 }, { confidence: 0.07 }))
      .toEqual(['live placement: geometry fallback (no part matched) - confidence 7% - P(part not visible) 78%']);
    expect(liveSummary({ source: 'match', p_not_visible: 0.04 }, { confidence: 0.83 }))
      .toEqual(['live placement: matched part - confidence 83% - P(part not visible) 4%']);
    // method dense has no matcher, so there is no P(part not visible)
    expect(liveSummary({ source: 'dense', p_not_visible: null }, { confidence: 0.12 }))
      .toEqual(['live placement: dense spot match - confidence 12%']);
    // nothing placed: no confidence to show
    expect(liveSummary({ source: 'none', p_not_visible: 0.91 }, null))
      .toEqual(['live placement: nothing placed - P(part not visible) 91%']);
    expect(liveSummary({ source: 'error', error: 'Error: transfer: 400 unknown transfer method' })[0])
      .toBe('live placement: nothing placed (the request failed) - Error: transfer: 400 unknown transfer method');
  });

  it('says how the transfer ran when the server told', () => {
    const lines = liveSummary({ source: 'dense', method: 'hybrid', pair_kind: 'different_model', canonical: true,
      canonical_reason: 'both frames canonical', truth_source: 'spot', p_not_visible: 0.6 }, { confidence: 0.1 });
    expect(lines).toHaveLength(2);
    expect(lines[1]).toBe('transfer: method hybrid - pair different model - canonical frame used (both frames canonical)'
      + ' - scored against the marked spot');
    expect(liveSummary({ source: 'match', canonical: false, canonical_reason: 'no depth map', truth_source: null }, { confidence: 0.9 })[1])
      .toBe('transfer: canonical frame not used (no depth map) - not scored (no truth for this step)');
    expect(liveSummary({ source: 'match', truth_source: 'offset' }, { confidence: 0.9 })[1])
      .toBe('transfer: scored against the point derived from the anchor offset');
    expect(liveSummary({ source: 'match', truth_source: 'spot', scored_by: 'client' }, { confidence: 0.9 })[1])
      .toBe('transfer: scored against the marked spot by the runtime (the frame had no depth)');
    // nothing displayed, nothing scored: the line about the truth is left out
    expect(liveSummary({ source: 'none', truth_source: 'spot' }, null)).toEqual(['live placement: nothing placed']);
    expect(liveSummary({ source: 'none', method: 'parts', truth_source: 'spot' }, null)[1]).toBe('transfer: method parts');
  });
});

describe('telemetry of a live step', () => {
  const res: TransferResponse = {
    placements: [], method: 'hybrid', frame: 'object', canonical: true, canonical_reason: 'both frames canonical',
    model_source: 'canonical', calibration: { file: null, pair_kind: 'same_model' },
  };
  const fallback: TransferPlacement = {
    anchor_id: 'a1', uv: [10, 20], xyz_object: [0, 0.3, 0.05], confidence: 0.07, source: 'geometry', p_not_visible: 0.78,
    model_source: 'canonical', confirm_required: true, candidates: [], truth_source: 'spot', true_rank: 2, placement_iou: 0,
    placement_purity: null, placement_coverage: null,
  };

  it('carries how the transfer ran, next to what was placed', () => {
    expect(liveInfo(res, fallback, true, 'hybrid')).toEqual({
      live: true, source: 'geometry', needs_confirmation: true, p_not_visible: 0.78, truth_source: 'spot', true_rank: 2,
      placement_iou: 0, placement_purity: null, placement_coverage: null, method: 'hybrid', method_requested: 'hybrid',
      method_source: null, method_fallback: null,
      frame: 'object', canonical: true, canonical_reason: 'both frames canonical', model_source: 'canonical', pair_kind: 'same_model',
    });
  });

  it('carries who chose the method, and why the default of the pair fell back', () => {
    // a server that says nothing about it (before 2026-12-24): both null
    expect(liveInfo(res, fallback, true)).toMatchObject({ method_source: null, method_fallback: null });
    const chosen = liveInfo({ ...res, method_requested: null, method_source: 'pair_kind', method_fallback: null }, fallback, true);
    expect(chosen).toMatchObject({ method: 'hybrid', method_requested: null, method_source: 'pair_kind', method_fallback: null });
    // hybrid was the default of a different-model pair and could not run: the log can tell this from
    // CWAR_TRANSFER_METHOD=parts, which gives the same method, method_requested and pair_kind
    const why = 'hybrid, the default for a different_model pair, could not run (no training views); parts ran instead';
    const fell = liveInfo({ ...res, method: 'parts', method_source: 'pair_kind', method_fallback: why,
      calibration: { file: null, pair_kind: 'different_model' } }, fallback, true);
    expect(fell).toMatchObject({ method: 'parts', method_requested: null, method_source: 'pair_kind', method_fallback: why });
    const env = liveInfo({ ...res, method: 'parts', method_source: 'environment', method_fallback: null,
      calibration: { file: null, pair_kind: 'different_model' } }, fallback, true);
    expect(env).toMatchObject({ method: 'parts', method_requested: null, method_source: 'environment', method_fallback: null });
    // the console's line keeps its start and ends with the server's line about the fallback
    const lines = liveSummary(fell, { confidence: 0.07 });
    expect(lines[1].startsWith('transfer: method parts - pair different model - canonical frame used')).toBe(true);
    expect(lines[1].endsWith(` - ${why}`)).toBe(true);
    expect(liveSummary(env, { confidence: 0.07 })[1]).not.toContain('could not run');
  });

  it('adds the similarity of a dense spot match', () => {
    const dense = { ...fallback, source: 'dense', similarity: 0.71, peak_share: 0.5, raw_confidence: 0.27 };
    expect(liveInfo(res, dense, true)).toMatchObject({ source: 'dense', similarity: 0.71, peak_share: 0.5, raw_confidence: 0.27,
      method_requested: null });
    expect(liveInfo(res, fallback, true)).not.toHaveProperty('similarity');
  });

  it('takes the alignment of the response, and the placement\'s only when the response names none', () => {
    expect(liveInfo(res, { ...fallback, model_source: 'ransac' }, true).model_source).toBe('canonical');
    expect(liveInfo({ ...res, model_source: null }, { ...fallback, model_source: 'ransac' }, true).model_source).toBe('ransac');
  });

  it('reads a server that sends none of the new fields', () => {
    const old: TransferPlacement = { anchor_id: 'a1', uv: null, xyz_object: [0, 0, 0], confidence: 0.78, source: 'geometry', candidates: [] };
    const info = liveInfo({ placements: [old] }, old, true);
    expect(info).toMatchObject({ source: 'geometry', needs_confirmation: true, method: null, frame: null, canonical: null,
      canonical_reason: null, model_source: null, pair_kind: null, p_not_visible: null });
    expect(info).not.toHaveProperty('truth_source'); // nothing is claimed about the scoring of an older server
    expect(liveInfo({ placements: [] }, { ...old, model_source: 'ransac' }, true).model_source).toBe('ransac');
  });

  it('says nothing was placed, and asks for no confirmation, when there is no position', () => {
    expect(liveInfo(res, undefined, false)).toMatchObject({ live: true, source: 'none', needs_confirmation: false, method: 'hybrid' });
    expect(liveInfo(res, { ...fallback, source: 'none', xyz_object: null, uv: null, confirm_required: false, truth_source: null }, false))
      .toMatchObject({ source: 'none', needs_confirmation: false, truth_source: null });
    // a pixel that could not be lifted onto the object: placed by the server, not displayable here
    expect(liveInfo(res, fallback, false).needs_confirmation).toBe(false);
  });
});
