import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { sortIndices } from '../render/sortWorker';
import { parseCwsplat } from '../render/splat';
import { confidenceStyle, hedged } from './confidence';
import { fitRigid, mat3MulVec, quatToMat3, symEig4, toMatrix4Array } from './math';
import { PartIndex } from './partmap';
import { Telemetry, type Sink } from './telemetry';
import type { TelemetryEvent, Vec3, WebPartMap } from './types';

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
