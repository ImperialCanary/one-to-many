// Part maps on the client: part-box anchor frames, nearest-part lookups, ray picking, aliases.
// The anchor convention matches python/cwar/geometry.py: offset = (p - box_center) / box_half.

import { add, dot, sub } from './math';
import type { Vec3, WebPart, WebPartMap } from './types';

export class PartIndex {
  readonly parts: WebPart[];
  private byId = new Map<number, WebPart>();
  private pts = new Map<number, Float32Array>();
  private adj = new Set<string>();
  private aliases: Record<string, number>;

  constructor(readonly web: WebPartMap) {
    this.aliases = web.aliases ?? {};
    this.parts = web.parts.filter((p) => this.aliases[String(p.id)] === undefined);
    for (const p of web.parts) this.byId.set(p.id, p);
    for (const p of this.parts) {
      const list = web.points[String(p.id)] ?? [];
      const arr = new Float32Array(list.length * 3);
      list.forEach((q, i) => arr.set(q, i * 3));
      this.pts.set(p.id, arr);
    }
    for (const [a, b] of web.edges) {
      const ra = this.resolve(a);
      const rb = this.resolve(b);
      if (ra !== rb) {
        this.adj.add(`${ra}:${rb}`);
        this.adj.add(`${rb}:${ra}`);
      }
    }
  }

  /** Follow merge aliases (authoring merges parts by aliasing ids). */
  resolve(pid: number): number {
    let id = pid;
    for (let i = 0; i < 16 && this.aliases[String(id)] !== undefined; i++) id = this.aliases[String(id)];
    return id;
  }

  part(pid: number): WebPart | undefined {
    return this.byId.get(this.resolve(pid));
  }

  label(pid: number): string {
    const p = this.part(pid);
    return p ? p.label || p.name.replace(/_/g, ' ') || `part ${p.id}` : `part ${pid}`;
  }

  byName(name: string): WebPart | undefined {
    return this.parts.find((p) => p.name === name);
  }

  points(pid: number): Float32Array {
    return this.pts.get(this.resolve(pid)) ?? new Float32Array();
  }

  adjacent(a: number, b: number): boolean {
    return this.adj.has(`${this.resolve(a)}:${this.resolve(b)}`);
  }

  offsetToPoint(pid: number, offset: Vec3, snap = true): Vec3 {
    const p = this.part(pid);
    if (!p) throw new Error(`no part ${pid}`);
    const q: Vec3 = [
      p.box_center[0] + offset[0] * p.box_half[0],
      p.box_center[1] + offset[1] * p.box_half[1],
      p.box_center[2] + offset[2] * p.box_half[2],
    ];
    return snap ? this.snap(pid, q) : q;
  }

  pointToOffset(pid: number, q: Vec3): Vec3 {
    const p = this.part(pid);
    if (!p) throw new Error(`no part ${pid}`);
    const d = sub(q, p.box_center);
    return [d[0] / Math.max(p.box_half[0], 1e-6), d[1] / Math.max(p.box_half[1], 1e-6), d[2] / Math.max(p.box_half[2], 1e-6)];
  }

  snap(pid: number, q: Vec3): Vec3 {
    const a = this.points(pid);
    if (a.length === 0) return q;
    let best = 0;
    let bd = Infinity;
    for (let i = 0; i < a.length; i += 3) {
      const dx = a[i] - q[0];
      const dy = a[i + 1] - q[1];
      const dz = a[i + 2] - q[2];
      const d = dx * dx + dy * dy + dz * dz;
      if (d < bd) {
        bd = d;
        best = i;
      }
    }
    return [a[best], a[best + 1], a[best + 2]];
  }

  /** Nearest part to a point (object frame) within maxDist metres. */
  nearestPart(q: Vec3, maxDist: number): { part: number; dist: number } | null {
    let best: { part: number; dist: number } | null = null;
    const m2 = maxDist * maxDist;
    for (const p of this.parts) {
      const a = this.pts.get(p.id)!;
      for (let i = 0; i < a.length; i += 3) {
        const dx = a[i] - q[0];
        const dy = a[i + 1] - q[1];
        const dz = a[i + 2] - q[2];
        const d = dx * dx + dy * dy + dz * dz;
        if (d < m2 && (!best || d < best.dist * best.dist)) best = { part: p.id, dist: Math.sqrt(d) };
      }
    }
    return best;
  }

  /** First part hit by a ray (object frame): the nearest surface sample within `radius` of the ray. */
  rayPart(origin: Vec3, dir: Vec3, radius: number, maxT = 10): { part: number; t: number; point: Vec3 } | null {
    let best: { part: number; t: number; point: Vec3 } | null = null;
    const r2 = radius * radius;
    for (const p of this.parts) {
      const a = this.pts.get(p.id)!;
      for (let i = 0; i < a.length; i += 3) {
        const v: Vec3 = [a[i] - origin[0], a[i + 1] - origin[1], a[i + 2] - origin[2]];
        const t = dot(v, dir);
        if (t <= 0 || t > maxT || (best && t >= best.t)) continue;
        const perp2 = dot(v, v) - t * t;
        if (perp2 < r2) best = { part: p.id, t, point: [a[i], a[i + 1], a[i + 2]] };
      }
    }
    return best;
  }

  center(): Vec3 {
    const { min, max } = this.web.bounds;
    return [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2];
  }

  size(): number {
    const { min, max } = this.web.bounds;
    return Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]);
  }

  /** A label position: from the anchor, outward from the object centre and up. */
  labelPosition(anchor: Vec3, distance = 0.12): Vec3 {
    const c = this.center();
    const out = sub(anchor, c);
    out[1] = Math.max(out[1], 0) + 0.6 * Math.hypot(out[0], out[2]) + 1e-3;
    const n = Math.hypot(out[0], out[1], out[2]) || 1;
    return add(anchor, [(out[0] / n) * distance, (out[1] / n) * distance, (out[2] / n) * distance]);
  }
}
