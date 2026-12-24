// Part maps on the client: part-box anchor frames, nearest-part lookups, ray picking, aliases.
// The anchor convention matches python/cwar/geometry.py: offset = (p - box_center) / box_half.

import { add, sub } from './math';
import type { Vec3, WebPart, WebPartMap } from './types';

/** Cell size (m) of the grid over the surface samples. */
export const GRID_CELL_M = 0.02;

/**
 * Cylinder radii (m) of the ray lift, narrowest first. The front-most sample in a wide cylinder is often a
 * sample of a part in front, off the ray by up to the radius: so the lift takes the front-most sample of the
 * narrowest cylinder that holds any, and widens only to bridge holes of a sparse part map. In the first pass
 * each part's cylinder radius is that part's own sample spacing (LIFT_SPACING_FACTOR times it), between
 * the first and the last radius: a part whose samples lie further apart than the narrowest radius (a large
 * part of an export from before 2026-12-22, 400 samples 5 to 6 mm apart) would otherwise let the ray through
 * to a denser part behind it. Exports now keep one sample per occupied 4 mm voxel (more on a part with fewer
 * than 400 voxels, a coarser voxel on one with more than 20,000; pipeline.py): within about 4 mm of each
 * other where a part's Gaussians are that dense, as far apart as the Gaussians elsewhere.
 */
export const LIFT_RADII_M = [0.004, 0.008, 0.015];
export const LIFT_SPACING_FACTOR = 1;

export class PartIndex {
  readonly parts: WebPart[];
  private byId = new Map<number, WebPart>();
  private pts = new Map<number, Float32Array>();
  private adj = new Set<string>();
  private aliases: Record<string, number>;
  // All surface samples, part after part (the per-part arrays are views into it), and a grid over them:
  // exports spread samples by area (several thousand on a large part), and the lift, touches and the gaze
  // AOI look them up every frame, so the lookups visit only the cells near the point or the ray.
  private all = new Float32Array();
  private owner = new Int32Array();
  private lo: Vec3 = [0, 0, 0];
  private dims: Vec3 = [0, 0, 0];
  private cellOf = new Map<number, number>(); // grid key -> cell
  private cellStart = new Int32Array(1);
  private cellItems = new Int32Array(); // sample indices, cell after cell, ascending within a cell
  private cellCentre = new Float32Array();
  private spacings = new Map<number, number>();

  constructor(readonly web: WebPartMap) {
    this.aliases = web.aliases ?? {};
    this.parts = web.parts.filter((p) => this.aliases[String(p.id)] === undefined);
    for (const p of web.parts) this.byId.set(p.id, p);
    const lists = this.parts.map((p) => web.points[String(p.id)] ?? []);
    const n = lists.reduce((s, l) => s + l.length, 0);
    this.all = new Float32Array(n * 3);
    this.owner = new Int32Array(n);
    let k = 0;
    this.parts.forEach((p, j) => {
      const start = k;
      for (const q of lists[j]) {
        this.all.set(q, 3 * k);
        this.owner[k++] = p.id;
      }
      this.pts.set(p.id, this.all.subarray(3 * start, 3 * k));
    });
    this.buildGrid();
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

  private buildGrid(): void {
    const a = this.all;
    const n = a.length / 3;
    if (n === 0) return;
    const lo: Vec3 = [Infinity, Infinity, Infinity];
    const hi: Vec3 = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < a.length; i += 3) {
      for (let d = 0; d < 3; d++) {
        lo[d] = Math.min(lo[d], a[i + d]);
        hi[d] = Math.max(hi[d], a[i + d]);
      }
    }
    this.lo = lo;
    this.dims = [0, 1, 2].map((d) => Math.floor((hi[d] - lo[d]) / GRID_CELL_M) + 1) as Vec3;
    const keys = new Float64Array(n);
    for (let i = 0; i < n; i++) keys[i] = this.key(this.cell(a[3 * i], 0), this.cell(a[3 * i + 1], 1), this.cell(a[3 * i + 2], 2));
    const order = Int32Array.from({ length: n }, (_, i) => i).sort((x, y) => keys[x] - keys[y] || x - y);
    const starts: number[] = [];
    const centres: number[] = [];
    for (let j = 0; j < n; j++) {
      const i = order[j];
      if (j > 0 && keys[i] === keys[order[j - 1]]) continue;
      this.cellOf.set(keys[i], starts.length);
      starts.push(j);
      for (let d = 0; d < 3; d++) centres.push(this.lo[d] + (this.cell(a[3 * i + d], d) + 0.5) * GRID_CELL_M);
    }
    starts.push(n);
    this.cellStart = Int32Array.from(starts);
    this.cellItems = order;
    this.cellCentre = Float32Array.from(centres);
  }

  private cell(x: number, d: number): number {
    return Math.min(Math.max(Math.floor((x - this.lo[d]) / GRID_CELL_M), 0), this.dims[d] - 1);
  }

  private key(ix: number, iy: number, iz: number): number {
    return ix + this.dims[0] * (iy + this.dims[1] * iz);
  }

  /** Nearest part to a point (object frame) within maxDist metres. */
  nearestPart(q: Vec3, maxDist: number): { part: number; dist: number } | null {
    const a = this.all;
    const m2 = maxDist * maxDist;
    let bi = -1;
    let bd = Infinity;
    const visit = (c: number) => {
      for (let j = this.cellStart[c]; j < this.cellStart[c + 1]; j++) {
        const i = this.cellItems[j];
        const dx = a[3 * i] - q[0];
        const dy = a[3 * i + 1] - q[1];
        const dz = a[3 * i + 2] - q[2];
        const d = dx * dx + dy * dy + dz * dz;
        if (d < m2 && (d < bd || (d === bd && i < bi))) {
          bd = d;
          bi = i;
        }
      }
    };
    this.cellsNear(q, maxDist, visit);
    return bi < 0 ? null : { part: this.owner[bi], dist: Math.sqrt(bd) };
  }

  /** Visit every non-empty grid cell that may hold a sample within `maxDist` of `q` (all of them if that is fewer). */
  private cellsNear(q: Vec3, maxDist: number, visit: (cell: number) => void): void {
    const nCells = this.cellStart.length - 1;
    const r = [0, 1, 2].map((d) => [Math.floor((q[d] - maxDist - this.lo[d]) / GRID_CELL_M), Math.floor((q[d] + maxDist - this.lo[d]) / GRID_CELL_M)]);
    if (nCells === 0 || r.some(([s, e], d) => e < 0 || s >= this.dims[d])) return;
    const [x0, x1] = [Math.max(r[0][0], 0), Math.min(r[0][1], this.dims[0] - 1)];
    const [y0, y1] = [Math.max(r[1][0], 0), Math.min(r[1][1], this.dims[1] - 1)];
    const [z0, z1] = [Math.max(r[2][0], 0), Math.min(r[2][1], this.dims[2] - 1)];
    if ((x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > nCells) {
      for (let c = 0; c < nCells; c++) visit(c);
      return;
    }
    for (let iz = z0; iz <= z1; iz++) {
      for (let iy = y0; iy <= y1; iy++) {
        for (let ix = x0; ix <= x1; ix++) {
          const c = this.cellOf.get(this.key(ix, iy, iz));
          if (c !== undefined) visit(c);
        }
      }
    }
  }

  /**
   * How far apart a part's surface samples are: the median distance from a sample to the nearest other
   * sample of the same part (m; estimated from every floor(n / 256)-th sample, all of them below 512 samples
   * and 256 to 511 above, and a sample alone within a grid cell's reach counts as GRID_CELL_M). 0 for a part
   * with fewer than two samples. Exports before 2026-12-22 kept at most 400 random samples per part, 5 to 6 mm
   * apart on a large part, against about 1 mm on a button.
   */
  spacing(pid: number): number {
    const id = this.resolve(pid);
    const known = this.spacings.get(id);
    if (known !== undefined) return known;
    const own = this.pts.get(id) ?? new Float32Array();
    const n = own.length / 3;
    const d: number[] = [];
    const a = this.all;
    for (let s = 0, step = Math.max(1, Math.floor(n / 256)); n > 1 && s < n; s += step) {
      const q: Vec3 = [own[3 * s], own[3 * s + 1], own[3 * s + 2]];
      let bd = GRID_CELL_M * GRID_CELL_M;
      this.cellsNear(q, GRID_CELL_M, (c) => {
        for (let j = this.cellStart[c]; j < this.cellStart[c + 1]; j++) {
          const i = this.cellItems[j];
          if (this.owner[i] !== id) continue;
          const dx = a[3 * i] - q[0];
          const dy = a[3 * i + 1] - q[1];
          const dz = a[3 * i + 2] - q[2];
          const e = dx * dx + dy * dy + dz * dz;
          if (e > 0 && e < bd) bd = e;
        }
      });
      d.push(Math.sqrt(bd));
    }
    d.sort((x, y) => x - y);
    const out = d.length ? d[d.length >> 1] : 0;
    this.spacings.set(id, out);
    return out;
  }

  /**
   * First part hit by a ray (object frame, `dir` of unit length): the surface sample within `radius` of the
   * ray that is nearest the origin along it. `radius` may differ by part (a function of the part id). Only
   * grid cells whose bounding sphere comes within the largest radius of the ray are searched.
   */
  rayPart(origin: Vec3, dir: Vec3, radius: number | ((part: number) => number), maxT = 10):
    { part: number; t: number; point: Vec3 } | null {
    const a = this.all;
    const cc = this.cellCentre;
    const byPart = new Map<number, number>();
    let rmax = 0;
    for (const p of this.parts) {
      const r = typeof radius === 'number' ? radius : radius(p.id);
      byPart.set(p.id, r * r);
      rmax = Math.max(rmax, r);
    }
    const r2 = typeof radius === 'number' ? radius * radius : -1;
    const reach = rmax + (GRID_CELL_M * Math.sqrt(3)) / 2;
    let bi = -1;
    let bt = Infinity;
    for (let c = 0; c < this.cellStart.length - 1; c++) {
      const vx = cc[3 * c] - origin[0];
      const vy = cc[3 * c + 1] - origin[1];
      const vz = cc[3 * c + 2] - origin[2];
      const tc = vx * dir[0] + vy * dir[1] + vz * dir[2];
      if (tc + reach <= 0 || tc - reach > maxT || tc - reach > bt) continue;
      // every sample lies within half a cell diagonal of its cell's centre
      if (vx * vx + vy * vy + vz * vz - tc * tc >= reach * reach) continue;
      for (let j = this.cellStart[c]; j < this.cellStart[c + 1]; j++) {
        const i = this.cellItems[j];
        const x = a[3 * i] - origin[0];
        const y = a[3 * i + 1] - origin[1];
        const z = a[3 * i + 2] - origin[2];
        const t = x * dir[0] + y * dir[1] + z * dir[2];
        if (t <= 0 || t > maxT || t > bt || (t === bt && i > bi)) continue;
        if (x * x + y * y + z * z - t * t < (r2 >= 0 ? r2 : byPart.get(this.owner[i])!)) {
          bt = t;
          bi = i;
        }
      }
    }
    if (bi < 0) return null;
    return { part: this.owner[bi], t: bt, point: [a[3 * bi], a[3 * bi + 1], a[3 * bi + 2]] };
  }

  /**
   * The surface sample a ray lifts onto (object frame, `dir` of unit length), by the rule of LIFT_RADII_M.
   * The pixel lift of a placement (live.ts), the gaze AOI and simulated mouse touches (run.ts) share it, so
   * that the part a participant looks at is found as the part a placement is shown on.
   */
  liftRay(origin: Vec3, dir: Vec3, maxT = 10): { part: number; t: number; point: Vec3 } | null {
    const lo = LIFT_RADII_M[0];
    const hi = LIFT_RADII_M[LIFT_RADII_M.length - 1];
    const own = (pid: number) => Math.min(hi, Math.max(lo, LIFT_SPACING_FACTOR * this.spacing(pid)));
    for (const r of [own, ...LIFT_RADII_M.slice(1)]) {
      const hit = this.rayPart(origin, dir, r, maxT);
      if (hit) return hit;
    }
    return null;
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
